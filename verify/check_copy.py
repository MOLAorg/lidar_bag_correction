#!/usr/bin/env python3
"""Checks a copy written by lidar_correct_bag.py against its source. Shares no code with the tool: containers
are read with the rosbags package (and the mcap reference library when it is installed), clouds are decoded by
rosbags, and the expected points come from a different formula in float64 (a rotation of each point in its
vertical plane about its beam origin, instead of the tool's spherical coordinates).

Usage: check_copy.py --config corr.yaml [--start S] [--duration S] [--every N] [--dump DIR] SOURCE COPY
Prints a JSON report; exit status 1 if any check fails."""
import argparse
import hashlib
import itertools
import json
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from rosbags.rosbag1 import Reader as Bag1Reader
from rosbags.rosbag2.storage_mcap import McapReader
from rosbags.rosbag2.storage_sqlite3 import Sqlite3Reader
from rosbags.typesys import Stores, get_typestore

NUMPY = {1: 'i1', 2: 'u1', 3: '<i2', 4: '<u2', 5: '<i4', 6: '<u4', 7: '<f4', 8: '<f8'}


def open_bag(path):
    """Returns (kind, reader, first message time ns)."""
    magic = open(path, 'rb').read(8)
    if magic.startswith(b'#ROSBAG'):
        reader = Bag1Reader(path)
        reader.open()
        return 'bag1', reader, reader.start_time
    reader = McapReader(Path(path)) if magic.startswith(b'\x89MCAP') else Sqlite3Reader(Path(path))
    reader.open()
    return ('mcap' if magic.startswith(b'\x89MCAP') else 'sqlite3'), reader, reader.metadata.start_time


def describe(conn):
    """What must be equal between the connections of the source and the copy."""
    return (conn.topic, conn.msgtype, conn.msgdef.format.name, conn.msgdef.data, conn.digest, tuple(conn.ext))


def expected_xyz(x, y, z, d, b, azimuth_cos=0.0, azimuth_sin=0.0):
    """Rotation by d [rad] of each point in its vertical plane about its beam origin, at radius b, and then
    about the vertical axis by azimuth_cos * cos(azimuth) + azimuth_sin * sin(azimuth) [rad] (float64)."""
    rh = np.hypot(x, y)
    qh = rh - b
    scale = (b + qh * np.cos(d) - z * np.sin(d)) / rh
    turn = (azimuth_cos * x + azimuth_sin * y) / rh
    return (scale * (x * np.cos(turn) - y * np.sin(turn)), scale * (x * np.sin(turn) + y * np.cos(turn)),
            z * np.cos(d) + qh * np.sin(d))


def check_cloud(a, b, entry, stats, cdr, raw_a, raw_b):
    """a, b: decoded source and copy clouds. Accumulates into stats; returns the points for an optional dump."""
    same_meta = (a.header == b.header and a.height == b.height and a.width == b.width and a.fields == b.fields and a.is_bigendian == b.is_bigendian
                 and a.point_step == b.point_step and a.row_step == b.row_step and a.is_dense == b.is_dense and len(a.data) == len(b.data))
    stats['clouds'] += 1
    stats['meta_mismatch'] += not same_meta
    fields = {f.name: f for f in a.fields}
    n = a.height * a.width
    rows_a = np.lib.stride_tricks.as_strided(a.data, (a.height, a.width, a.point_step), (a.row_step, a.point_step, 1)).reshape(n, a.point_step)
    rows_b = np.lib.stride_tricks.as_strided(b.data, (a.height, a.width, a.point_step), (a.row_step, a.point_step, 1)).reshape(n, a.point_step)
    xyz_bytes = np.zeros(a.point_step, bool)
    for name in 'xyz':
        xyz_bytes[fields[name].offset:fields[name].offset + 4] = True
    stats['other_field_bytes_differ'] += int(np.count_nonzero(rows_a[:, ~xyz_bytes] != rows_b[:, ~xyz_bytes]))
    # Bytes of the serialized message outside the point data block (header, layout, is_dense, padding):
    block = a.data.tobytes()
    at = raw_a.rfind(block[:4096], 0, len(raw_a) - len(block) + 4096) if block else len(raw_a)
    assert raw_a[at:at + len(block)] == block
    stats['envelope_bytes_differ'] += int(raw_a[:at] != raw_b[:at]) + int(raw_a[at + len(block):] != raw_b[at + len(block):])
    # Bytes inside the block but outside the height x width points (row padding):
    outside = np.ones(len(block), bool)
    idx = (np.arange(a.height)[:, None] * a.row_step + np.arange(a.width * a.point_step)[None, :]).ravel()
    outside[idx] = False
    stats['row_padding_bytes_differ'] += int(np.count_nonzero((a.data != b.data) & outside))

    pa = np.stack([rows_a[:, fields[c].offset:fields[c].offset + 4].copy().view('<f4')[:, 0] for c in 'xyz'], axis=1)
    pb = np.stack([rows_b[:, fields[c].offset:fields[c].offset + 4].copy().view('<f4')[:, 0] for c in 'xyz'], axis=1)
    value = entry.get('d_elevation_deg', 0.0)
    azimuth_cos = math.radians(float(entry.get('d_azimuth_cos_deg', 0.0)))
    azimuth_sin = math.radians(float(entry.get('d_azimuth_sin_deg', 0.0)))
    origin = float(entry.get('beam_origin_m', 0.0))
    ring = None
    if 'ring' in fields:
        f = fields['ring']
        ring = rows_a[:, f.offset:f.offset + np.dtype(NUMPY[f.datatype]).itemsize].copy().view(NUMPY[f.datatype])[:, 0].astype(np.int64)
    if isinstance(value, dict):
        d = np.array([math.radians(float(value[r])) if r in value else np.nan for r in ring.tolist()])
    else:
        d = np.full(n, math.radians(float(value)))
    if azimuth_cos or azimuth_sin:  # it applies to all the rings, with or without a row
        d = np.where(np.isfinite(d), d, 0.0)
    p64 = pa.astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        rh = np.hypot(p64[:, 0], p64[:, 1])
        rho = np.hypot(rh - origin, p64[:, 2])
        ex, ey, ez = expected_xyz(p64[:, 0], p64[:, 1], p64[:, 2], d, origin, azimuth_cos, azimuth_sin)
    nan = ~np.isfinite(p64).all(axis=1)
    zero = (pa == 0).all(axis=1)
    no_row = ~np.isfinite(d)
    near = ~nan & ~zero & (rho < 0.01)
    axis = ~nan & ~zero & ~near & (rh == 0)  # azimuth undefined: not compared
    keep = nan | zero | no_row | near
    moved = ~keep & ~axis
    same_bits = (pa.view('<u4') == pb.view('<u4')).all(axis=1)
    stats['points'] += n
    stats['points_expected_to_move'] += int(moved.sum())
    stats['nan_points'] += int(nan.sum())
    stats['zero_points'] += int(zero.sum())
    stats['points_without_table_row'] += int((no_row & ~nan & ~zero).sum())
    stats['points_closer_than_1cm'] += int(near.sum())
    stats['points_on_the_axis_not_compared'] += int(axis.sum())
    stats['untouchable_points_changed'] += int((keep & ~same_bits).sum())
    exp = np.stack([ex, ey, ez], axis=1)[moved]
    # An azimuth correction crosses zero twice per turn: there, not moving can be the right answer.
    stats['moved_points_left_identical'] += int((same_bits[moved] & (exp.astype(np.float32) != pa[moved]).any(axis=1)).sum())
    got = pb[moved]
    if len(exp):
        err = np.abs(got.astype(np.float64) - exp)
        stats['max_abs_diff_vs_float64_mm'] = max(stats['max_abs_diff_vs_float64_mm'], float(err.max()) * 1e3)
        stats['bit_exact_vs_rounded_float64'] += int((got == exp.astype(np.float32)).all(axis=1).sum())
        stats['max_displacement_mm'] = max(stats['max_displacement_mm'], float(np.abs(got.astype(np.float64) - p64[moved]).max()) * 1e3)
    return pa, pb, ring


def mcap_records(path):
    """Everything the mcap reference library exposes per message, hashed, plus schemas and channels."""
    from mcap.reader import make_reader
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        schemas = sorted((s.id, s.name, s.encoding, s.data) for s in summary.schemas.values())
        channels = sorted((c.id, c.schema_id, c.topic, c.message_encoding, tuple(sorted(c.metadata.items()))) for c in summary.channels.values())
        count = 0
        per_channel = defaultdict(int)
        first, last = 2**64, 0
        for schema, channel, message in reader.iter_messages(log_time_order=False):
            digest.update(repr((channel.id, message.sequence, message.log_time, message.publish_time, len(message.data))).encode())
            count += 1
            per_channel[channel.id] += 1
            first, last = min(first, message.log_time), max(last, message.log_time)
        stats = summary.statistics
        # The summary section must describe the file it is in:
        consistent = (stats.message_count == count and stats.message_start_time == first and stats.message_end_time == last
                      and stats.chunk_count == len(summary.chunk_indexes) and stats.schema_count == len(summary.schemas)
                      and stats.channel_count == len(summary.channels) and stats.metadata_count == len(summary.metadata_indexes)
                      and stats.attachment_count == len(summary.attachment_indexes)
                      and {k: v for k, v in stats.channel_message_counts.items() if v} == dict(per_channel)
                      and min(c.message_start_time for c in summary.chunk_indexes) == first and max(c.message_end_time for c in summary.chunk_indexes) == last)
    return dict(schemas=schemas, channels=channels, per_message=digest.hexdigest(), count=count, statistics=repr(stats),
                n_metadata=len(summary.metadata_indexes), n_attachments=len(summary.attachment_indexes), summary_consistent=consistent)


def mcap_indexes_ok(path):
    """Every chunk index of the summary must point at its chunk and at the message index records after it, and
    every message index entry at a message record of that channel and log time inside the chunk; every message
    of a chunk must be indexed. Returns (chunks checked, problems)."""
    import struct

    import lz4.frame
    import zstandard
    from mcap.reader import make_reader
    problems = 0
    with open(path, 'rb') as f:
        chunk_indexes = make_reader(f).get_summary().chunk_indexes
        for ci in chunk_indexes:
            f.seek(ci.chunk_start_offset)
            record = f.read(ci.chunk_length)
            op, size, start, end, plain_size, _, name_size = struct.unpack_from('<BQQQQII', record)
            name = record[41:41 + name_size].decode()
            stored = record[41 + name_size + 8:]
            ok = (op == 6 and size + 9 == ci.chunk_length and (start, end) == (ci.message_start_time, ci.message_end_time) and name == ci.compression
                  and len(stored) == ci.compressed_size == struct.unpack_from('<Q', record, 41 + name_size)[0] and plain_size == ci.uncompressed_size)
            plain = {'': lambda d: d, 'lz4': lz4.frame.decompress, 'zstd': lambda d: zstandard.ZstdDecompressor().decompress(d, max_output_size=plain_size)}[name](stored)
            ok &= len(plain) == plain_size
            messages = 0
            pos = 0
            while pos < len(plain):
                messages += plain[pos] == 5
                pos += 9 + struct.unpack_from('<Q', plain, pos + 1)[0]
            index = f.read(ci.message_index_length)
            pos = 0
            indexed = 0
            seen = {}
            while pos < len(index):
                op, size, channel, nbytes = struct.unpack_from('<BQHI', index, pos)
                ok &= op == 7 and size == 6 + nbytes
                seen[channel] = ci.chunk_start_offset + ci.chunk_length + pos
                for log_time, offset in struct.iter_unpack('<QQ', index[pos + 15:pos + 15 + nbytes]):
                    ok &= plain[offset] == 5 and struct.unpack_from('<H', plain, offset + 9)[0] == channel and struct.unpack_from('<Q', plain, offset + 15)[0] == log_time
                    indexed += 1
                pos += 9 + size
            ok &= indexed == messages and seen == dict(ci.message_index_offsets)
            problems += not ok
    return len(chunk_indexes), problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('copy')
    ap.add_argument('--config', required=True)
    ap.add_argument('--start', type=float, default=0.0)
    ap.add_argument('--duration', type=float)
    ap.add_argument('--every', type=int, default=1, help='decode and check one cloud out of N (all are compared as messages)')
    ap.add_argument('--dump', help='directory for the first 3 checked clouds of each topic (source and copy, text)')
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    kind, src, first = open_bag(args.source)
    kind2, dst, _ = open_bag(args.copy)
    windowed = args.start > 0 or args.duration is not None
    t0 = first + round(args.start * 1e9) if windowed else None
    t1 = t0 + round(args.duration * 1e9) if args.duration is not None else None
    typestore = get_typestore(Stores.ROS1_NOETIC if kind == 'bag1' else Stores.ROS2_JAZZY)
    decode = typestore.deserialize_ros1 if kind == 'bag1' else typestore.deserialize_cdr

    report = dict(source=args.source, copy=args.copy, container=kind, window=[args.start, args.duration])
    fails = []
    if kind != kind2:
        fails.append('container kinds differ')
    cs = sorted(describe(c) for c in src.connections)
    cd = sorted(describe(c) for c in dst.connections)
    report['connections'] = len(cs)
    report['connections_identical'] = cs == cd  # topic, type, definition text, hash or md5, QoS or callerid and latching
    if cs != cd:
        fails.append('connections differ')

    other = [hashlib.sha256(), hashlib.sha256()]
    counts = [defaultdict(int), defaultdict(int)]
    stats = {t: defaultdict(int, max_abs_diff_vs_float64_mm=0.0, max_displacement_mm=0.0) for t in config}
    order_ok = True
    n_msgs = 0
    seen = defaultdict(int)
    for a, b in itertools.zip_longest(src.messages(src.connections, t0, t1), dst.messages(dst.connections)):
        if a is None or b is None:
            order_ok = False
            fails.append('message counts differ')
            break
        (ca, ta, ra), (cb, tb, rb) = a, b
        n_msgs += 1
        counts[0][ca.topic] += 1
        counts[1][cb.topic] += 1
        if (ca.topic, ta, len(ra)) != (cb.topic, tb, len(rb)):
            order_ok = False
            continue
        if ca.topic not in config:
            other[0].update(ra)
            other[1].update(rb)
            continue
        seen[ca.topic] += 1
        if (seen[ca.topic] - 1) % args.every:
            continue
        pa, pb, ring = check_cloud(decode(ra, ca.msgtype), decode(rb, cb.msgtype), config[ca.topic], stats[ca.topic], kind != 'bag1', bytes(ra), bytes(rb))
        if args.dump and stats[ca.topic]['clouds'] <= 3:
            Path(args.dump).mkdir(parents=True, exist_ok=True)
            cols = np.zeros((len(pa), 6))
            cols[:, 4] = ring if ring is not None else 0
            for tag, pts in (('src', pa), ('copy', pb)):
                cols[:, :3] = pts
                keep = np.isfinite(pts).all(axis=1)
                np.savetxt(Path(args.dump) / f"{ca.topic.strip('/').replace('/', '_')}_{stats[ca.topic]['clouds']}_{tag}.txt", cols[keep], fmt='%.9g')
    report['messages_compared'] = n_msgs
    report['messages_per_topic'] = dict(counts[1])
    report['same_topic_time_size_sequence'] = order_ok and counts[0] == counts[1]
    report['unselected_payload_sha256'] = [h.hexdigest() for h in other]
    report['unselected_payloads_identical'] = other[0].digest() == other[1].digest()
    if not report['same_topic_time_size_sequence']:
        fails.append('topic/timestamp/size sequence differs')
    if not report['unselected_payloads_identical']:
        fails.append('payload of an unselected topic differs')
    report['clouds'] = {}
    for topic, s in stats.items():
        report['clouds'][topic] = dict(s)
        for key in ('meta_mismatch', 'other_field_bytes_differ', 'envelope_bytes_differ', 'row_padding_bytes_differ', 'untouchable_points_changed'):
            if s[key]:
                fails.append(f'{topic}: {key} = {s[key]}')
        if s['clouds'] == 0 or s['max_abs_diff_vs_float64_mm'] > 0.02:
            fails.append(f'{topic}: no clouds checked or xyz differ from the float64 reference')

    if kind == 'mcap':
        try:
            mb = mcap_records(args.copy)
            report['mcap_library'] = dict(messages=mb['count'], copy_summary_consistent=mb['summary_consistent'])
            if not mb['summary_consistent']:
                fails.append('the summary section of the copy does not describe its content')
            chunks, bad = mcap_indexes_ok(args.copy)
            report['mcap_library'].update(chunks_checked=chunks, chunks_with_index_problems=bad)
            if bad:
                fails.append(f'{bad} chunks of the copy have a wrong chunk index or message index')
            if not windowed:  # sequence numbers, log and publish times, schemas, channel metadata, statistics
                ma = mcap_records(args.source)
                report['mcap_library'].update({k + '_same_as_source': ma[k] == mb[k] for k in ma})
                if ma != mb:
                    fails.append('mcap reference library sees differences: ' + str([k for k in ma if ma[k] != mb[k]]))
        except ImportError:
            report['mcap_library'] = 'not installed'
    if kind == 'sqlite3':
        qa = sqlite3.connect(f'file:{args.source}?mode=ro', uri=True)
        qb = sqlite3.connect(f'file:{args.copy}?mode=ro', uri=True)
        tables = [r[0] for r in qa.execute("SELECT name FROM sqlite_master WHERE type='table' AND name != 'messages' ORDER BY name")]
        report['sqlite_schema_identical'] = (qa.execute('SELECT type, name, sql FROM sqlite_master ORDER BY name').fetchall()
                                             == qb.execute('SELECT type, name, sql FROM sqlite_master ORDER BY name').fetchall())
        report['sqlite_other_tables_identical'] = all(qa.execute(f'SELECT * FROM "{t}"').fetchall() == qb.execute(f'SELECT * FROM "{t}"').fetchall() for t in tables)
        where = f' WHERE timestamp >= {t0} AND timestamp < {t1 if t1 is not None else 2**63 - 1}' if windowed else ''
        ia = qa.execute('SELECT id, topic_id, timestamp, LENGTH(data) FROM messages' + where + ' ORDER BY id')
        ib = qb.execute('SELECT id, topic_id, timestamp, LENGTH(data) FROM messages ORDER BY id')
        report['sqlite_message_rows_identical'] = all(x == y for x, y in itertools.zip_longest(ia, ib))
        for key in ('sqlite_schema_identical', 'sqlite_other_tables_identical', 'sqlite_message_rows_identical'):
            if not report[key]:
                fails.append(key)
    report['failures'] = fails
    report['verdict'] = 'PASS' if not fails else 'FAIL'
    print(json.dumps(report, indent=1, default=str))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
