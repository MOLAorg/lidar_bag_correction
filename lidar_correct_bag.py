#!/usr/bin/env python3
"""Writes a copy of a ROS bag in which the points of selected PointCloud2 topics carry an angle correction.

Containers: ROS 1 .bag, ROS 2 .mcap, ROS 2 .db3 (sqlite3); the copy has the format of the source. Everything
but the x, y, z values of the selected topics is copied at record level, never decoded and encoded again.
The elevation is that of mp2p_icp_filters::FilterBeamCorrection; the azimuth, a term once per turn. See README.md.

Usage: lidar_correct_bag.py --config corr.yaml [--start S] [--duration S] [--dry-run] INPUT [OUTPUT]
"""
import argparse
import bz2
import math
import os
import shutil
import sqlite3
import struct
import sys
import time
import urllib.parse
import zlib
from collections import defaultdict

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')  # the work is sequential; do not let numpy start a thread pool

import lz4.frame
import numpy as np
import yaml
import zstandard

# ------------------------------------------------------------------ correction model

MIN_RANGE_M = 0.01  # points closer than this to their beam origin are left as they are (as in the filter)
POINTCLOUD2 = ('sensor_msgs/PointCloud2', 'sensor_msgs/msg/PointCloud2')
FLOAT32 = 7  # sensor_msgs/PointField datatype
RING_FORMATS = {2: 'u1', 4: '<u2'}  # PointField datatype: uint8, uint16


CONFIG_KEYS = {'d_elevation_deg', 'd_azimuth_cos_deg', 'd_azimuth_sin_deg', 'beam_origin_m'}


def finite(value):
    """The number in the configuration, which must not be NaN nor infinite."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'not a finite number in the configuration: {value}')
    return number


class Correction:
    """What to add to the reported angles of one topic [rad]. Elevation: one value, or a table indexed by ring.
    Azimuth: azimuth_cos * cos(azimuth) + azimuth_sin * sin(azimuth), the same for all the rings."""

    def __init__(self, entry):
        unknown = set(entry) - CONFIG_KEYS
        if unknown:
            raise ValueError(f'unknown keys in the configuration: {sorted(unknown)}')
        self.azimuth_cos = math.radians(finite(entry.get('d_azimuth_cos_deg', 0.0)))
        self.azimuth_sin = math.radians(finite(entry.get('d_azimuth_sin_deg', 0.0)))
        self.has_azimuth = self.azimuth_cos != 0 or self.azimuth_sin != 0
        if 'd_elevation_deg' not in entry and not self.has_azimuth:
            raise ValueError('nothing to correct: give d_elevation_deg, or an azimuth term')
        value = entry.get('d_elevation_deg', 0.0)
        self.origin = finite(entry.get('beam_origin_m', 0.0))
        self.uniform = None
        self.table = None
        if isinstance(value, dict):
            # One spare element at the end, left as NaN: it stands for every ring beyond the table.
            self.table = np.full(max(value) + 2, np.nan)
            for ring, deg in value.items():
                self.table[int(ring)] = math.radians(finite(deg))
        else:
            self.uniform = math.radians(finite(value))


def corrected_xyz(x, y, z, d_elevation, origin, azimuth_cos=0.0, azimuth_sin=0.0):
    """The elevation term of FilterBeamCorrection::correctPoint(), same operations in the same order (float64),
    and an error of the azimuth once per turn.

    Each point is read as a ray from its beam origin o = origin * (cos th, sin th, 0), th being the encoder
    angle, and replaced by o + rho * dir(elevation + d_elevation, azimuth). Returns x', y', z' and the mask of
    the points that change: not the ones without a table row, not finite, exactly (0, 0, 0), or closer than
    MIN_RANGE_M to their beam origin.

    The azimuth term turns the point and its beam origin about the z axis by an angle that depends on the
    reported azimuth of the point. It applies to all the rings, also to those without a row in the table."""
    has_azimuth = azimuth_cos != 0 or azimuth_sin != 0
    if has_azimuth:
        d_elevation = np.where(np.isfinite(d_elevation), d_elevation, 0.0)
    reported_az = np.arctan2(y, x)
    az = reported_az
    for _ in range(4 if origin else 0):  # fixed point for the encoder angle, as in the filter
        az = np.arctan2(y - origin * np.sin(az), x - origin * np.cos(az))
    ox = origin * np.cos(az)
    oy = origin * np.sin(az)
    qx = x - ox
    qy = y - oy
    qh = np.hypot(qx, qy)
    rho = np.hypot(qh, z)
    e = np.arctan2(z, qh) + d_elevation
    a = np.arctan2(qy, qx)
    ce = np.cos(e)
    changed = np.isfinite(rho) & (rho >= MIN_RANGE_M) & np.isfinite(d_elevation)
    # An invalid return stored as (0, 0, 0) stays as it is. The range test above does not cover it when there
    # is a beam origin, as the point then lies at the origin radius from it (the filter does move such points).
    changed &= (x != 0) | (y != 0) | (z != 0)
    if has_azimuth:
        d_azimuth = azimuth_cos * np.cos(reported_az) + azimuth_sin * np.sin(reported_az)
        a = a + d_azimuth
        ox = origin * np.cos(az + d_azimuth)
        oy = origin * np.sin(az + d_azimuth)
    return ox + rho * ce * np.cos(a), oy + rho * ce * np.sin(a), rho * np.sin(e), changed


def correct_cloud(buf, start, cdr, corr):
    """Rewrites x, y, z in place in the serialized PointCloud2 that starts at buf[start] (a writable buffer).

    cdr: ROS 2 serialization (4-byte encapsulation header, 4-byte alignment); otherwise ROS 1 (packed).
    Only the 12 bytes of x, y, z of the points that change are written. Returns how many points changed."""
    if cdr and bytes(buf[start:start + 2]) != b'\x00\x01':
        raise ValueError('not a little-endian CDR message (compressed messages are not supported)')
    base = start + (4 if cdr else 0)
    pos = base

    def u32():
        nonlocal pos
        if cdr:
            pos += (base - pos) % 4
        value = struct.unpack_from('<I', buf, pos)[0]
        pos += 4
        return value

    def u8():
        nonlocal pos
        pos += 1
        return buf[pos - 1]

    def string():
        nonlocal pos
        size = u32()
        pos += size
        return bytes(buf[pos - size:pos]).rstrip(b'\0').decode()

    if not cdr:
        u32()  # header.seq
    u32()  # header.stamp
    u32()
    string()  # header.frame_id
    height = u32()
    width = u32()
    fields = {}
    for _ in range(u32()):
        name = string()
        offset = u32()
        datatype = u8()
        u32()  # count
        fields[name] = (offset, datatype)
    is_bigendian = u8()
    point_step = u32()
    row_step = u32()
    data_size = u32()

    names = ['x', 'y', 'z']
    formats = ['<f4', '<f4', '<f4']
    if is_bigendian or any(fields.get(n, (0, 0))[1] != FLOAT32 for n in names):
        raise ValueError('x, y, z must be little-endian float32 fields')
    if corr.table is not None:
        if fields.get('ring', (0, 0))[1] not in RING_FORMATS:
            raise ValueError('a per-ring table needs a uint8 or uint16 "ring" field')
        names.append('ring')
        formats.append(RING_FORMATS[fields['ring'][1]])
    if height * width == 0:
        return 0
    if data_size < (height - 1) * row_step + width * point_step:
        raise ValueError('PointCloud2 data shorter than height x width points')
    layout = np.dtype({'names': names, 'formats': formats, 'offsets': [fields[n][0] for n in names],
                       'itemsize': point_step})
    points = np.ndarray((height, width), layout, buffer=buf, offset=pos, strides=(row_step, point_step))

    d_elevation = corr.uniform
    if corr.table is not None:
        d_elevation = corr.table[np.minimum(points['ring'], len(corr.table) - 1)]
    with np.errstate(invalid='ignore'):
        *new, changed = corrected_xyz(*(points[n].astype(np.float64) for n in 'xyz'), d_elevation, corr.origin,
                                      corr.azimuth_cos, corr.azimuth_sin)
    for name, values in zip('xyz', new):
        np.copyto(points[name], values, where=changed, casting='same_kind')
    return int(np.count_nonzero(changed))


class Job:
    """The corrections per topic, the time window, and the counters of one run."""

    def __init__(self, config, start, duration):
        self.corrections = {topic: Correction(entry) for topic, entry in config.items()}
        self.start = start
        self.duration = duration
        self.windowed = start > 0 or duration is not None
        self.t0 = 0
        self.t1 = 2**64
        self.topics = {}  # name -> message type
        self.messages = defaultdict(int)  # name -> messages written
        self.points = 0  # points rewritten

    def set_window(self, first_ns):
        """The window is relative to the time of the first message of the bag."""
        if self.windowed:
            self.t0 = first_ns + round(self.start * 1e9)
            if self.duration is not None:
                self.t1 = self.t0 + round(self.duration * 1e9)
        missing = set(self.corrections) - set(self.topics)
        if missing:
            raise ValueError(f'topics of the configuration not in the bag: {sorted(missing)}; it has {sorted(self.topics)}')

    def correction(self, topic, msgtype, encoding='cdr'):
        """Registers one topic of the bag; returns its Correction, or None if it is copied unchanged."""
        self.topics[topic] = msgtype
        corr = self.corrections.get(topic)
        if corr and (msgtype not in POINTCLOUD2 or encoding != 'cdr'):
            raise ValueError(f'{topic} is {msgtype} ({encoding}), not a PointCloud2')
        return corr


# ------------------------------------------------------------------ ROS 1 bag

BAG1_MAGIC = b'#ROSBAG V2.0\n'
BAG1_MSG, BAG1_HEADER, BAG1_INDEX, BAG1_CHUNK, BAG1_CHUNK_INFO, BAG1_CONNECTION = (bytes([op]) for op in (2, 3, 4, 5, 6, 7))


def lz4_ros1(data):
    """LZ4 frame as the ROS 1 reader requires it: independent blocks, content checksum, no content size."""
    return lz4.frame.compress(data, block_linked=False, content_checksum=True, store_size=False)


BAG1_COMPRESS = {'none': bytes, 'bz2': lambda data: bz2.compress(data, 9), 'lz4': lz4_ros1}
BAG1_DECOMPRESS = {'none': bytes, 'bz2': bz2.decompress, 'lz4': lz4.frame.decompress}


def u32(raw, pos=0):
    return struct.unpack_from('<I', raw, pos)[0]


def u64(raw, pos=0):
    return struct.unpack_from('<Q', raw, pos)[0]


def stamp_ns(raw):
    sec, nsec = struct.unpack('<II', raw)
    return sec * 10**9 + nsec


def bag1_fields(header):
    """The name=value fields of a record header."""
    fields = {}
    pos = 0
    while pos < len(header):
        size = u32(header, pos)
        name, _, value = bytes(header[pos + 4:pos + 4 + size]).partition(b'=')
        fields[name] = value
        pos += 4 + size
    return fields


def bag1_record(fields, data):
    header = b''.join(struct.pack('<I', len(k) + 1 + len(v)) + k + b'=' + v for k, v in fields.items())
    return struct.pack('<I', len(header)) + header + struct.pack('<I', len(data)) + data


def bag1_read(f):
    """Reads one record: (header fields, data, the record as stored)."""
    header = f.read(u32(f.read(4)))
    data = f.read(u32(f.read(4)))
    return bag1_fields(header), data, struct.pack('<I', len(header)) + header + struct.pack('<I', len(data)) + data


def bag1_index(f, job):
    """Reads the bag header and the index section. Returns (size of the bag header record, index position,
    connection records as stored, {connection: topic}, {connection: Correction or None},
    {chunk position: (start ns, end ns, {connection: messages})}) and sets the time window."""
    if f.read(len(BAG1_MAGIC)) != BAG1_MAGIC:
        raise ValueError('not a ROS 1 bag, format 2.0')
    head, _, record = bag1_read(f)
    index_pos = u64(head[b'index_pos'])
    if not index_pos:
        raise ValueError('bag without an index (reindex it first)')
    f.seek(index_pos)
    stored = []
    names = {}
    corrections = {}
    for _ in range(u32(head[b'conn_count'])):
        fields, data, raw = bag1_read(f)
        conn = u32(fields[b'conn'])
        stored.append(raw)
        names[conn] = fields[b'topic'].decode()
        corrections[conn] = job.correction(names[conn], bag1_fields(data)[b'type'].decode())
    chunks = {}
    for _ in range(u32(head[b'chunk_count'])):
        fields, data, _ = bag1_read(f)
        chunks[u64(fields[b'chunk_pos'])] = (stamp_ns(fields[b'start_time']), stamp_ns(fields[b'end_time']),
                                             dict(struct.iter_unpack('<II', data)))
    job.set_window(min(start for start, _, _ in chunks.values()))
    return len(record), index_pos, stored, names, corrections, chunks


def scan_bag1(src, job):
    """Dry run: counts messages from the index. Returns the estimated size of the copy."""
    with open(src, 'rb') as f:
        header_size, index_pos, _, names, _, chunks = bag1_index(f, job)
        size = len(BAG1_MAGIC) + header_size + os.path.getsize(src) - index_pos
        positions = sorted(chunks) + [index_pos]
        for pos, following in zip(positions, positions[1:]):
            start, end, counts = chunks[pos]
            if end < job.t0 or start >= job.t1:
                continue
            size += following - pos
            if not job.windowed:
                for conn, count in counts.items():
                    job.messages[names[conn]] += count
                continue
            f.seek(pos)  # the chunk record, then one index record per connection
            f.seek(u32(f.read(4)), 1)
            f.seek(u32(f.read(4)), 1)
            while f.tell() < following:
                fields, data, _ = bag1_read(f)
                inside = sum(job.t0 <= sec * 10**9 + nsec < job.t1 for sec, nsec, _ in struct.iter_unpack('<III', data))
                job.messages[names[u32(fields[b'conn'])]] += inside
    return size


def copy_bag1(src, dst, job):
    with open(src, 'rb') as f, open(dst, 'wb') as out:
        header_size, _, stored, names, corrections, chunks = bag1_index(f, job)
        out.write(BAG1_MAGIC + bytes(header_size))  # the bag header record is written at the end
        infos = []
        for chunk_pos in sorted(chunks):
            if chunks[chunk_pos][1] < job.t0 or chunks[chunk_pos][0] >= job.t1:
                continue
            f.seek(chunk_pos)
            fields, data, _ = bag1_read(f)
            compression = fields[b'compression'].decode()
            buf = bytearray(BAG1_DECOMPRESS[compression](data))
            kept = bytearray()
            index = defaultdict(list)  # connection -> [time, offset in the chunk] entries as stored
            times = []
            pos = 0
            while pos < len(buf):
                body = pos + 8 + u32(buf, pos)
                record = bag1_fields(buf[pos + 4:body - 4])
                end = body + u32(buf, body - 4)
                if record[b'op'] == BAG1_MSG:
                    conn = u32(record[b'conn'])
                    stamp = stamp_ns(record[b'time'])
                    if not job.t0 <= stamp < job.t1:
                        pos = end
                        continue
                    if corrections[conn]:
                        job.points += correct_cloud(buf, body, False, corrections[conn])
                    index[conn].append(record[b'time'] + struct.pack('<I', len(kept)))
                    times.append(stamp)
                    job.messages[names[conn]] += 1
                kept += memoryview(buf)[pos:end]
                pos = end
            if not times:
                continue
            infos.append((out.tell(), min(times), max(times), {conn: len(entries) for conn, entries in index.items()}))
            out.write(bag1_record({b'compression': compression.encode(), b'op': BAG1_CHUNK, b'size': struct.pack('<I', len(kept))},
                                  BAG1_COMPRESS[compression](kept)))
            for conn, entries in index.items():
                out.write(bag1_record({b'ver': struct.pack('<I', 1), b'conn': struct.pack('<I', conn),
                                       b'count': struct.pack('<I', len(entries)), b'op': BAG1_INDEX}, b''.join(entries)))
            progress(f.tell())
        index_pos = out.tell()
        out.write(b''.join(stored))
        for chunk_pos, start, end, counts in infos:
            out.write(bag1_record({b'ver': struct.pack('<I', 1), b'chunk_pos': struct.pack('<Q', chunk_pos),
                                   b'start_time': struct.pack('<II', *divmod(start, 10**9)),
                                   b'end_time': struct.pack('<II', *divmod(end, 10**9)),
                                   b'count': struct.pack('<I', len(counts)), b'op': BAG1_CHUNK_INFO},
                                  b''.join(struct.pack('<II', conn, count) for conn, count in counts.items())))
        head = {b'chunk_count': struct.pack('<I', len(infos)), b'conn_count': struct.pack('<I', len(stored)),
                b'index_pos': struct.pack('<Q', index_pos), b'op': BAG1_HEADER}
        out.seek(len(BAG1_MAGIC))
        out.write(bag1_record(head, b' ' * (header_size - len(bag1_record(head, b'')))))


# ------------------------------------------------------------------ MCAP (ROS 2)

MCAP_MAGIC = b'\x89MCAP0\r\n'
(MCAP_FOOTER, MCAP_SCHEMA, MCAP_CHANNEL, MCAP_MESSAGE, MCAP_CHUNK, MCAP_MESSAGE_INDEX, MCAP_CHUNK_INDEX, MCAP_ATTACHMENT_INDEX,
 MCAP_STATISTICS, MCAP_METADATA_INDEX, MCAP_SUMMARY_OFFSET, MCAP_DATA_END) = (2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 14, 15)
MCAP_COMPRESS = {'': bytes, 'zstd': zstandard.ZstdCompressor(level=3).compress, 'lz4': lz4.frame.compress}
MCAP_DECOMPRESS = {'': lambda data, size: data, 'lz4': lambda data, size: lz4.frame.decompress(data),
                   'zstd': lambda data, size: zstandard.ZstdDecompressor().decompress(data, max_output_size=size)}


def mcap_record(op, content):
    return struct.pack('<BQ', op, len(content)) + content


def mcap_string(buf, pos):
    """Returns the string stored at buf[pos] and the position after it."""
    end = pos + 4 + u32(buf, pos)
    return bytes(buf[pos + 4:end]).decode(), end


class McapFile:
    """The summary section of the source file, and the walk over schema, channel and message records."""

    def __init__(self, f, job):
        self.job = job
        self.schemas = {}  # id -> name
        self.names = {}  # channel -> topic
        self.corrections = {}  # channel -> Correction or None
        f.seek(-37, os.SEEK_END)  # footer record and closing magic
        footer = f.read()
        f.seek(0)
        if f.read(8) != MCAP_MAGIC or footer[29:] != MCAP_MAGIC or footer[0] != MCAP_FOOTER:
            raise ValueError('not a complete MCAP file')
        if not u64(footer, 9):
            raise ValueError('MCAP file without a summary section (reindex it first)')
        f.seek(u64(footer, 9))
        self.summary = []  # (opcode, content) of every summary record
        self.statistics = None
        while True:
            op, size = struct.unpack('<BQ', f.read(9))
            if op == MCAP_FOOTER:
                break
            content = f.read(size)
            self.summary.append((op, content))
            if op == MCAP_STATISTICS:
                self.statistics = content
            self.walk(bytearray(mcap_record(op, content)))
        if self.statistics is None:
            raise ValueError('MCAP file without statistics (reindex it first)')
        job.set_window(u64(self.statistics, 26))  # message_start_time

    def walk(self, buf):
        """Goes through the records of buf: registers schemas and channels, drops the messages outside the
        time window and corrects the clouds of the selected channels. Returns the records kept and their
        message index {channel: [(log time, offset)]}."""
        kept = bytearray()
        index = defaultdict(list)
        pos = 0
        while pos < len(buf):
            op, size = struct.unpack_from('<BQ', buf, pos)
            body = pos + 9
            end = body + size
            if op == MCAP_SCHEMA:
                self.schemas[struct.unpack_from('<H', buf, body)[0]] = mcap_string(buf, body + 2)[0]
            elif op == MCAP_CHANNEL:
                channel, schema = struct.unpack_from('<HH', buf, body)
                self.names[channel], after = mcap_string(buf, body + 4)
                self.corrections[channel] = self.job.correction(self.names[channel], self.schemas.get(schema, ''), mcap_string(buf, after)[0])
            elif op == MCAP_MESSAGE:
                channel, _, log_time = struct.unpack_from('<HIQ', buf, body)
                if not self.job.t0 <= log_time < self.job.t1:
                    pos = end
                    continue
                if self.corrections[channel]:
                    self.job.points += correct_cloud(buf, body + 22, True, self.corrections[channel])
                index[channel].append((log_time, len(kept)))
                self.job.messages[self.names[channel]] += 1
            kept += memoryview(buf)[pos:end]
            pos = end
        return kept, index


def scan_mcap(src, job):
    """Dry run: counts messages from the statistics, or from the message indexes of the chunks of the window."""
    with open(src, 'rb') as f:
        mcap = McapFile(f, job)
        if not job.windowed:
            for channel, count in struct.iter_unpack('<HQ', mcap.statistics[46:]):
                job.messages[mcap.names[channel]] += count
            return os.path.getsize(src)
        size = 0
        for op, content in mcap.summary:
            if op != MCAP_CHUNK_INDEX:
                continue
            start, end, offset, length, offsets_size = struct.unpack_from('<QQQQI', content)
            if end < job.t0 or start >= job.t1:
                continue
            index_size = u64(content, 36 + offsets_size)
            size += length + index_size
            f.seek(offset + length)
            records = f.read(index_size)
            pos = 0
            while pos < len(records):
                _, record_size, channel = struct.unpack_from('<BQH', records, pos)
                entries = struct.iter_unpack('<QQ', records[pos + 15:pos + 9 + record_size])
                job.messages[mcap.names[channel]] += sum(job.t0 <= log_time < job.t1 for log_time, _ in entries)
                pos += 9 + record_size
        return size


def copy_mcap(src, dst, job):
    with open(src, 'rb') as f, open(dst, 'wb') as out:
        mcap = McapFile(f, job)
        f.seek(8)
        out.write(MCAP_MAGIC)
        moved = {}  # position of a record in the source -> in the copy (attachments, metadata)
        chunk_indexes = []
        counts = defaultdict(int)  # channel -> messages written
        times = []  # first and last log time written
        while True:
            position = f.tell()
            op, size = struct.unpack('<BQ', f.read(9))
            if op == MCAP_DATA_END:
                break
            if op == MCAP_MESSAGE_INDEX:  # written again after each chunk
                f.seek(size, os.SEEK_CUR)
            elif op == MCAP_CHUNK:
                start, end, plain_size, crc = struct.unpack('<QQQI', f.read(28))
                if end < job.t0 or start >= job.t1:
                    f.seek(size - 28, os.SEEK_CUR)
                    continue
                compression = f.read(u32(f.read(4))).decode()
                records, index = mcap.walk(bytearray(MCAP_DECOMPRESS[compression](f.read(u64(f.read(8))), plain_size)))
                if not records:
                    continue
                stamps = [log_time for entries in index.values() for log_time, _ in entries]
                if stamps:
                    start = min(stamps)
                    end = max(stamps)
                    times = [min(times[:1] + [start]), max(times[1:] + [end])]
                data = MCAP_COMPRESS[compression](records)
                chunk_start = out.tell()
                out.write(mcap_record(MCAP_CHUNK, struct.pack('<QQQII', start, end, len(records), zlib.crc32(records) if crc else 0,
                                                              len(compression)) + compression.encode() + struct.pack('<Q', len(data)) + data))
                chunk_end = out.tell()
                offsets = b''
                for channel, entries in index.items():
                    offsets += struct.pack('<HQ', channel, out.tell())
                    counts[channel] += len(entries)
                    out.write(mcap_record(MCAP_MESSAGE_INDEX, struct.pack('<HI', channel, 16 * len(entries))
                                          + b''.join(struct.pack('<QQ', *entry) for entry in entries)))
                chunk_indexes.append(struct.pack('<QQQQI', start, end, chunk_start, chunk_end - chunk_start, len(offsets)) + offsets
                                     + struct.pack('<QI', out.tell() - chunk_end, len(compression)) + compression.encode()
                                     + struct.pack('<QQ', len(data), len(records)))
            elif op in (MCAP_SCHEMA, MCAP_CHANNEL, MCAP_MESSAGE):  # records outside chunks
                records, index = mcap.walk(bytearray(mcap_record(op, f.read(size))))
                for channel, entries in index.items():
                    counts[channel] += 1
                    times = [min(times[:1] + [entries[0][0]]), max(times[1:] + [entries[0][0]])]
                out.write(records)
            else:  # attachments, metadata, anything else: as stored
                moved[position] = out.tell()
                out.write(mcap_record(op, f.read(size)))
            progress(position)
        out.write(mcap_record(MCAP_DATA_END, bytes(4)))

        # Summary section: the records of the source in their order, with positions and counts updated.
        summary_start = out.tell()
        groups = []  # [opcode, position, length] of each run of records of one kind
        chunk_count = len(chunk_indexes)
        for op, content in mcap.summary:
            if op == MCAP_SUMMARY_OFFSET:
                continue
            contents = [content]
            if op == MCAP_CHUNK_INDEX:
                contents = chunk_indexes
                chunk_indexes = []
            elif op in (MCAP_ATTACHMENT_INDEX, MCAP_METADATA_INDEX):
                contents = [struct.pack('<Q', moved[u64(content)]) + content[8:]]
            elif op == MCAP_STATISTICS:
                channels = [channel for channel, _ in struct.iter_unpack('<HQ', content[46:])]
                # message count | schema, channel, attachment, metadata counts (kept) | chunk count, first and last time
                contents = [struct.pack('<Q', sum(counts.values())) + content[8:22] + struct.pack('<IQQ', chunk_count, *(times or [0, 0]))
                            + content[42:46] + b''.join(struct.pack('<HQ', channel, counts[channel]) for channel in channels)]
            for item in contents:
                if not groups or groups[-1][0] != op:
                    groups.append([op, out.tell(), 0])
                out.write(mcap_record(op, item))
                groups[-1][2] = out.tell() - groups[-1][1]
        offsets_start = out.tell()
        for group in groups:
            out.write(mcap_record(MCAP_SUMMARY_OFFSET, struct.pack('<BQQ', *group)))
        out.write(mcap_record(MCAP_FOOTER, struct.pack('<QQI', summary_start, offsets_start, 0)) + MCAP_MAGIC)


# ------------------------------------------------------------------ sqlite3 (ROS 2)

def sqlite_open(src, job):
    """Opens the source read-only. Returns (connection, {topic id: topic}, {topic id: Correction or None},
    WHERE clause of the time window)."""
    db = sqlite3.connect('file:' + urllib.parse.quote(os.path.abspath(src)) + '?mode=ro', uri=True)
    names = {}
    corrections = {}
    for topic_id, name, msgtype, encoding in db.execute('SELECT id, name, type, serialization_format FROM topics'):
        names[topic_id] = name
        corrections[topic_id] = job.correction(name, msgtype, encoding)
    job.set_window(db.execute('SELECT MIN(timestamp) FROM messages').fetchone()[0] if job.windowed else 0)
    where = f' WHERE timestamp >= {job.t0} AND timestamp < {min(job.t1, 2**63 - 1)}' if job.windowed else ''
    return db, names, corrections, where


def scan_sqlite(src, job):
    """Dry run: counts messages and bytes with one query."""
    db, names, _, where = sqlite_open(src, job)
    size = 0
    for topic_id, count, nbytes in db.execute('SELECT topic_id, COUNT(*), SUM(LENGTH(data)) FROM messages' + where + ' GROUP BY topic_id'):
        job.messages[names[topic_id]] += count
        size += nbytes
    return size if job.windowed else os.path.getsize(src)


def copy_sqlite(src, dst, job):
    db, names, corrections, where = sqlite_open(src, job)
    out = sqlite3.connect(dst)
    out.execute(f"PRAGMA page_size = {db.execute('PRAGMA page_size').fetchone()[0]}")
    out.execute('PRAGMA journal_mode = OFF')
    out.execute('PRAGMA synchronous = OFF')
    objects = db.execute("SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'").fetchall()
    for kind, name, sql in objects:  # every table as declared in the source; all but the messages copied whole
        if kind == 'table':
            out.execute(sql)
            rows = [] if name == 'messages' else db.execute(f'SELECT * FROM "{name}"').fetchall()
            if rows:
                out.executemany(f'INSERT INTO "{name}" VALUES ({",".join("?" * len(rows[0]))})', rows)
    ids = sorted(row[0] for row in db.execute('SELECT id FROM messages' + where))
    for count, message_id in enumerate(ids):
        row = db.execute('SELECT id, topic_id, timestamp, data FROM messages WHERE id = ?', (message_id,)).fetchone()
        data = row[3]
        if corrections[row[1]]:
            data = bytearray(data)
            job.points += correct_cloud(data, 0, True, corrections[row[1]])
        out.execute('INSERT INTO messages (id, topic_id, timestamp, data) VALUES (?, ?, ?, ?)', (*row[:3], data))
        job.messages[names[row[1]]] += 1
        progress(count, len(ids), 'messages')
    for kind, _, sql in objects:
        if kind != 'table':
            out.execute(sql)
    out.commit()
    out.close()


# ------------------------------------------------------------------ command line

FORMATS = {BAG1_MAGIC[:8]: ('ROS 1 bag', scan_bag1, copy_bag1), MCAP_MAGIC: ('MCAP', scan_mcap, copy_mcap),
           b'SQLite f': ('sqlite3', scan_sqlite, copy_sqlite)}
progress_state = {'next': 0.0, 'total': 0}


def progress(done, total=None, unit='bytes'):
    now = time.monotonic()
    if now >= progress_state['next']:
        progress_state['next'] = now + 10
        total = total or progress_state['total']
        print(f'  {100.0 * done / max(total, 1):5.1f} % of the source {unit}', file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('input', help='ROS 1 .bag, or ROS 2 .mcap or .db3 file')
    parser.add_argument('output', nargs='?', help='file to write (must not exist)')
    parser.add_argument('--config', required=True, help='YAML: {topic: {d_elevation_deg: value or {ring: value}, d_azimuth_cos_deg: value, d_azimuth_sin_deg: value, beam_origin_m: value}}')
    parser.add_argument('--start', type=float, default=0.0, help='write only from this time on [s after the first message]')
    parser.add_argument('--duration', type=float, help='length of the time window to write [s]')
    parser.add_argument('--dry-run', action='store_true', help='report topics, message counts and estimated size; write nothing')
    args = parser.parse_args()

    with open(args.config) as f:
        try:
            job = Job(yaml.safe_load(f), args.start, args.duration)
        except ValueError as error:
            sys.exit(f'error: {error}')
    with open(args.input, 'rb') as f:
        kind, scan, copy = FORMATS.get(f.read(8), (None, None, None))
    if not kind:
        sys.exit(f'{args.input}: not a ROS 1 bag, an MCAP file or a sqlite3 database')
    progress_state['total'] = os.path.getsize(args.input)

    if args.dry_run:
        try:
            size = scan(args.input, job)
        except ValueError as error:
            sys.exit(f'error: {error}')
    else:
        if not args.output or os.path.exists(args.output) or os.path.exists(args.output + '.partial'):
            sys.exit('give an output file that does not exist yet (nor its .partial)')
        try:
            copy(args.input, args.output + '.partial', job)
        except ValueError as error:
            if os.path.exists(args.output + '.partial'):
                os.remove(args.output + '.partial')
            sys.exit(f'error: {error}')
        os.rename(args.output + '.partial', args.output)
        size = os.path.getsize(args.output)
        # A rosbag2 metadata.yaml beside the source describes a full copy just as well (same file name).
        sidecar = os.path.join(os.path.dirname(os.path.abspath(args.input)), 'metadata.yaml')
        target = os.path.join(os.path.dirname(os.path.abspath(args.output)), 'metadata.yaml')
        same_name = os.path.basename(args.input) == os.path.basename(args.output)
        if kind != 'ROS 1 bag' and not job.windowed and same_name and os.path.exists(sidecar) and not os.path.exists(target):
            shutil.copyfile(sidecar, target)

    print(f'{kind}: {args.input} ({progress_state["total"]} bytes)')
    for topic in sorted(job.topics):
        action = 'CORRECT' if topic in job.corrections else 'copy   '
        print(f'  {action} {job.messages[topic]:9d}  {topic}  [{job.topics[topic]}]')
    what = 'estimated size of the copy' if args.dry_run else f'written {args.output}'
    print(f'{what}: {size} bytes, {sum(job.messages.values())} messages' + ('' if args.dry_run else f', {job.points} points rewritten'))


if __name__ == '__main__':
    main()
