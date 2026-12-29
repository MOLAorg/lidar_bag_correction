#!/usr/bin/env python3
"""Synthetic layouts for correct_cloud(): both serializations, frame_id lengths that exercise the CDR
alignment, fields in odd order with padding, row padding, uint8 and uint16 rings, a per-ring table with a beam
origin, and invalid points (NaN, inf, exactly zero, closer than 1 cm). Messages are built by rosbags; the
expected points come from check_copy.expected_xyz. Usage: unit_test.py   (exit status 1 on failure)"""
import math
import os
import sys

import numpy as np
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from check_copy import expected_xyz  # noqa: E402
from lidar_correct_bag import Correction, correct_cloud, corrected_xyz  # noqa: E402

rng = np.random.default_rng(1)
failures = 0
cases = 0
for ros1 in (False, True):
    store = get_typestore(Stores.ROS1_NOETIC if ros1 else Stores.ROS2_JAZZY)
    T = store.types
    Header, Time, Field, Cloud = (T['std_msgs/msg/Header'], T['builtin_interfaces/msg/Time'], T['sensor_msgs/msg/PointField'], T['sensor_msgs/msg/PointCloud2'])
    for frame in ('', 'a', 'os', 'lid', 'base_link'):
        for ring_type, ring_fmt in ((2, 'u1'), (4, '<u2'), (None, None)):
            for config in ({'d_elevation_deg': 0.2}, {'d_elevation_deg': {0: 0.1, 3: -0.3, 7: 0.25}, 'beam_origin_m': 0.02},
                           {'d_azimuth_cos_deg': 0.3, 'd_azimuth_sin_deg': -0.2},
                           {'d_elevation_deg': -0.2, 'd_azimuth_cos_deg': 0.3, 'beam_origin_m': 0.02},
                           {'d_elevation_deg': {0: 0.1, 3: -0.3, 7: 0.25}, 'd_azimuth_sin_deg': 0.25}):
                if ring_type is None and isinstance(config.get('d_elevation_deg'), dict):
                    continue
                height, width = 4, 50
                # Odd order and padding: intensity (f4) @0, z @5, pad, x @12, ring @17, y @20, t (f8) @24; point 35 bytes; row padding 7.
                names = [('intensity', 0, 7), ('z', 5, 7), ('x', 12, 7), ('y', 20, 7), ('t', 24, 8)] + ([('ring', 17, ring_type)] if ring_type else [])
                point_step, row_step = 35, 35 * width + 7
                data = rng.integers(0, 256, height * row_step, dtype=np.uint8)
                layout = np.dtype({'names': ['x', 'y', 'z'] + (['ring'] if ring_type else []), 'formats': ['<f4'] * 3 + ([ring_fmt] if ring_type else []),
                                   'offsets': [12, 20, 5] + ([17] if ring_type else []), 'itemsize': point_step})
                pts = np.ndarray((height, width), layout, buffer=data, strides=(row_step, point_step))
                xyz = rng.normal(0, 20, (height, width, 3)).astype(np.float32)
                xyz[0, 0] = np.nan
                xyz[0, 1] = (1, np.nan, 2)
                xyz[0, 2] = (np.inf, 1, 2)
                xyz[0, 3] = 0
                xyz[0, 4] = (0.003, 0.004, 0.001) if 'beam_origin_m' not in config else (0.0205, 0.0, 0.001)
                for i, c in enumerate('xyz'):
                    pts[c] = xyz[:, :, i]
                if ring_type:
                    pts['ring'] = rng.integers(0, 10, (height, width))
                msg = Cloud(header=Header(seq=7, stamp=Time(sec=5, nanosec=6), frame_id=frame) if ros1 else Header(stamp=Time(sec=5, nanosec=6), frame_id=frame),
                            height=height, width=width, fields=[Field(name=n, offset=o, datatype=d, count=1) for n, o, d in names],
                            is_bigendian=False, point_step=point_step, row_step=row_step, data=data.copy(), is_dense=False)
                raw = bytes(store.serialize_ros1(msg, 'sensor_msgs/msg/PointCloud2') if ros1 else store.serialize_cdr(msg, 'sensor_msgs/msg/PointCloud2'))
                prefix = b'\xAA' * 13  # the message does not start at the beginning of the buffer
                buf = bytearray(prefix + raw + b'\xBB' * 5)
                changed = correct_cloud(buf, len(prefix), not ros1, Correction(config))
                out = (store.deserialize_ros1 if ros1 else store.deserialize_cdr)(bytes(buf[len(prefix):len(prefix) + len(raw)]), 'sensor_msgs/msg/PointCloud2')
                new = np.ndarray((height, width), layout, buffer=out.data.copy(), strides=(row_step, point_step))
                # 1. Nothing but x, y, z bytes changed, in the message or around it.
                a = np.frombuffer(prefix + raw + b'\xBB' * 5, np.uint8).copy()
                b = np.frombuffer(bytes(buf), np.uint8).copy()
                at = len(prefix) + raw.find(data.tobytes())
                mask = np.zeros(len(a), bool)
                for r in range(height):
                    for off in (12, 20, 5):
                        idx = at + r * row_step + np.arange(width) * point_step + off
                        for k in range(4):
                            mask[idx + k] = True
                ok = bool((a[~mask] == b[~mask]).all()) and len(a) == len(b)
                # 2. Expected values.
                value = config.get('d_elevation_deg', 0.0)
                turn = [math.radians(config.get(f'd_azimuth_{term}_deg', 0.0)) for term in ('cos', 'sin')]
                origin = config.get('beam_origin_m', 0.0)
                p = xyz.reshape(-1, 3).astype(np.float64)
                d = np.full(len(p), math.radians(value)) if not isinstance(value, dict) else np.array([math.radians(value[r]) if r in value else np.nan for r in pts['ring'].ravel().tolist()])
                if any(turn):
                    d = np.where(np.isfinite(d), d, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    rho = np.hypot(np.hypot(p[:, 0], p[:, 1]) - origin, p[:, 2])
                    keep = ~np.isfinite(p).all(axis=1) | (p == 0).all(axis=1) | ~(rho >= 0.01) | ~np.isfinite(d)
                    ex, ey, ez = expected_xyz(p[:, 0], p[:, 1], p[:, 2], d, origin, *turn)
                got = np.stack([new['x'].ravel(), new['y'].ravel(), new['z'].ravel()], axis=1)
                same_bits = (got.view('<u4') == xyz.reshape(-1, 3).view('<u4')).all(axis=1)
                expected = np.stack([ex, ey, ez], axis=1)
                still = (expected.astype(np.float32) == xyz.reshape(-1, 3)).all(axis=1)  # correction too small to see
                ok &= bool(same_bits[keep].all()) and not (same_bits & ~still)[~keep].any() and changed == int((~keep).sum())
                ok &= bool(keep[:5].all())  # the five planted invalid points
                err = np.abs(got[~keep] - expected[~keep]).max()
                ok &= err < 5e-6
                cases += 1
                if not ok:
                    failures += 1
                    print('FAIL', dict(ros1=ros1, frame=frame, ring=ring_fmt, config=config, err=err, changed=changed, expect=int((~keep).sum())))
# Signs, on points whose answer is known: d_azimuth_cos turns a point ahead to the left and one behind to the
# left too; d_azimuth_sin turns a point at the left backwards and one at the right backwards.
for config, sign in (({'d_azimuth_cos_deg': 1.0}, ((10, 0, 0, 1), (-10, 0, 0, 1), (0, 10, 0, 0), (0, -10, 0, 0))),
                     ({'d_azimuth_sin_deg': 1.0}, ((10, 0, 0, 0), (-10, 0, 0, 0), (0, 10, -1, 0), (0, -10, -1, 0)))):
    corr = Correction(config)
    for x, y, dx, dy in sign:
        cases += 1
        nx, ny, _, _ = corrected_xyz(np.array([float(x)]), np.array([float(y)]), np.zeros(1), 0.0, 0.0, corr.azimuth_cos, corr.azimuth_sin)
        shift = 10 * math.sin(math.radians(1.0))
        if abs(nx[0] - x - dx * shift) > 0.002 or abs(ny[0] - y - dy * shift) > 0.002:
            failures += 1
            print('FAIL sign', config, (x, y), (nx[0], ny[0]))
# Azimuth of points right above their beam origin: the encoder angle is undefined there, their own azimuth is not.
angle = np.linspace(-math.pi, math.pi, 1000)
radius = 0.02 + np.linspace(-1e-9, 1e-9, 1000)
p = (radius * np.cos(angle), radius * np.sin(angle), np.full(1000, 5.0))
terms = (0.0, 0.02, math.radians(0.3), math.radians(-0.2))
cases += 1
if np.abs(np.stack(corrected_xyz(*p, *terms)[:3]) - np.stack(expected_xyz(*p, *terms))).max() > 1e-6:
    failures += 1
    print('FAIL azimuth of points above the beam origin')
# Refusals: big-endian data, float64 coordinates, per-ring table without a ring field, values that are not finite.
store = get_typestore(Stores.ROS2_JAZZY)
T = store.types
def cloud(fields, bigendian=False):
    m = T['sensor_msgs/msg/PointCloud2'](header=T['std_msgs/msg/Header'](stamp=T['builtin_interfaces/msg/Time'](sec=0, nanosec=0), frame_id='x'), height=1, width=2,
                                         fields=[T['sensor_msgs/msg/PointField'](name=n, offset=o, datatype=d, count=1) for n, o, d in fields],
                                         is_bigendian=bigendian, point_step=32, row_step=64, data=np.zeros(64, np.uint8), is_dense=True)
    return bytearray(store.serialize_cdr(m, 'sensor_msgs/msg/PointCloud2'))
xyz32 = [('x', 0, 7), ('y', 4, 7), ('z', 8, 7)]
for name, buf, config in (('big-endian', cloud(xyz32, True), {'d_elevation_deg': 0.1}), ('float64 xyz', cloud([('x', 0, 8), ('y', 8, 8), ('z', 16, 8)]), {'d_elevation_deg': 0.1}),
                          ('nothing to correct', cloud(xyz32), {'beam_origin_m': 0.02}), ('unknown key', cloud(xyz32), {'d_elevation_deg': 0.1, 'd_azimuth_deg': 0.1}),
                          ('azimuth NaN', cloud(xyz32), {'d_elevation_deg': 0.1, 'd_azimuth_cos_deg': math.nan}), ('azimuth inf', cloud(xyz32), {'d_azimuth_sin_deg': math.inf}),
                          ('elevation NaN', cloud(xyz32), {'d_elevation_deg': math.nan}), ('elevation NaN in a table', cloud(xyz32 + [('ring', 12, 2)]), {'d_elevation_deg': {0: math.nan}}),
                          ('beam origin inf', cloud(xyz32), {'d_elevation_deg': 0.1, 'beam_origin_m': math.inf}),
                          ('table without ring', cloud(xyz32), {'d_elevation_deg': {0: 0.1}}), ('float ring', cloud(xyz32 + [('ring', 12, 7)]), {'d_elevation_deg': {0: 0.1}})):
    cases += 1
    try:
        correct_cloud(buf, 0, True, Correction(config))
        failures += 1
        print('FAIL: accepted', name)
    except ValueError:
        pass
print(f'{cases} cases, {failures} failures')
sys.exit(1 if failures else 0)
