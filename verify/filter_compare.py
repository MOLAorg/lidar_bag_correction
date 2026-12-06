#!/usr/bin/env python3
"""Compares the tool's points with those of mp2p_icp_filters::FilterBeamCorrection itself, run through the
mp2p_icp command line tools of a built workspace (txt2mm, mm-filter, mm2ply), on clouds dumped by
check_copy.py --dump (pairs <name>_src.txt / <name>_copy.txt with columns x y z 0 ring 0; nine significant
digits, which is exact for float32). The filter's output is read back from a binary PLY, so the comparison is
bit for bit.

Usage: filter_compare.py <workspace> <corr.yaml> <topic> <dump_dir> [filter.yaml]
With filter.yaml (a list with one FilterBeamCorrection entry, as used with MOLA's observation prefilter) that
file is used as is; otherwise the filter parameters are generated from the tool's configuration.
"""
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ws, config_file, topic, dump_dir = sys.argv[1:5]
entry = yaml.safe_load(open(config_file))[topic]
work = tempfile.mkdtemp(dir=dump_dir)
if len(sys.argv) > 5:
    stages = yaml.safe_load(open(sys.argv[5]))
else:
    value = entry['d_elevation_deg']
    table = value if isinstance(value, dict) else {ring: value for ring in range(256)}
    params = {'pointcloud_layer': 'raw', 'sensor_pose': [0, 0, 0, 0, 0, 0], 'beam_origin_m': float(entry.get('beam_origin_m', 0.0)),
              'beams': [{'ring': int(r), 'd_elevation_deg': float(v)} for r, v in sorted(table.items())]}
    stages = [{'class_name': 'mp2p_icp_filters::FilterBeamCorrection', 'params': params}]
pipeline = os.path.join(work, 'pipeline.yaml')
yaml.safe_dump({'filters': stages}, open(pipeline, 'w'))


def run(cmd):
    subprocess.run(['bash', '-c', f'source {ws}/install/setup.bash && {cmd}'], check=True, stdout=subprocess.DEVNULL)


for src in sorted(glob.glob(os.path.join(dump_dir, '*_src.txt'))):
    mine = np.loadtxt(src.replace('_src.txt', '_copy.txt'))[:, :3].astype(np.float32)
    before = np.loadtxt(src)[:, :3].astype(np.float32)
    run(f'txt2mm -i {src} -o {work}/in.mm -f xyzirt && mm-filter -i {work}/in.mm -o {work}/out.mm -p {pipeline} -v ERROR'
        f' && cd {work} && rm -f out*.ply && mm2ply -i out.mm -o out -b --export-fields x,y,z')
    out = glob.glob(os.path.join(work, 'out*.ply'))
    ply = open(out[0], 'rb').read()
    header, _, body = ply.partition(b'end_header\n')
    assert header.count(b'property float') == 3 and b'binary_little_endian' in header, header
    theirs = np.frombuffer(body, '<f4').reshape(-1, 3)
    assert len(theirs) == len(mine)
    zero = (before == 0).all(axis=1)
    diff = np.abs(mine.astype(np.float64) - theirs.astype(np.float64))
    same = (mine.view('<u4') == theirs.view('<u4')).all(axis=1)
    moved = (mine != before).any(axis=1)
    print(f'{os.path.basename(src)}: {len(mine)} points, {int(moved.sum())} moved by the tool (max {np.abs(mine - before).max() * 1e3:.1f} mm); '
          f'tool vs filter on the non-zero points: max abs diff {diff[~zero].max() * 1e3:.6f} mm, '
          f'{int(same[~zero].sum())} of {int((~zero).sum())} bit-identical; '
          f'(0,0,0) points: {int(zero.sum())}, of which the filter moved {int((theirs[zero] != 0).any(axis=1).sum())}'
          + (f' (by up to {np.abs(theirs[zero]).max() * 1e3:.4f} mm)' if zero.any() else ''))
