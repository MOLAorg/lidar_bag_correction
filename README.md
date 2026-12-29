# lidar_bag_correction

`lidar_correct_bag.py` writes a copy of a recording in which the points of selected
`sensor_msgs/PointCloud2` topics carry a correction of their elevation angle, of their azimuth, or
of both. Every reader of the copy (any odometry or mapping method, any tool) then sees the same
corrected points, with no change in its code or configuration.

A small error in the beam elevations of a spinning LiDAR, a fraction of a degree, makes the ground
and every horizontal surface look like a shallow cone. Odometry built on such clouds bends against
gravity at a constant rate per meter traveled. An error of the azimuth once per turn of the sensor
does the same to the heading: a straight street looks like a shallow V. Writing a corrected copy of
the recording is the simplest way to give every method the same corrected input.

Containers: ROS 1 `.bag`, ROS 2 `.mcap`, ROS 2 `.db3` (sqlite3). The copy has the format of the
source.

## Requirements

Python 3 with `numpy`, `PyYAML`, `lz4` and `zstandard`. No ROS installation is needed.

```
pip install numpy pyyaml lz4 zstandard
```

The verification scripts in `verify/` also need `rosbags` and, optionally, `mcap`.

## Usage

```
lidar_correct_bag.py --config corr.yaml [--start S] [--duration S] [--dry-run] INPUT [OUTPUT]
```

- `INPUT`: one file (`.bag`, `.mcap` or `.db3`). A sequence made of several bags is processed bag
  by bag.
- `OUTPUT`: the file to write. It must not exist. It is written as `OUTPUT.partial` and renamed when
  complete, so an interrupted run never leaves a file with the final name.
- `--dry-run`: prints the topics, the message counts and the estimated size of the copy; writes
  nothing.
- `--start`, `--duration` (seconds, relative to the first message of the bag): write only that time
  window. Meant for tests. A window that does not start at 0 loses latched messages such as
  `/tf_static`.

It runs in one thread and uses about 80 MB of memory. On an uncompressed recording it copies about
50 MB/s; the copy has the size of the source.

### Configuration

One entry per topic:

```yaml
/lidar/points:
  d_elevation_deg: 0.1            # one value for all points, or
  # d_elevation_deg: {0: 0.012, 1: -0.031, 5: 0.02}   # a table per ring; rings without a row are untouched
  # d_azimuth_cos_deg: 0.03       # optional, azimuth error once per turn: cosine term
  # d_azimuth_sin_deg: 0.0        # optional, sine term
  # beam_origin_m: 0.015          # optional, radius of the circle of beam origins
```

A table needs a `ring` field of type uint8 or uint16; a cloud without one accepts only the uniform
value. A topic of the configuration that is not in the bag, or is not a PointCloud2, is an error.
`config/` holds three examples; their values are not the calibration of any sensor.

## Model and sign convention

The geometry is the elevation term of `mp2p_icp_filters::FilterBeamCorrection`
([mp2p_icp](https://github.com/MOLAorg/mp2p_icp)), with the same operations in the same order in
float64, rounded to float32 at the end. Each point `p`, in the frame of the cloud, is read as a ray
from its beam origin `o = b (cos th, sin th, 0)` (`th`: azimuth of the point, `b = beam_origin_m`,
zero by default), with range `rho`, elevation `e` and azimuth `a` about `o`, and replaced by

```
p' = o + rho * (cos(e + d) cos a, cos(e + d) sin a, sin(e + d))
```

`d` (`d_elevation_deg`) is **added to the reported elevation**: it is the true elevation minus the
reported one, as in the filter. Range and azimuth do not change with it. A positive `d` raises far
points.

The azimuth term is not in the filter. With `az` the reported azimuth of the point (x forward, z up,
counterclockwise positive; the encoder angle `th` when there is a beam origin), the point and its
beam origin turn about the z axis by

```
d_azimuth_cos_deg * cos(az) + d_azimuth_sin_deg * sin(az)
```

degrees, **added to the reported azimuth**. A positive cosine term moves the points ahead and those
behind to the left (+y). It is the same for all the rings, also for those without a row in an
elevation table, and it must be applied to clouds that are not compensated for the motion yet. At
least one of the elevation and the azimuth must be given.

The cloud must be in the frame of the sensor, which is the case for the usual driver outputs. The
other terms of the filter (azimuth by ring, range, range scale, offsets, per-ring azimuth offsets of
the beam origin) are not implemented.

Points that are never changed, bit for bit: any coordinate NaN or infinite; exactly (0, 0, 0);
closer than 1 cm to their beam origin (the filter's `min_range`); rings without a row in a table,
unless there is an azimuth term.

One deliberate difference with the filter: with `beam_origin_m` of 1 cm or more, the filter moves
the (0, 0, 0) points that mark invalid returns in organized clouds by up to 0.03 mm, enough for them
to stop being exactly zero. The tool leaves them alone.

## What is and is not rewritten

- In a selected cloud only the 12 bytes of x, y, z (float32) of the points that change are written,
  in place in the data buffer. Header, layout, the other fields, padding and `is_dense` keep their
  bytes; the message keeps its size.
- Everything else is copied at record level and never decoded: payloads, timestamps (MCAP: log
  time, publish time and sequence number), connection records with their type definitions (ROS 1),
  schema and channel records with their QoS metadata (MCAP), all tables but the messages (sqlite3),
  attachments and metadata records (MCAP). Messages keep their order and their chunk; chunks keep the
  compression of the source (none, lz4 or bz2 in ROS 1; none, lz4 or zstd in MCAP). Indexes are
  written again (chunk and message indexes, chunk information, summary offsets, statistics), with
  their CRC fields set to "not computed" except the per-chunk CRC of MCAP when the source has one.
- A `metadata.yaml` beside a ROS 2 source is copied beside the output when the whole bag is written
  under the same file name. Readers given the `.mcap` file itself do not need it; readers given the
  directory do.
- Not supported, refused with an error: big-endian clouds, x, y, z that are not float32, bags
  without an index or summary, message-compressed ROS 2 bags. File-compressed ROS 2 bags must be
  decompressed first.
- Time windows: the sqlite3 `metadata` table and the MCAP `rosbag2` metadata record are copied as
  they are, so the counts they hold are those of the whole bag; no `metadata.yaml` is written.

## Verification

`verify/check_copy.py` checks a copy against its source and shares no code with the tool. It reads
both with the `rosbags` readers and decoders (and the `mcap` reference library when installed), and
compares each selected cloud with an independent float64 formula: a rotation of each point in its
vertical plane about its beam origin, and then about the vertical axis for the azimuth term, instead
of the tool's spherical coordinates. It prints a JSON report and exits with status 1 if any check
fails.

```
verify/check_copy.py --config corr.yaml [--start S] [--duration S] [--every N] [--dump DIR] SOURCE COPY
```

`verify/unit_test.py` builds synthetic clouds (both serializations, odd field layouts with padding,
row padding, uint8 and uint16 rings, per-ring tables with a beam origin, azimuth terms, NaN,
infinite, zero and near points, and the refused cases) and checks the tool against the same formula.

`verify/filter_compare.py` runs clouds dumped by `check_copy.py --dump` through
`FilterBeamCorrection` itself, with the mp2p_icp command line tools of a built workspace, and compares
the results bit for bit.

Results on real recordings, in all three containers (ROS 1 with uncompressed, lz4 and bz2 chunks;
MCAP uncompressed and with zstd chunks; sqlite3), with uniform corrections, per-ring tables and a beam
origin:

- The largest difference to the float64 formula is 0.0076 mm: the float32 rounding of a coordinate
  of about 100 m. All but a few tens of points in hundreds of millions are bit-identical to the
  rounded float64 value; the rest are one float32 step away.
- 0 bytes differ in the other fields of the points, in the rest of each message and in row padding,
  and no point that must not move was changed.
- Against `FilterBeamCorrection` itself, the output is bit-identical on every point that is not
  (0, 0, 0), in 15 clouds with about one million points.
- Containers: same connections, same sequence of (topic, timestamp, size) for all messages, and equal
  sha256 of every payload outside the selected topics. MCAP copies were also read back with the
  reference `mcap` library (records, chunk and message indexes, statistics).

Not verified on real data: clouds holding NaN points and organized clouds with row padding. Both are
covered only by `verify/unit_test.py`.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
