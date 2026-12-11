#!/usr/bin/env python3
"""Lidar odometry (KISS-ICP) on Ouster scans from consecutive ROS1 bags.

Writes a TUM-format trajectory (t x y z qx qy qz qw) in the lidar frame, starting at identity.
"""
import argparse
from pathlib import Path

import numpy as np
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation

ts = get_typestore(Stores.ROS1_NOETIC)


def decode_scan(msg):
    n = msg.width * msg.height
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step)
    xyz = np.ascontiguousarray(raw[:, 0:12]).view(np.float32).reshape(n, 3).astype(np.float64)
    t = np.ascontiguousarray(raw[:, 20:24]).view(np.uint32).reshape(n).astype(np.float64)
    ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0)
    return xyz[ok], t[ok]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("bags", nargs="+", help="bags in recording order")
    p.add_argument("--topic", default="/ouster/points")
    p.add_argument("--max-range", type=float, default=60.0)
    p.add_argument("--min-range", type=float, default=1.0)
    a = p.parse_args()

    cfg = KISSConfig()
    cfg.data.max_range = a.max_range
    cfg.data.min_range = a.min_range
    cfg.mapping.voxel_size = 0.5
    odom = KissICP(cfg)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    poses, stamps = [], []
    for bag in a.bags:
        with Reader(bag) as r:
            conns = [c for c in r.connections if c.topic == a.topic]
            for c, _, raw in r.messages(connections=conns):
                m = ts.deserialize_ros1(raw, c.msgtype)
                xyz, t = decode_scan(m)
                span = t.max() - t.min()
                tn = (t - t.min()) / span if span > 0 else np.zeros_like(t)
                odom.register_frame(xyz, tn)
                poses.append(odom.last_pose.copy())
                stamps.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        print(f"{Path(bag).name}: {len(poses)} scans so far")

    with open(out / "lidar_odometry_tum.txt", "w") as f:
        for t, T in zip(stamps, poses):
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            f.write(f"{t:.6f} {T[0,3]:.6f} {T[1,3]:.6f} {T[2,3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")

    length = np.linalg.norm(np.diff([T[:3, 3] for T in poses], axis=0), axis=1).sum()
    print(f"{len(poses)} scans, path length {length:.1f} m -> {out}")


if __name__ == "__main__":
    main()
