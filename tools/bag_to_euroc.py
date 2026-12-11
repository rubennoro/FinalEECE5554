#!/usr/bin/env python3
"""Convert one or more consecutive ROS1 .bag files into the EuRoC (ASL) layout that ORB-SLAM3's mono_euroc example reads.

Output:
  OUT/mav0/cam0/data/<ns>.png  (grayscale)
  OUT/times.txt                (cam0 timestamps in ns, one per line)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

ts = get_typestore(Stores.ROS1_NOETIC)


def stamp_ns(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def to_gray(msg):
    ch = {"mono8": 1, "bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}[msg.encoding]
    img = np.asarray(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, ch)
    if ch == 1:
        return img[:, :, 0]
    code = {"bgr8": cv2.COLOR_BGR2GRAY, "rgb8": cv2.COLOR_RGB2GRAY,
            "bgra8": cv2.COLOR_BGRA2GRAY, "rgba8": cv2.COLOR_RGBA2GRAY}[msg.encoding]
    return cv2.cvtColor(img, code)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("bags", nargs="+", help="bags in recording order")
    p.add_argument("--cam0", required=True, help="image topic for cam0")
    a = p.parse_args()

    out = Path(a.out)
    img_dir = out / "mav0/cam0/data"
    img_dir.mkdir(parents=True, exist_ok=True)

    cam0_times = []
    for bag in a.bags:
        with Reader(bag) as r:
            conns = [c for c in r.connections if c.topic == a.cam0]
            if not conns:
                raise SystemExit(f"{bag}: topic not in bag: {a.cam0}")
            for c, _, raw in r.messages(connections=conns):
                m = ts.deserialize_ros1(raw, c.msgtype)
                t = stamp_ns(m)
                cv2.imwrite(str(img_dir / f"{t}.png"), to_gray(m))
                cam0_times.append(t)

    cam0_times.sort()
    (out / "times.txt").write_text("\n".join(map(str, cam0_times)) + "\n")
    print(f"{len(cam0_times)} cam0 frames -> {out}")


if __name__ == "__main__":
    main()
