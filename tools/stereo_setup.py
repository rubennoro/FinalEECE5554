#!/usr/bin/env python3
"""Build ORB-SLAM3 stereo inputs for a NEU camera pair (left right), e.g. `stereo_setup.py 1 3`.

Writes
  ORB_SLAM3/Examples/Stereo/NEU_stereo_cam<L>_cam<R>.yaml   intrinsics of both cameras plus Stereo.T_c1_c2
  ../datasets/neu_converted/stereo_cam<L>_cam<R>/           EuRoC layout: mav0/cam0 = left, mav0/cam1 = right, times.txt

Stereo.T_c1_c2 maps right-camera coordinates into the left-camera frame, so it is the inverse of the Kalibr chain
T_cR_cL = T_cR_cR-1 * ... * T_cL+1_cL taken from calibration/cams_calib.yaml. ORB and viewer parameters are copied from
NEU_cam0.yaml so mono and stereo runs differ only in the camera setup. The frames are symlinks into the per-camera
folders made by bag_to_euroc.py; the cameras are hardware triggered, so left and right timestamps are identical.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ORB = ROOT / "ORB_SLAM3/Examples"
CALIB = ROOT / "calibration/cams_calib.yaml"
CONV = ROOT.parent / "datasets/neu_converted"
THDEPTH = 60.0  # in baselines, the EuRoC default


def chain(calib, left, right):
    """Transform from left-camera to right-camera coordinates (Kalibr T_cn_cnm1 chain, cameras left < right)."""
    m = np.eye(4)
    for n in range(left + 1, right + 1):
        m = np.array(calib[f"cam{n}"]["T_cn_cnm1"]) @ m
    return m


def camera_block(prefix, cam):
    fx, fy, cx, cy = cam["intrinsics"]
    k1, k2, p1, p2 = cam["distortion_coeffs"]
    return (f"{prefix}.fx: {fx!r}\n{prefix}.fy: {fy!r}\n{prefix}.cx: {cx!r}\n{prefix}.cy: {cy!r}\n\n"
            f"{prefix}.k1: {k1!r}\n{prefix}.k2: {k2!r}\n{prefix}.p1: {p1!r}\n{prefix}.p2: {p2!r}\n\n")


def write_settings(calib, left, right, path):
    cl, cr = calib[f"cam{left}"], calib[f"cam{right}"]
    if cl["resolution"] != cr["resolution"]:
        raise SystemExit("cameras have different resolutions")
    w, h = cl["resolution"]
    t_c1_c2 = np.linalg.inv(chain(calib, left, right))
    rows = ",\n         ".join(",".join(f"{v:.12f}" for v in row) for row in t_c1_c2)
    mono = (ORB / "Monocular/NEU_cam0.yaml").read_text()
    tail = mono[re.search(r"#-+\n# ORB Parameters", mono).start():]
    text = (
        "%YAML:1.0\n\n"
        f"# NEU stereo pair: left = cam{left}, right = cam{right}, baseline {np.linalg.norm(t_c1_c2[:3, 3]):.3f} m\n"
        'File.version: "1.0"\n\nCamera.type: "PinHole"\n\n'
        + camera_block("Camera1", cl) + camera_block("Camera2", cr)
        + f"Camera.width: {w}\nCamera.height: {h}\n\nCamera.fps: 20\n\nCamera.RGB: 1\n\n"
        f"Stereo.ThDepth: {THDEPTH}\n"
        "Stereo.T_c1_c2: !!opencv-matrix\n  rows: 4\n  cols: 4\n  dt: f\n"
        f"  data: [{rows}]\n\n" + tail
    )
    path.write_text(text)


def make_sequence(left, right, seq):
    lt = np.loadtxt(CONV / f"isec_cam{left}/times.txt", dtype=np.int64)
    rt = np.loadtxt(CONV / f"isec_cam{right}/times.txt", dtype=np.int64)
    if len(lt) != len(rt) or (lt != rt).any():
        raise SystemExit("left and right timestamps differ; frames cannot be paired by filename")
    for cam, src in (("cam0", left), ("cam1", right)):
        link = seq / "mav0" / cam / "data"
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((CONV / f"isec_cam{src}/mav0/cam0/data").resolve())
    (seq / "times.txt").write_text((CONV / f"isec_cam{left}/times.txt").read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("left", type=int)
    p.add_argument("right", type=int)
    a = p.parse_args()
    if not 0 <= a.left < a.right <= 4:
        raise SystemExit("use left < right among the forward-facing cameras 0-4")
    calib = yaml.safe_load(CALIB.read_text())
    name = f"cam{a.left}_cam{a.right}"
    settings = ORB / f"Stereo/NEU_stereo_{name}.yaml"
    write_settings(calib, a.left, a.right, settings)
    seq = CONV / f"stereo_{name}"
    make_sequence(a.left, a.right, seq)
    print(f"wrote {settings}\nwrote {seq}")


if __name__ == "__main__":
    main()
