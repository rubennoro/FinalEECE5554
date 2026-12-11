#!/usr/bin/env python3
"""Absolute trajectory error (ATE) of an ORB-SLAM3 trajectory vs ground truth.

Monocular SLAM has unknown scale, so the estimate is aligned to ground truth with a
Sim(3) Umeyama fit (rotation, translation and scale) over associated positions.
Estimate files: "t x y z qx qy qz qw" (t in seconds or nanoseconds).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path, delimiter=None):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append([float(v) for v in (line.split(delimiter) if delimiter else line.split())])
    return np.array(rows)


def to_seconds(t):
    return t * 1e-9 if t.max() > 1e14 else t


def associate(t_est, t_gt, max_diff):
    idx = np.clip(np.searchsorted(t_gt, t_est), 1, len(t_gt) - 1)
    left_closer = np.abs(t_est - t_gt[idx - 1]) < np.abs(t_est - t_gt[idx])
    idx = np.where(left_closer, idx - 1, idx)
    ok = np.abs(t_est - t_gt[idx]) <= max_diff
    return np.flatnonzero(ok), idx[ok]


def umeyama(src, dst, with_scale=True):
    """Sim(3) alignment dst ~ s * R @ src + t; with_scale=False fixes s=1 (rigid SE(3))."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(d0.T @ s0 / len(src))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    r = u @ sign @ vt
    scale = np.trace(np.diag(d) @ sign) / s0.var(0).sum() if with_scale else 1.0
    return scale, r, mu_d - scale * r @ mu_s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--est", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--gt-format", choices=["euroc", "tum"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-diff", type=float, default=0.02, help="max timestamp gap in seconds")
    a = p.parse_args()

    est = load(a.est)
    gt = load(a.gt, "," if a.gt_format == "euroc" else None)
    t_est, t_gt = to_seconds(est[:, 0]), to_seconds(gt[:, 0])
    order = np.argsort(t_est)
    est, t_est = est[order], t_est[order]

    ie, ig = associate(t_est, t_gt, a.max_diff)
    if len(ie) < 3:
        raise SystemExit(f"{a.name}: only {len(ie)} poses matched ground truth")
    p_est, p_gt = est[ie, 1:4], gt[ig, 1:4]

    scale, rot, trans = umeyama(p_est, p_gt)
    aligned = scale * p_est @ rot.T + trans
    err = np.linalg.norm(aligned - p_gt, axis=1)
    path_len = np.linalg.norm(np.diff(p_gt, axis=0), axis=1).sum()

    res = {
        "name": a.name,
        "matched_poses": int(len(ie)),
        "estimate_poses": int(len(est)),
        "duration_s": round(float(t_est[ie[-1]] - t_est[ie[0]]), 1),
        "gt_path_length_m": round(float(path_len), 2),
        "scale": round(float(scale), 4),
        "ate_rmse_m": round(float(np.sqrt((err**2).mean())), 4),
        "ate_mean_m": round(float(err.mean()), 4),
        "ate_median_m": round(float(np.median(err)), 4),
        "ate_max_m": round(float(err.max()), 4),
    }

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(p_gt[:, 0], p_gt[:, 1], "k-", lw=1.5, label="Ground truth")
    ax[0].plot(aligned[:, 0], aligned[:, 1], "r.-", ms=3, lw=1, label="ORB-SLAM3 (Sim3-aligned)")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]")
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].legend()
    ax[0].set_title("Top-down trajectory")
    ax[1].plot(t_est[ie] - t_est[ie[0]], err, "b-")
    ax[1].axhline(res["ate_rmse_m"], color="r", ls="--", label=f"RMSE {res['ate_rmse_m']:.3f} m")
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("position error [m]")
    ax[1].legend()
    ax[1].set_title("Absolute position error")
    fig.suptitle(f"{a.name}: ATE RMSE {res['ate_rmse_m']:.3f} m, {res['matched_poses']} poses, scale {res['scale']}")
    fig.tight_layout()
    fig.savefig(out / f"{a.name}.png", dpi=150)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
