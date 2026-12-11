#!/usr/bin/env python3
"""Figures and table values shown on the presentation slides.

Reads repeated runs from results/runs/ (see run_benchmarks.sh) and writes to results/presentation/:
  e2_euroc_paths_vs_groundtruth.png  EuRoC MH01-05 estimated vs ground-truth paths
  tables/euroc_ate_vs_paper.csv      EuRoC ATE table (ours vs ORB-SLAM3 paper)
  d4_neu_cam0_vs_lidar.png           NEU cam0 path coloured by error vs lidar odometry, error over time
Also prints the mean EuRoC tracking time per frame.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_ate as ev  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/runs"
OUT = ROOT / "results/presentation"
GT_EUROC = ROOT / "FinalEECE5554/ORB_SLAM3/evaluation/Ground_truth/EuRoC_left_cam"
LIDAR_TRAJ = ROOT / "results/lidar_isec/lidar_odometry_tum.txt"
SEQS = ["MH01", "MH02", "MH03", "MH04", "MH05"]
# ORB-SLAM3 paper (TRO 2021), Table II, monocular, median of 10 runs, Sim(3)-aligned RMS ATE [m].
PAPER_ATE = {"MH01": 0.016, "MH02": 0.027, "MH03": 0.028, "MH04": 0.138, "MH05": 0.072}

plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "legend.fontsize": 11,
                     "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})


def cpu_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "this machine"


def collect(run_dir, gt, max_diff):
    # TrackingTimes.txt is the last file written; ORB-SLAM3 occasionally segfaults on exit after that.
    if not (run_dir / "TrackingTimes.txt").exists():
        return None
    est = ev.load(run_dir / "CameraTrajectory.txt")
    if len(est) < 3:
        return None
    est = est[np.argsort(est[:, 0])]
    t_est, t_gt = ev.to_seconds(est[:, 0]), ev.to_seconds(gt[:, 0])
    ie, ig = ev.associate(t_est, t_gt, max_diff)
    if len(ie) < 10:
        return None
    p_est, p_gt = est[ie, 1:4], gt[ig, 1:4]
    s, r, t = ev.umeyama(p_est, p_gt)
    aligned = s * p_est @ r.T + t
    err = np.linalg.norm(aligned - p_gt, axis=1)
    return {"rmse": float(np.sqrt((err**2).mean())), "scale": float(s), "err": err, "t": t_est[ie] - t_est[ie[0]],
            "gt": p_gt, "est": aligned, "track_ms": np.loadtxt(run_dir / "TrackingTimes.txt") * 1e3}


def median_run(runs):
    return sorted(runs, key=lambda r: r["rmse"])[len(runs) // 2]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print("wrote", name)


def euroc_section():
    res = {}
    for s in SEQS:
        gt = ev.load(GT_EUROC / f"{s}_GT.txt", ",")
        runs = [r for d in sorted(RUNS.glob(f"euroc_{s}_run*")) if (r := collect(d, gt, 0.02))]
        if runs:
            res[s] = runs
    if not res:
        return
    seqs = list(res)
    n_runs = max(len(v) for v in res.values())

    rows = []
    for s in seqs:
        ys = np.array([r["rmse"] for r in res[s]])
        rows.append([s, PAPER_ATE[s], round(float(np.median(ys)), 4), round(float(ys.mean()), 4), round(float(ys.min()), 4),
                     round(float(ys.max()), 4), len(ys), round(float(np.median(ys)) / PAPER_ATE[s], 2),
                     round(float(np.median([r["scale"] for r in res[s]])), 3)])
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    with open(OUT / "tables/euroc_ate_vs_paper.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "paper_median_m", "ours_median_m", "ours_mean_m", "ours_min_m", "ours_max_m", "n_runs", "ours/paper",
                    "median_sim3_scale"])
        w.writerows(rows)
    print("wrote tables/euroc_ate_vs_paper.csv")

    pooled = np.concatenate([r["track_ms"] for s in seqs for r in res[s]])
    print(f"EuRoC mean tracking time: {pooled[pooled > 0].mean():.1f} ms per frame")

    # Observed vs ground-truth paths (median run per sequence).
    fig, axs = plt.subplots(2, 3, figsize=(17, 10))
    axs = axs.ravel()
    for ax, s in zip(axs, seqs):
        r = median_run(res[s])
        ax.plot(r["gt"][:, 0], r["gt"][:, 1], "k-", lw=2, label="Ground truth")
        ax.plot(r["est"][:, 0], r["est"][:, 1], "r-", lw=1, label="ORB-SLAM3 (Sim3-aligned)")
        ax.plot(*r["gt"][0, :2], "go", ms=9, label="Start")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{s}: ATE {r['rmse']*100:.1f} cm (ORB-SLAM3 paper {PAPER_ATE[s]*100:.1f} cm)")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    axs[0].legend(loc="best")
    ax = axs[5]
    ax.axis("off")
    ax.text(0, 0.95, "Setup", fontsize=15, weight="bold", va="top")
    ax.text(0, 0.85, f"- monocular, no IMU, 752x480 @ 20 Hz\n- full trajectory, Sim(3) alignment\n- {n_runs} run(s) per sequence, median shown\n"
                     f"- CPU: {cpu_name()}\n- ORB-SLAM3 paper: Core i7-7700, 10 runs", va="top", fontsize=12)
    save(fig, "e2_euroc_paths_vs_groundtruth.png")


def neu_cam0_section():
    lidar = ev.load(LIDAR_TRAJ)
    runs = [r for d in sorted(RUNS.glob("neu_cam0_run*")) if (r := collect(d, lidar, 0.03))]
    if not runs:
        return
    r = median_run(runs)
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.5), gridspec_kw={"width_ratios": [1.3, 1, 0.8]})
    ax = axs[0]
    ax.plot(r["gt"][:, 0], r["gt"][:, 1], "k-", lw=3, label="Lidar reference")
    sc = ax.scatter(r["est"][:, 0], r["est"][:, 1], c=r["err"] * 100, s=7, cmap="magma_r", zorder=3)
    ax.plot(*r["gt"][0, :2], "go", ms=11, zorder=5, label="Start")
    ax.plot(*r["gt"][-1, :2], "rs", ms=10, zorder=5, label="End")
    fig.colorbar(sc, ax=ax, label="position error [cm]", shrink=0.8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("cam0: ORB-SLAM3 path coloured by error")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend()
    ax = axs[1]
    ax.plot(r["t"], r["err"] * 100, "b-")
    ax.axhline(r["rmse"] * 100, color="r", ls="--", label=f"RMSE {r['rmse']*100:.1f} cm")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [cm]")
    ax.set_title("Error over time")
    ax.legend()
    ax = axs[2]
    ax.hist(r["err"] * 100, bins=40, color="tab:blue")
    ax.set_xlabel("position error [cm]")
    ax.set_ylabel("poses")
    ax.set_title("Error distribution")
    save(fig, "d4_neu_cam0_vs_lidar.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    euroc_section()
    neu_cam0_section()


if __name__ == "__main__":
    main()
