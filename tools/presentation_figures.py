#!/usr/bin/env python3
"""Figures and table values shown on the presentation slides.

Reads repeated runs from results/runs/ (see run_benchmarks.sh) and writes to results/presentation/:
  e2_euroc_paths_vs_groundtruth.png  EuRoC MH01-05 estimated vs ground-truth paths
  tables/euroc_ate_vs_paper.csv      EuRoC ATE table (ours vs ORB-SLAM3 paper)
  d4_neu_cam0_vs_lidar.png           NEU cam0 path coloured by error vs lidar odometry, error over time
  d5_neu_stereo_vs_mono_paths.png    NEU mono cam0 vs stereo 1+3 and 0+4 paths vs lidar
  d6_neu_stereo_vs_mono_accuracy.png ATE, error over time and end-of-trajectory drift for the three setups
  tables/neu_stereo_vs_mono.csv      numbers behind d5/d6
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
GT_EUROC = ROOT / "ORB_SLAM3/evaluation/Ground_truth/EuRoC_left_cam"
LIDAR_TRAJ = ROOT / "results/lidar_isec/lidar_odometry_tum.txt"
SEQS = ["MH01", "MH02", "MH03", "MH04", "MH05"]
# ORB-SLAM3 paper (TRO 2021), Table II, monocular, median of 10 runs, Sim(3)-aligned RMS ATE [m].
PAPER_ATE = {"MH01": 0.016, "MH02": 0.027, "MH03": 0.028, "MH04": 0.138, "MH05": 0.072}
NEU_FRAMES = 2551
START_WINDOW = 10.0  # seconds used to align for end-of-trajectory drift, as in the NUFR-M3F paper
# NEU setups: key, label, run-folder glob, stereo (rigid SE(3) fit, metric scale) or mono (Sim(3) fit), colour
NEU_SETUPS = [
    ("mono_cam0", "Mono cam0", "neu_cam0_run*", False, "tab:blue"),
    ("stereo_cam1_cam3", "Stereo cams 1+3 (0.33 m)", "stereo_cam1_cam3_run*", True, "tab:orange"),
    ("stereo_cam0_cam4", "Stereo cams 0+4 (0.66 m)", "stereo_cam0_cam4_run*", True, "tab:green"),
]

plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "legend.fontsize": 11,
                     "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})


def cpu_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "this machine"


def collect(run_dir, gt, max_diff, rigid=False):
    """Score one run. rigid=True fits SE(3) (stereo, metric scale); otherwise Sim(3) (monocular)."""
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
    p_est, p_gt, t = est[ie, 1:4], gt[ig, 1:4], t_est[ie]

    def apply(fit, p):
        s, r, tr = fit
        return s * p @ r.T + tr

    fit_sim, fit_se = ev.umeyama(p_est, p_gt), ev.umeyama(p_est, p_gt, with_scale=False)
    err_sim = np.linalg.norm(apply(fit_sim, p_est) - p_gt, axis=1)
    err_se = np.linalg.norm(apply(fit_se, p_est) - p_gt, axis=1)
    fit, err = (fit_se, err_se) if rigid else (fit_sim, err_sim)
    end_err = np.nan
    start = (t - t[0]) <= START_WINDOW
    if t_gt[-1] - t[-1] < 3.0 and start.sum() >= 20:
        end_fit = ev.umeyama(p_est[start], p_gt[start], with_scale=not rigid)
        end_err = float(np.linalg.norm(apply(end_fit, p_est[-1:])[0] - p_gt[-1]))
    log = (run_dir / "run.log").read_text(errors="ignore") if (run_dir / "run.log").exists() else ""
    return {"rmse": float(np.sqrt((err**2).mean())), "rmse_sim3": float(np.sqrt((err_sim**2).mean())), "scale": float(fit_sim[0]),
            "err": err, "t": t - t[0], "gt": p_gt, "est": apply(fit, p_est), "track_ms": np.loadtxt(run_dir / "TrackingTimes.txt") * 1e3,
            "tracked": 100 * len(est) / NEU_FRAMES, "end_err": end_err, "loops": log.count("*Loop detected"),
            "maps": log.count("Creation of new map with id")}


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


def neu_stereo_section():
    """Mono cam0 vs stereo 1+3 and 0+4 against the lidar pseudo ground truth."""
    lidar = ev.load(LIDAR_TRAJ)
    path_len = float(np.linalg.norm(np.diff(lidar[:, 1:4], axis=0), axis=1).sum())
    res = {}
    for key, label, pattern, rigid, color in NEU_SETUPS:
        runs = [r for d in sorted(RUNS.glob(pattern)) if (r := collect(d, lidar, 0.03, rigid))]
        if runs:
            res[key] = (label, color, runs)
    if len(res) < 2:
        return

    header = ["setup", "n_runs", "ate_median_m", "ate_min_m", "ate_max_m", "ate_sim3_median_m", "sim3_scale_median", "tracked_%_median",
              "end_err_median_m", "end_%_of_path", "runs_reaching_end", "loops_mean", "maps_mean", "track_ms_mean"]
    rows = []
    for label, _, runs in res.values():
        ate = [r["rmse"] for r in runs]
        ends = [r["end_err"] for r in runs if not np.isnan(r["end_err"])]
        tm = np.concatenate([r["track_ms"] for r in runs])
        rows.append([label, len(runs), round(float(np.median(ate)), 3), round(min(ate), 3), round(max(ate), 3),
                     round(float(np.median([r["rmse_sim3"] for r in runs])), 3), round(float(np.median([r["scale"] for r in runs])), 3),
                     round(float(np.median([r["tracked"] for r in runs])), 1),
                     round(float(np.median(ends)), 2) if ends else "", round(100 * float(np.median(ends)) / path_len, 2) if ends else "",
                     len(ends), round(float(np.mean([r["loops"] for r in runs])), 1), round(float(np.mean([r["maps"] for r in runs])), 1),
                     round(float(tm[tm > 0].mean()), 1)])
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    with open(OUT / "tables/neu_stereo_vs_mono.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote tables/neu_stereo_vs_mono.csv (lidar path {path_len:.1f} m; ATE Sim(3) for mono, SE(3) for stereo)")

    fig, ax = plt.subplots(figsize=(10, 8))
    ref = next(iter(res.values()))[2][0]["gt"]
    ax.plot(ref[:, 0], ref[:, 1], "k-", lw=4, label="Lidar odometry (pseudo ground truth)")
    for label, color, runs in res.values():
        r = median_run(runs)
        ax.plot(r["est"][:, 0], r["est"][:, 1], color=color, lw=1.4, label=f"{label}: ATE {r['rmse']*100:.0f} cm")
    ax.plot(*ref[0, :2], "go", ms=11, zorder=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("NEU isec: median run of each setup vs lidar")
    ax.legend(loc="best")
    save(fig, "d5_neu_stereo_vs_mono_paths.png")

    fig, axs = plt.subplots(1, 3, figsize=(20, 6))

    def bars(ax, per_setup, label_fmt):
        # Axis capped at 2.2x the largest median; runs above it are drawn as triangles on the edge with their value.
        top = 2.2 * max(float(np.median(v)) for v in per_setup if v)
        for i, ((_, color, _), ys) in enumerate(zip(res.values(), per_setup)):
            if not ys:
                continue
            med = float(np.median(ys))
            ax.bar(i, med, color=color, alpha=0.85)
            for y in ys:
                ax.scatter(i, min(y, top), s=26, c="k", marker="^" if y > top else "o", zorder=3)
                if y > top:
                    ax.annotate(f"{y:.3g}", (i, top), xytext=(7, -5), textcoords="offset points", fontsize=10)
            ax.text(i, med + 0.02 * top, label_fmt(med), ha="center", va="bottom", fontsize=11, weight="bold")
        ax.set_ylim(0, top * 1.05)
        ax.set_xticks(range(len(res)))

    wrap = lambda s: s.replace(" (", "\n(")
    ax = axs[0]
    bars(ax, [[r["rmse"] * 100 for r in runs] for _, _, runs in res.values()], lambda m: f"{m:.0f}")
    ax.set_xticklabels([f"{wrap(label)}\n{np.median([r['tracked'] for r in runs]):.0f}% in map" for label, _, runs in res.values()], fontsize=10)
    ax.set_ylabel("RMS ATE vs lidar [cm] (median, dots = runs)")
    ax.set_title("Accuracy (mono Sim(3), stereo SE(3))")
    ax = axs[1]
    for label, color, runs in res.values():
        r = median_run(runs)
        ax.plot(r["t"], r["err"] * 100, color=color, label=label)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [cm]")
    ax.set_title("Error over time (median runs)")
    ax.legend()
    ax = axs[2]
    ends = [[r["end_err"] for r in runs if not np.isnan(r["end_err"])] for _, _, runs in res.values()]
    bars(ax, ends, lambda m: f"{m:.1f} m ({100 * m / path_len:.1f}%)")
    ax.set_xticklabels([wrap(label) for label, _, _ in res.values()], fontsize=10)
    ax.set_ylabel("final-pose error [m]")
    ax.set_title(f"End-of-trajectory drift (aligned on first {START_WINDOW:.0f} s)")
    save(fig, "d6_neu_stereo_vs_mono_accuracy.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    euroc_section()
    neu_cam0_section()
    neu_stereo_section()


if __name__ == "__main__":
    main()
