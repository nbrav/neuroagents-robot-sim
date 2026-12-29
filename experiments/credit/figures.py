"""Paper figures from the paired delay experiment. No simulator needed."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .study import DELAYS, LABELS, METHODS, REGIMES, SEEDS, table

COL = {"pd": "#46515e", "bptt": "#006BB1", "eprop": "#C54919"}
NAME = {"pd": "PD", "bptt": "BPTT", "eprop": "E-prop"}
MARK = {"pd": "s", "bptt": "o", "eprop": "^"}
mpl.rcParams.update(
    {
        "font.size": 8.6,
        "font.family": "DejaVu Sans",
        "text.color": "#122A40",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#617688",
        "axes.labelcolor": "#284256",
        "xtick.color": "#455B6B",
        "ytick.color": "#455B6B",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def legend(fig, methods, y=0.87):
    handles = [
        Line2D(
            [0],
            [0],
            color=COL[m],
            marker=MARK[m],
            ls="--" if m == "pd" else "-",
            lw=1.5,
            ms=4.3,
            label=NAME[m],
        )
        for m in methods
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.038, y),
        ncol=len(methods),
        fontsize=9,
    )


def title(fig, name, sub):
    fig.text(0.046, 0.945, name, size=15, weight="bold")
    fig.text(0.047, 0.905, sub, size=9, color="#425D73")


def frame(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.5, color="#D7E1E7")
    ax.yaxis.set_major_locator(MaxNLocator(4))


def note(fig, s, y=0.036):
    fig.text(0.046, y, s, color="#40576A", fontsize=8)


def save(fig, root, name, pdf):
    fig.savefig(root / (name + ".png"), dpi=320)
    fig.savefig(root / (name + "_preview.png"), dpi=124)
    fig.savefig(root / (name + ".pdf"))
    pdf.savefig(fig)
    plt.close(fig)


def learning(figdata):
    data = table(figdata / "learning.csv")
    fig, axs = plt.subplots(3, 2, figsize=(9.1, 8.15))
    fig.subplots_adjust(top=0.793, bottom=0.13, left=0.103, right=0.971, hspace=0.54, wspace=0.29)
    title(
        fig,
        "Learning across 20 epochs",
        "Thin lines show individual seeds. Thick lines show the median. Each panel uses a logarithmic vertical axis.",
    )
    legend(fig, METHODS, 0.865)
    for i, ax in enumerate(axs.flat):
        validate = i == 5
        reg = "100" if validate else REGIMES[i]
        name = "Validation error  /  100 ms" if validate else "Training loss  /  " + LABELS[i]
        ax.set_title("abcdef"[i] + "    " + name, loc="left")
        for m in METHODS:
            curves = []
            for seed in SEEDS:
                vals = np.array(
                    [
                        [
                            float(r["validation_nrmse" if validate else "train_loss"])
                            for r in data
                            if r["method"] == m
                            and int(r["seed"]) == seed
                            and int(r["epoch"]) == ep
                            and (
                                (reg == "matched" and r["train_ms"] != "random")
                                or r["train_ms"] == reg
                            )
                        ]
                        for ep in range(1, 21)
                    ]
                )
                curves.append(vals.mean(axis=1))
            x = np.arange(1, 21)
            ax.semilogy(x, np.array(curves).T, color=COL[m], lw=0.64, alpha=0.29)
            ax.semilogy(x, np.median(curves, axis=0), color=COL[m], lw=1.8)
        ax.grid(axis="y", lw=0.5, color="#D7E1E7")
        ax.set_ylabel("Normalized RMSE" if validate else "Mean loss")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.8, 20.2)
        if i >= 4:
            ax.set_xlabel("Epoch")
    note(
        fig,
        "Training loss combines normalized joint error and torque penalties. Matched averages 12 specialists per seed.",
        0.056,
    )
    note(
        fig,
        "Validation uses a perturbed start. The plotted RMSE excludes the contact penalty used for checkpoint selection.",
        0.032,
    )
    return fig


def values(rows, m, reg, k):
    r = [a for a in rows if a["regime"] == ("pd" if m == "pd" else reg) and a["method"] == m]
    assert [int(a["delay_ms"]) for a in r] == DELAYS
    return np.array([[float(a[k + suffix] or 0) for a in r] for suffix in ("_mean", "_sd")])


def tracking(rows):
    fig, axes = plt.subplots(5, 1, figsize=(9.15, 9), sharex=True)
    title(
        fig,
        "Tool-path error under delayed feedback",
        "Five clockwise cycles per run   /   Y–Z trajectory RMSE in millimetres   /   Lower is better",
    )
    legend(fig, ["pd", *METHODS], 0.866)
    fig.subplots_adjust(top=0.824, bottom=0.134, left=0.177, right=0.972, hspace=0.20)
    lim = max(
        np.max(values(rows, m, reg, "tip_yz_rmse_mm").sum(axis=0))
        for reg in REGIMES
        for m in ["pd", *METHODS]
    )
    for reg, label, ax in zip(REGIMES, LABELS, axes):
        frame(ax)
        ax.set_ylim(0, lim * 1.06)
        ax.set_yticks(np.arange(0, lim + 5, 100))
        ax.text(
            -0.194,
            0.55,
            label.split(" ")[0] if reg == "random" else label,
            transform=ax.transAxes,
            weight="bold",
            size=10,
        )
        ax.text(
            -0.194,
            0.33,
            "0–150 ms"
            if reg == "random"
            else ("Test delay" if reg == "matched" else "Training delay"),
            transform=ax.transAxes,
            size=8,
            color="#445B6B",
        )
        x = np.arange(12)
        for m, offset in zip(["pd", *METHODS], [0, -0.066, 0.066]):
            avg, sd = values(rows, m, reg, "tip_yz_rmse_mm")
            ax.errorbar(
                x + offset,
                avg,
                yerr=None if m == "pd" else sd,
                marker=MARK[m],
                color=COL[m],
                ms=3.9,
                ls="--" if m == "pd" else "-",
                lw=1.35,
                elinewidth=0.94,
                capsize=2.6,
                capthick=0.95,
            )
        ax.set_xticks(x, DELAYS)
        ax.set_xlim(-0.35, 11.35)
    ax.set_xlabel("Feedback delay (ms)", labelpad=6)
    note(
        fig,
        "Neural curves show the mean ± 1 sample SD over five paired seeds. PD is deterministic. Test delays are shown as categories.",
        0.054,
    )
    note(
        fig,
        "Matched uses one model per test delay. Random uses one model per seed across all test delays. Points are offset for visibility.",
        0.031,
    )
    return fig


def dynamics(rows, root):
    fig, axes = plt.subplots(2, 2, figsize=(9.65, 7.7))
    fig.subplots_adjust(top=0.80, bottom=0.148, left=0.095, right=0.97, hspace=0.41, wspace=0.28)
    title(
        fig,
        "Oscillation, smoothness and control effort",
        "At 100 ms feedback delay   /   Same plant, initial pose, 5.4 s command period and torque limits",
    )
    legend(fig, ["pd", *METHODS], 0.86)
    spectra = np.load(root / "spectra.npz")
    ax = axes[0, 0]
    for m in ["pd", *METHODS]:
        key = m + ("_pd" if m == "pd" else "_100")
        power = spectra[key][:, :, 1].mean(axis=0)
        ax.semilogy(spectra["freq"], power, lw=1.12, color=COL[m], ls="--" if m == "pd" else "-")
    ax.set_xlim(0, 20)
    ax.set_ylim(bottom=1e-10)
    ax.axvline(5, ls=":", lw=0.9, color="#435764")
    ax.set_title("a    Arm velocity spectrum · matched", loc="left")
    ax.set_ylabel("Power density ((rad/s)²/Hz)")
    ax.set_xlabel("Frequency (Hz)")
    labels = ["0", "60", "100", "Random"]
    for i, metric, ttl, unit in [
        (1, "arm_oscillation_rms_deg", "b    Fast arm motion above 5 Hz", "RMS amplitude (°)"),
        (2, "arm_jerk_rms_rad_s3", "c    Arm jerk", "RMS jerk (rad/s³)"),
    ]:
        ax = axes.flat[i]
        ax.set_yscale("log")
        ax.axhline(values(rows, "pd", "pd", metric)[0, 7], color=COL["pd"], ls="--", lw=1.3)
        individual = table(root / "unique_trials.csv")
        for j, m in enumerate(METHODS):
            for k, reg in enumerate(REGIMES[:4]):
                yy = [
                    float(r[metric])
                    for r in individual
                    if r["method"] == m and r["train_ms"] == reg and int(r["delay_ms"]) == 100
                ]
                xpos = k + (j - 0.5) * 0.29
                ax.scatter(
                    xpos + np.linspace(-0.05, 0.05, 5),
                    yy,
                    c=COL[m],
                    s=15,
                    alpha=0.62,
                    marker=MARK[m],
                )
                ax.plot([xpos - 0.105, xpos + 0.105], [np.median(yy)] * 2, c=COL[m], lw=2)
        ax.grid(axis="y", lw=0.5, color="#D7E1E7")
        ax.set_xticks(range(4), labels)
        ax.set_xlabel("Training delay (ms)")
        ax.set_ylabel(unit)
        ax.set_title(ttl, loc="left")
        ax.set_xlim(-0.45, 3.45)
    ax = axes[1, 1]
    frame(ax)
    ax.set_xscale("log")
    for m in ["pd", *METHODS]:
        for reg in ["pd"] if m == "pd" else REGIMES[:4]:
            x, sx = values(rows, m, reg, "integral_torque_sq")[:, 7]
            y, sy = values(rows, m, reg, "tip_yz_rmse_mm")[:, 7]
            ax.errorbar(
                x, y, xerr=sx, yerr=sy, fmt=MARK[m], color=COL[m], ms=5, elinewidth=1, capsize=2
            )
    ax.set_xlabel("Integrated squared motor torque (N² m² s)")
    ax.set_ylabel("Tool RMSE (mm)")
    ax.set_title("d    Effort versus error", loc="left")
    note(
        fig,
        "Panel a averages five spectra per method. Panels b–c show individual runs and medians on logarithmic axes.",
        0.064,
    )
    note(
        fig,
        "Panel d shows mean ± SD per training condition. The 100 ms specialist is the matched network here.",
        0.038,
    )
    return fig


def timeplots(rows):
    fig, axes = plt.subplots(2, 2, figsize=(9.55, 7.6))
    title(
        fig,
        "Timing of the joint response",
        "Four complete cycles after startup   /   Positive values indicate that motion follows the command",
    )
    legend(fig, ["pd", *METHODS], 0.86)
    fig.subplots_adjust(top=0.795, bottom=0.154, left=0.093, right=0.97, hspace=0.42, wspace=0.27)
    for i, ax in enumerate(axes.flat):
        frame(ax)
        key = "base" if i % 2 == 0 else "arm"
        metric = key + ("_lag_ms" if i < 2 else "_phase_deg")
        unit = "Lag (ms)" if i < 2 else "Phase lag (°)"
        ax.set_title(
            "abcd"[i]
            + "    "
            + key.capitalize()
            + " joint  /  "
            + ("cross-correlation" if i < 2 else "fundamental phase"),
            loc="left",
        )
        for m, off in zip(["pd", *METHODS], [0, -0.08, 0.08]):
            y, sd = values(rows, m, "matched", metric)
            ax.errorbar(
                np.arange(12) + off,
                y,
                yerr=sd if m != "pd" else None,
                marker=MARK[m],
                ms=3.7,
                color=COL[m],
                ls="--" if m == "pd" else "-",
                lw=1.25,
                elinewidth=0.84,
                capsize=2,
            )
        ax.set_xticks(np.arange(12), DELAYS, fontsize=7.2)
        ax.set_xlim(-0.45, 11.45)
        ax.set_ylabel(unit)
        if i > 1:
            ax.set_xlabel("Feedback delay (ms)")
    note(
        fig,
        "Matched training at each delay. Mean ± SD across five seeds. Phase uses circular means and wrapped residuals.",
        0.073,
    )
    note(
        fig,
        "Cross-correlation searches ±¼ of a cycle per joint. Timing can be misleading for low-amplitude or distorted motion.",
        0.048,
    )
    note(
        fig,
        "The command frequencies are 0.185 Hz for the base and 0.370 Hz for the arm. Test delays are categorical.",
        0.023,
    )
    return fig


def cost(root):
    profiles = table(root / "profile.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.6))
    title(
        fig,
        "Cost of training at 100 ms feedback delay",
        "Paired runs from the same five warm starts   /   20 epochs   /   One CPU thread per training process",
    )
    fig.subplots_adjust(top=0.812, bottom=0.164, left=0.111, right=0.97, hspace=0.48, wspace=0.33)
    for i, (ax, (key, name, unit)) in enumerate(
        zip(
            axes.flat,
            [
                ("training_cpu_s", "CPU time for updates", "Seconds"),
                ("wall_s", "Elapsed time with validation", "Seconds"),
                ("peak_rss_mib", "Peak process memory", "MiB"),
                ("workspace_bytes", "Learning-rule workspace", "KiB"),
            ],
        )
    ):
        frame(ax)
        ax.set_title("abcd"[i] + "    " + name, loc="left")
        v = np.array(
            [
                [
                    float(
                        next(
                            p[key] for p in profiles if p["method"] == m and int(p["seed"]) == seed
                        )
                    )
                    for seed in SEEDS
                ]
                for m in METHODS
            ]
        )
        if i == 3:
            v /= 1024
        ax.plot([0, 1], v, lw=0.8, color="#B7C5CC", zorder=1)
        for j, m in enumerate(METHODS):
            ax.scatter([j] * 5, v[j], marker=MARK[m], color=COL[m], s=19, zorder=2)
            ax.errorbar(
                j + 0.13,
                v[j].mean(),
                yerr=v[j].std(ddof=1),
                color=COL[m],
                marker="_",
                ms=10,
                elinewidth=1.15,
                capsize=3.7,
            )
            ax.text(
                j,
                v[j].max() + 0.08 * v.max(),
                f"{v[j].mean():.1f}",
                ha="center",
                weight="bold",
                color=COL[m],
            )
        ax.set_xticks([0, 1], ["BPTT", "E-prop"])
        ax.set_xlim(-0.34, 1.38)
        ax.set_ylim(0, 1.25 * v.max())
        ax.set_ylabel(unit)
    note(
        fig,
        "Lines pair the same seed. Labels show means. Whiskers show ±1 SD. Wall time varies with concurrent CPU load.",
        0.083,
    )
    note(
        fig,
        "Peak resident memory includes the runtime, simulator and state log. Workspace counts only the native learning buffers",
        0.055,
    )
    note(
        fig,
        "for a 500-step update. Both methods share state storage. Initialization by PD imitation and C compilation are excluded from timing.",
        0.029,
    )
    return fig


def overview(rows):
    fig, axes = plt.subplots(3, 2, figsize=(10.3, 9.05))
    title(
        fig,
        "Joint accuracy and stability at matched delays",
        "One specialist network per feedback delay   /   Five paired seeds per method   /   Five cycles per run",
    )
    fig.subplots_adjust(top=0.809, left=0.09, right=0.97, bottom=0.126, hspace=0.53, wspace=0.25)
    legend(fig, ["pd", *METHODS], 0.864)
    panels = [
        ("Base tracking", "base_rmse_deg", "RMSE (°)"),
        ("Arm tracking", "arm_rmse_deg", "RMSE (°)"),
        ("Largest tool error", "max_tip_mm", "Y–Z distance (mm)"),
        ("End of trajectory", "tip_yz_final_mm", "Y–Z distance (mm)"),
        ("Peak joint speed", "peak_joint_deg_s", "Speed (°/s)"),
        ("Steps with contact", "contact_pct", "Contact time (%)"),
    ]
    for i, (ax, (label, key, unit)) in enumerate(zip(axes.flat, panels)):
        frame(ax)
        ax.set_title("abcdef"[i] + "    " + label, loc="left")
        ax.set_ylabel(unit)
        for m, offset in zip(["pd", *METHODS], [0, -0.076, 0.076]):
            y, sd = values(rows, m, "matched", key)
            ax.errorbar(
                np.arange(12) + offset,
                y,
                yerr=sd if m != "pd" else None,
                marker=MARK[m],
                color=COL[m],
                ms=3.7,
                ls="--" if m == "pd" else "-",
                lw=1.3,
                elinewidth=0.9,
                capsize=2,
            )
        ax.set_xticks(np.arange(12), DELAYS, fontsize=7.8)
        ax.set_xlim(-0.4, 11.4)
        ax.axhline(0, color="#AAC0CF", lw=0.55)
        if i >= 4:
            ax.set_xlabel("Feedback delay (ms)")
    note(
        fig,
        "Markers show means. Whiskers show ±1 sample SD across seeds. Each delay is one category. PD is deterministic.",
        0.05,
    )
    note(
        fig,
        "Maximum and final distances use the Y–Z projection. Contact time counts steps with any simulated contact.",
        0.027,
    )
    return fig


def make(root):
    rows = table(root / "summary.csv")
    with PdfPages(root / "comparison.pdf") as pdf:
        for name, fig in [
            ("01_learning", learning(root)),
            ("02_tracking", tracking(rows)),
            ("03_motion", dynamics(rows, root)),
            ("04_timing", timeplots(rows)),
            ("05_cost", cost(root)),
            ("06_joints", overview(rows)),
        ]:
            save(fig, root, name, pdf)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    make(p.parse_args().root)
