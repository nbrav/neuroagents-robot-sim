"""Plots of across-seed means and sample SD for the measured delay conditions."""

import csv

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def plot(out):
    with (out / "summary.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    names = ["PD", "RNN-0", "RNN-60", "RNN-100", "RNN-Random", "RNN-Matched"]
    colors = ["#28394C", "#2471B5", "#CF591A", "#87459E", "#B12F62", "#008671"]
    markers = ["s", "o", "^", "D", "v", "o"]
    delays = np.array([int(r["delay_ms"]) for r in rows if r["controller"] == "PD"])
    x = np.arange(len(delays))

    def get(i, metric):
        data = [r for r in rows if r["controller"] == names[i]]
        assert all(int(r["n"]) == (1 if i == 0 else 5) for r in data)
        assert [int(r["delay_ms"]) for r in data] == list(delays)
        return [np.array([float(r[metric + "_" + k] or 0) for r in data]) for k in ["mean", "sd"]]

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.62,
            "axes.edgecolor": "#667687",
            "axes.labelcolor": "#233548",
            "xtick.color": "#35495D",
            "ytick.color": "#35495D",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "text.color": "#14283B",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=400)
        fig.savefig(out / f"{name}_preview.png", dpi=128)
        plt.close(fig)

    def frame(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.5, color="#D8E0E7")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 4, 5, 10]))
        ax.set_xticks(x, delays)
        ax.set_xlim(-0.47, len(x) - 0.53)

    def legend(idx):
        return [
            Line2D(
                [0],
                [0],
                lw=1.5,
                color=colors[i],
                marker=markers[i],
                ms=4.5,
                label=names[i],
                linestyle="--" if i == 0 else "-",
                mec="white",
                mew=0.4,
            )
            for i in idx
        ]

    def foot(fig, y):
        fig.text(
            0.05,
            y,
            "Points show means across five independent training seeds. Error bars show ±1 sample SD. PD is deterministic.",
            fontsize=8,
            color="#384F61",
        )
        fig.text(
            0.05,
            y - 0.023,
            "Test delays are evenly spaced on the page. Matched uses a separate network at each delay. All runs cover five clockwise cycles.",
            fontsize=8,
            color="#384F61",
        )

    def pdline(ax, metric):
        ax.plot(
            x,
            get(0, metric)[0],
            color=colors[0],
            lw=1.25,
            ls=(0, (4, 2)),
            marker="s",
            ms=3.5,
            mec="white",
            mew=0.35,
            zorder=2,
        )

    def overview(near):
        fig, axes = plt.subplots(3, 2, figsize=(10.9, 9.3))
        fig.subplots_adjust(
            left=0.087, right=0.981, bottom=0.132, top=0.829, hspace=0.51, wspace=0.246
        )
        fig.text(
            0.05,
            0.948,
            "Tracking a figure-eight with delayed joint feedback",
            weight="bold",
            size=16,
        )
        fig.text(
            0.05,
            0.91,
            "Position and velocity delayed together    /    5.4 s per cycle    /    20 epochs of truncated BPTT    /    Frozen policies",
            size=9.6,
            color="#455B70",
        )
        fig.legend(
            handles=legend(range(6)),
            loc="center left",
            bbox_to_anchor=(0.042, 0.873),
            ncol=6,
            frameon=False,
            fontsize=9.3,
            columnspacing=2,
        )
        panels = [
            ("Base joint", "Angular RMSE (°)", "base_rmse_deg"),
            ("Arm joint", "Angular RMSE (°)", "arm_rmse_deg"),
            ("Tool tip over the full path", "2D RMSE (mm)", "tip_yz_rmse_mm"),
            ("Tool tip at the final time point", "2D distance (mm)", "tip_yz_final_mm"),
            ("Peak speed across both joints", "Peak speed (°/s)", "peak_joint_deg_s"),
            ("Time near the torque limit", "Time ≥ 98% of limit (%)", "near_limit_pct")
            if near
            else ("Motor torque clipping", "Time clipped (%)", "saturated_pct"),
        ]
        for k, (ax, (title, unit, metric)) in enumerate(zip(axes.flat, panels)):
            frame(ax)
            ax.set_ylabel(unit)
            ax.text(
                -0.143,
                1.087,
                "abcdef"[k],
                fontsize=12,
                weight="bold",
                transform=ax.transAxes,
                va="center",
            )
            ax.text(
                0, 1.087, title, fontsize=10.6, weight="bold", transform=ax.transAxes, va="center"
            )
            pdline(ax, metric)
            top = max(get(0, metric)[0])
            for i in range(1, 6):
                y, sd = get(i, metric)
                top = max(top, np.max(y + sd))
                ax.errorbar(
                    x + (i - 3) * 0.102,
                    y,
                    yerr=sd,
                    fmt=markers[i],
                    ls="-",
                    ms=3.65 if i < 5 else 4.6,
                    lw=0.8 if i < 5 else 1.1,
                    color=colors[i],
                    elinewidth=0.85,
                    capsize=1.5,
                    capthick=0.8,
                    mec="white",
                    mew=0.45,
                    zorder=i + 2,
                )
            ax.set_ylim(-0.027 * top, top * 1.08)
            if k >= 4:
                ax.set_xlabel("Feedback delay (ms)", labelpad=5)
        foot(fig, 0.061)
        fig.text(
            0.05,
            0.015,
            "Tool errors use the Y–Z plane. Markers are offset horizontally within each condition for visibility. "
            + (
                "Either motor can reach the threshold."
                if near
                else "RNN torque is bounded by tanh."
            ),
            fontsize=8,
            color="#384F61",
        )
        save(fig, "six_metrics" if near else "six_metrics_clipping")

    def tracking():
        fig, axes = plt.subplots(5, 1, figsize=(8.7, 8.9), sharex=True)
        fig.subplots_adjust(left=0.186, right=0.971, bottom=0.138, top=0.853, hspace=0.22)
        fig.text(
            0.047, 0.948, "How well does each RNN track the tool path?", weight="bold", fontsize=15
        )
        fig.text(
            0.047,
            0.908,
            "2D tool-tip RMSE in millimetres across five cycles. Lower is better.",
            fontsize=10,
            color="#384F61",
        )
        fig.text(
            0.047,
            0.874,
            "The dashed line shows PD. Each coloured series shows one training condition.",
            fontsize=9,
            color="#384F61",
        )
        metric = "tip_yz_rmse_mm"
        top = max(max(sum(get(i, metric))) for i in range(6))
        for i, ax in enumerate(axes, 1):
            frame(ax)
            ax.set_ylim(0, max(260, top * 1.06))
            ax.set_yticks([0, 100, 200])
            ax.text(
                -0.197,
                0.59,
                names[i],
                color=colors[i],
                weight="bold",
                fontsize=10.0,
                transform=ax.transAxes,
                va="center",
            )
            subtitle = ["0 ms", "60 ms", "100 ms", "0–150 ms", "Test delay"][i - 1]
            ax.text(
                -0.197,
                0.37,
                subtitle,
                color="#465B6A",
                fontsize=8.4,
                transform=ax.transAxes,
                va="center",
            )
            pdline(ax, metric)
            y, sd = get(i, metric)
            ax.errorbar(
                x,
                y,
                yerr=sd,
                fmt=markers[i] + "-",
                color=colors[i],
                ms=4.8,
                lw=1.55,
                elinewidth=1.12,
                capsize=3.2,
                capthick=1.1,
                mew=0.8,
                zorder=3,
            )
            if i == 5:
                ax.set_xlabel("Feedback delay (ms)", labelpad=6)
        foot(fig, 0.055)
        save(fig, "tool_tracking")

    overview(True)
    overview(False)
    tracking()
