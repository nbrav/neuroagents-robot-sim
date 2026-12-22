"""Render the full sweep and the close-up from pd_sweep.csv."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from . import PD_DELAYS


def plot_pd(out):
    s = np.genfromtxt(out / "pd_sweep.csv", names=True, delimiter=",")
    x = s["delay_ms"]
    assert list(x) == PD_DELAYS and np.all(np.diff(x) > 0) and np.all(s["steps"] == 27060)
    assert np.all(np.isfinite(s.view(float)))
    sat = x[s["saturated_pct"] > 0].min()
    contact = x[s["contact_steps"] > 0].min()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.62,
            "axes.edgecolor": "#455665",
            "axes.labelcolor": "#24313c",
            "xtick.color": "#343e48",
            "ytick.color": "#343e48",
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "text.color": "#172633",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    blue, orange, green, purple, gray = "#006AAB", "#BB4A0A", "#007F68", "#7352A1", "#445563"

    def frame(ax, i, title, ylabel, zoom=False):
        ax.text(
            -0.19,
            1.105,
            "abcdef"[i],
            transform=ax.transAxes,
            weight="bold",
            fontsize=10.5,
            va="center",
        )
        ax.text(0, 1.105, title, transform=ax.transAxes, weight="bold", fontsize=8.85, va="center")
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.45, color="#DCE3E8")
        ax.set_ylabel(ylabel)
        if zoom:
            ax.axvspan(sat, contact, color="#F7E9CF", alpha=0.8, zorder=-2, lw=0)
            ax.set_xticks(np.arange(70, 81, 2))
            ax.set_xlim(69.75, 80.25)
        else:
            ax.axvline(contact, color="#7E8A95", lw=0.86, ls=(0, (3, 2)), zorder=0)
            ax.set_xticks(range(0, upper + 1, 25 if upper == 200 else 100))
            ax.set_xlim(-upper / 100, upper * 1.01)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 4, 5, 10]))

    def curve(ax, key, color, label="", marker="o", zoom=False):
        mask = (x >= 70) & (x <= 80) if zoom else x <= upper
        ax.plot(
            x[mask],
            s[key][mask],
            color=color,
            marker=marker,
            ms=4.3 if zoom else (3.25 if upper == 200 else 2.45),
            markeredgecolor="white",
            mew=0.45 if zoom else 0.15,
            lw=1.35 if zoom else 1.1,
            label=label,
        )

    def export(fig, name):
        for ext in ["png", "pdf", "svg"]:
            fig.savefig(out / (name + "." + ext), dpi=450)
        fig.savefig(out / (name + "_preview.png"), dpi=125)
        plt.close(fig)

    for upper in (500, 200):
        fig, axes = plt.subplots(3, 2, figsize=(7.25, 7.45))
        fig.subplots_adjust(
            top=0.856, bottom=0.133, left=0.106, right=0.97, hspace=0.55, wspace=0.36
        )
        fig.text(
            0.035,
            0.946,
            f"PD tracking across 0–{upper} ms of feedback delay",
            weight="bold",
            fontsize=13,
        )
        fig.text(
            0.035,
            0.908,
            "Both joint angles and velocities delayed   •   Five clockwise cycles per run   •   5.4 s per cycle",
            color=gray,
        )
        for i, (name, key, units, c) in enumerate(
            [
                ("Base joint", "base_rmse_deg", "Angular RMSE (°)", blue),
                ("Arm joint", "arm_rmse_deg", "Angular RMSE (°)", orange),
                ("Tool tip over the full trajectory", "tip_yz_rmse_mm", "2D RMSE (mm)", green),
                ("Tool tip at the final time point", "tip_yz_final_mm", "2D distance (mm)", purple),
                ("Peak joint speed", "peak_arm_deg_s", "Speed (°/s)", orange),
                ("Motor torque saturation", "saturated_pct", "Time at limit (%)", gray),
            ]
        ):
            ax = axes.flat[i]
            frame(ax, i, name, units)
            curve(ax, key, c, "Arm")
            if i == 4:
                curve(ax, "peak_base_deg_s", blue, "Base", "s")
                ax.legend(
                    loc="center right",
                    bbox_to_anchor=(1.02, 0.61),
                    frameon=False,
                    ncol=2,
                    fontsize=7,
                    handlelength=1.4,
                    columnspacing=1.1,
                )
            ax.set_ylim(0, 100 if i == 5 else s[key][x <= upper].max() * 1.09)
            if i >= 4:
                ax.set_xlabel("Feedback delay (ms)")
        fig.text(
            0.035,
            0.057,
            f"Dashed lines mark the first tested delay with simulated contact ({contact:g} ms). Saturation counts either motor.",
            fontsize=7.55,
            color=gray,
        )
        fig.text(
            0.035,
            0.032,
            "Tool errors use the Y–Z projection. Each point represents one deterministic run sampled at 1 ms intervals.",
            fontsize=7.55,
            color=gray,
        )
        export(fig, "pd_delay_sweep" if upper == 500 else "pd_delay_0_200ms")
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.4))
    fig.subplots_adjust(top=0.81, bottom=0.17, left=0.106, right=0.97, hspace=0.56, wspace=0.36)
    fig.text(0.035, 0.94, "Where tracking deteriorates", fontsize=13, weight="bold")
    fig.text(
        0.035,
        0.89,
        f"Shaded interval from first torque saturation ({sat:g} ms) to first simulated contact ({contact:g} ms) in this sweep.",
        color=gray,
    )
    for i, (name, unit, series) in enumerate(
        [
            (
                "Joint tracking",
                "Angular RMSE (°)",
                [("base_rmse_deg", blue, "Base"), ("arm_rmse_deg", orange, "Arm")],
            ),
            (
                "Peak joint speed",
                "Speed (°/s)",
                [("peak_base_deg_s", blue, "Base"), ("peak_arm_deg_s", orange, "Arm")],
            ),
            (
                "Tool tracking across cycles",
                "2D RMSE (mm)",
                [
                    ("cycle_1_tip_rmse_mm", gray, "Cycle 1"),
                    ("cycle_5_tip_rmse_mm", green, "Cycle 5"),
                ],
            ),
            (
                "Motor torque saturation",
                "Time at limit (%)",
                [("saturated_pct", purple, "Either motor")],
            ),
        ]
    ):
        ax = axes.flat[i]
        frame(ax, i, name, unit, True)
        for j, (key, c, label) in enumerate(series):
            curve(ax, key, c, label, "s" if j == 0 else "o", True)
        if i < 3:
            ax.legend(
                loc="upper left", frameon=False, fontsize=7, handlelength=1.4, borderaxespad=0.3
            )
        if i >= 2:
            ax.set_xlabel("Feedback delay (ms)")
        ax.set_ylim([0, 0, 40, 0][i], [35, 900, 150, 55][i])
    fig.text(
        0.035,
        0.05,
        "One deterministic run per delay. Cycle errors use the Y–Z projection and exclude the final 60 ms hold.",
        fontsize=7.7,
        color=gray,
    )
    export(fig, "pd_delay_transition")
