"""
visualizations.py
=================
Matplotlib visualizations for actuarial loss reserving.

Covers all four model outputs:
  - Triangle        →  heatmap, age-to-age factor matrix
  - ChainLadder     →  development curves, % developed
  - BornhuetterFerguson → CL vs BF IBNR comparison, a priori vs CL ultimate
  - MackModel       →  IBNR with uncertainty bands, CV per AY

Usage
-----
>>> from visualizations import ReservingPlots
>>> plots = ReservingPlots(tri, cl, bf, mack, company="Hastings Mut Ins Co")
>>> plots.triangle_heatmap()
>>> plots.plot_all()
>>> plt.show()
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from trΔ import Triangle
from cl import ChainLadder
from bornhuetter_ferguson import BornhuetterFerguson
from mack_model import MackModel


# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":      "white",
    "axes.facecolor":        "#F9FAFB",
    "axes.edgecolor":        "#D1D5DB",
    "axes.grid":             True,
    "grid.color":            "#E5E7EB",
    "grid.linewidth":        0.6,
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "font.family":           "sans-serif",
    "axes.titlesize":        13,
    "axes.titleweight":      "bold",
    "axes.labelsize":        11,
    "xtick.labelsize":       10,
    "ytick.labelsize":       10,
    "legend.framealpha":     0.9,
    "legend.edgecolor":      "#D1D5DB",
    "legend.fontsize":       9,
})

_BLUE   = "#2563EB"
_RED    = "#DC2626"
_GREEN  = "#16A34A"
_ORANGE = "#EA580C"
_GREY   = "#6B7280"

_AY_COLORS = [
    "#2563EB", "#DC2626", "#16A34A", "#EA580C", "#7C3AED",
    "#0891B2", "#BE185D", "#CA8A04", "#15803D", "#9333EA",
]


def _fmt_k(x, _=None) -> str:
    """Format axis tick: 1,234,000 → '1,234'"""
    return f"{x / 1_000:,.0f}k" if x >= 1_000 else f"{x:,.0f}"


class ReservingPlots:
    """
    Container for all reserving visualizations.

    Parameters
    ----------
    triangle : Triangle
    chain_ladder : ChainLadder
    bf : BornhuetterFerguson
    mack : MackModel
    company : str
        Company name used in chart titles.
    """

    def __init__(
        self,
        triangle: Triangle,
        chain_ladder: ChainLadder,
        bf: BornhuetterFerguson,
        mack: MackModel,
        company: str = "",
    ) -> None:
        self.tri  = triangle
        self.cl   = chain_ladder
        self.bf   = bf
        self.mack = mack
        self.name = company
        self._ays = [str(ay) for ay in triangle.accident_years]
        self._dps = triangle.development_periods

    def _title(self, text: str) -> str:
        return f"{self.name} — {text}" if self.name else text

    # ----------------------------------------------------------------------- #
    # 1. Triangle heatmap                                                      #
    # ----------------------------------------------------------------------- #

    def triangle_heatmap(self) -> plt.Figure:
        """Heatmap of the cumulative paid loss triangle."""
        C   = self.tri.cumulative
        n_ay, n_dp = C.shape

        fig, ax = plt.subplots(figsize=(12, 6))

        # Mask NaN cells
        C_masked = np.ma.masked_invalid(C)
        cmap = plt.cm.Blues
        cmap.set_bad(color="#E5E7EB")

        im = ax.imshow(C_masked, cmap=cmap, aspect="auto")
        plt.colorbar(im, ax=ax, label="Cumulative Losses")

        # Annotate cells
        for i in range(n_ay):
            for j in range(n_dp):
                if not np.isnan(C[i, j]):
                    val = f"{C[i, j]:,.0f}"
                    brightness = C[i, j] / np.nanmax(C)
                    color = "white" if brightness > 0.55 else "#1F2937"
                    ax.text(j, i, val, ha="center", va="center",
                            fontsize=8, color=color)

        ax.set_xticks(range(n_dp))
        ax.set_xticklabels(self._dps)
        ax.set_yticks(range(n_ay))
        ax.set_yticklabels(self._ays)
        ax.set_xlabel("Development Period")
        ax.set_ylabel("Accident Year")
        ax.set_title(self._title("Cumulative Paid Loss Triangle"))
        ax.grid(False)

        fig.tight_layout()
        return fig

    # ----------------------------------------------------------------------- #
    # 2. Age-to-age factor matrix                                              #
    # ----------------------------------------------------------------------- #

    def factor_matrix(self) -> plt.Figure:
        """
        Individual age-to-age factors per AY with
        volume-weighted average overlaid.
        """
        matrix = self.tri.age_to_age_matrix()
        vw     = self.tri.age_to_age_factors()
        cols   = list(matrix.columns)
        x      = range(len(cols))

        fig, ax = plt.subplots(figsize=(13, 5))

        for i, ay in enumerate(self.tri.accident_years):
            row = matrix.iloc[i]
            mask = ~np.isnan(row.values)
            ax.scatter(
                [xi for xi, m in zip(x, mask) if m],
                row.values[mask],
                color=_AY_COLORS[i % len(_AY_COLORS)],
                s=50, alpha=0.75, zorder=3,
                label=str(ay),
            )

        # Volume-weighted line
        ax.plot(x, vw, color=_RED, linewidth=2.5,
                linestyle="--", marker="D", markersize=8,
                label="Volume-weighted avg", zorder=4)

        ax.set_xticks(list(x))
        ax.set_xticklabels(cols, rotation=30, ha="right")
        ax.set_xlabel("Development Transition")
        ax.set_ylabel("Link Ratio")
        ax.set_title(self._title("Age-to-Age Development Factors"))
        ax.legend(loc="upper right", ncol=2)

        fig.tight_layout()
        return fig

    # ----------------------------------------------------------------------- #
    # 3. Development curves                                                    #
    # ----------------------------------------------------------------------- #

    def development_curves(self) -> plt.Figure:
        """
        Cumulative loss development per AY.
        Solid = observed, dashed = Chain Ladder projection.
        """
        C_obs = self.tri.cumulative
        C_dev = self.cl.developed_triangle.values
        dps   = self.tri.development_periods
        ages  = self.tri.age_of_latest

        fig, ax = plt.subplots(figsize=(13, 6))

        for i, ay in enumerate(self.tri.accident_years):
            j   = ages[i]
            col = _AY_COLORS[i % len(_AY_COLORS)]

            # Observed
            ax.plot(dps[:j + 1], C_obs[i, :j + 1],
                    color=col, linewidth=2, marker="o", markersize=4,
                    label=str(ay))

            # Projected
            if j < self.tri.n_development_periods - 1:
                ax.plot(dps[j:], C_dev[i, j:],
                        color=col, linewidth=2, linestyle=":",
                        marker="o", markersize=4)

        # Legend entries for line styles
        ax.plot([], [], color=_GREY, linewidth=2,
                linestyle="-",  label="Observed")
        ax.plot([], [], color=_GREY, linewidth=2,
                linestyle=":",  label="Projected (CL)")

        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_k))
        ax.set_xlabel("Development Period")
        ax.set_ylabel("Cumulative Paid Losses")
        ax.set_title(
            self._title("Loss Development Curves  (solid = observed, dotted = projected)")
        )
        ax.legend(loc="upper left", ncol=2)

        fig.tight_layout()
        return fig

    # ----------------------------------------------------------------------- #
    # 4. % Developed per AY                                                    #
    # ----------------------------------------------------------------------- #

    def pct_developed(self) -> plt.Figure:
        """Fraction of ultimate losses already emerged per accident year."""
        pct_all = self.tri.percent_developed()
        ages    = self.tri.age_of_latest
        pct_ay  = np.array([pct_all[j] for j in ages]) * 100

        colors = [
            _GREEN  if p >= 90 else
            _ORANGE if p >= 50 else
            _RED
            for p in pct_ay
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        bars = ax.bar(self._ays, pct_ay, color=colors, edgecolor="white",
                      linewidth=0.8)

        for bar, val in zip(bars, pct_ay):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.0,
                    f"{val:.1f}%", ha="center", va="bottom",
                    fontsize=9, color="#1F2937")

        ax.axhline(90, color=_GREY, linestyle="--", linewidth=1,
                   label="90% threshold")
        ax.set_ylim(0, 115)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.set_xlabel("Accident Year")
        ax.set_ylabel("% Developed")
        ax.set_title(self._title("% of Ultimate Losses Developed by Accident Year"))
        ax.legend()

        legend_patches = [
            Patch(color=_GREEN,  label="≥ 90%  (mature)"),
            Patch(color=_ORANGE, label="50–90%"),
            Patch(color=_RED,    label="< 50%  (young)"),
        ]
        ax.legend(handles=legend_patches, loc="lower right")

        fig.tight_layout()
        return fig

    # ----------------------------------------------------------------------- #
    # 5. CL vs BF — IBNR comparison                                           #
    # ----------------------------------------------------------------------- #

    def cl_vs_bf_ibnr(self) -> plt.Figure:
        """Grouped bar chart: Chain Ladder vs Bornhuetter-Ferguson IBNR."""
        cl_ibnr = self.cl.ibnr
        bf_ibnr = self.bf.ibnr
        x       = np.arange(len(self._ays))
        w       = 0.35

        fig, ax = plt.subplots(figsize=(12, 5))

        b1 = ax.bar(x - w / 2, cl_ibnr, w, label="Chain Ladder",
                    color=_BLUE, edgecolor="white")
        b2 = ax.bar(x + w / 2, bf_ibnr, w,
                    label=f"Bornhuetter-Ferguson (ELR={self.bf.elr:.0%})",
                    color=_ORANGE, edgecolor="white")

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        h + max(cl_ibnr.max(), bf_ibnr.max()) * 0.01,
                        f"{h:,.0f}", ha="center", va="bottom",
                        fontsize=8, color="#1F2937")

        ax.set_xticks(x)
        ax.set_xticklabels(self._ays)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_k))
        ax.set_xlabel("Accident Year")
        ax.set_ylabel("IBNR")
        ax.set_title(self._title("IBNR Reserve: Chain Ladder vs Bornhuetter-Ferguson"))
        ax.legend()

        fig.tight_layout()
        return fig

    # ----------------------------------------------------------------------- #
    # 6. A priori vs CL ultimate                                               #
    # ----------------------------------------------------------------------- #

    def apriori_vs_cl_ultimate(self) -> plt.Figure:
        """
        Scatter: a priori ultimate (Premium × ELR) vs CL ultimate per AY.
        Points above the diagonal → prior is more optimistic than CL.
        """
        cl_ult = self.cl.ultimates
        ap_ult = self.bf.apriori_ultimate

        lim = max(cl_ult.max(), ap_ult.max()) * 1.08

        fig, ax = plt.subplots(figsize=(7, 7))

        ax.plot([0, lim], [0, lim], color=_GREY,
                linestyle="--", linewidth=1, label="CL = A priori")

        for i, ay in enumerate(self._ays):
            ax.scatter(cl_ult[i], ap_ult[i],
                       color=_AY_COLORS[i % len(_AY_COLORS)],
                       s=90, zorder=3)
            ax.annotate(str(ay),
                        xy=(cl_ult[i], ap_ult[i]),
                        xytext=(6, 4), textcoords="offset points",
                        fontsize=9, color="#1F2937")

        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_k))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_k))
        ax.set_xlabel("Chain Ladder Ultimate")
        ax.set_ylabel(f"A Priori Ultimate  (Premium × ELR {self.bf.elr:.0%})")
        ax.set_title(self._title("A Priori vs Chain Ladder Ultimate"))
        ax.legend()

        fig.tight_layout()
        return fig

    # ----------------------------------------------------------------------- #
    # 7. IBNR with Mack uncertainty bands                                      #
    # ----------------------------------------------------------------------- #

    def mack_uncertainty(self) -> plt.Figure:
        """IBNR per AY with Mack ±1 SE and ±2 SE uncertainty intervals."""
        ibnr = self.mack.cl.ibnr
        se   = self.mack.se_ay

        fig, ax = plt.subplots(figsize=(12, 6))

        # IBNR bars — pass string categories directly (avoids x-axis issues)
        ax.bar(self._ays, ibnr, color=_BLUE, edgecolor="white",
               linewidth=0.5, label="IBNR (CL)", zorder=3)

        # ±1 SE error bars
        ax.errorbar(
            self._ays, ibnr,
            yerr=se,
            fmt="none",
            ecolor=_ORANGE, elinewidth=2.5,
            capsize=6, capthick=2,
            label="±1 SE", zorder=4,
        )

        # ±2 SE whiskers
        ax.errorbar(
            self._ays, ibnr,
            yerr=2 * se,
            fmt="none",
            ecolor="#FCA5A5", elinewidth=1.2,
            capsize=4, capthick=1.2,
            label="±2 SE", zorder=3,
        )

        # SE value labels above ±1 SE cap
        top = (ibnr + se).max()
        for ay, iv, sv in zip(self._ays, ibnr, se):
            if sv > 10:
                ax.text(ay, iv + sv + top * 0.02,
                        f"{sv:,.0f}",
                        ha="center", va="bottom",
                        fontsize=8, color=_GREY)

        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_k))
        ax.set_xlabel("Accident Year")
        ax.set_ylabel("IBNR")
        ax.set_title(
            self._title(
                f"IBNR with Mack Uncertainty  "
                f"(Total: {self.mack.cl.total_ibnr:,.0f}  ±SE: {self.mack.se_total:,.0f})"
            )
        )
        ax.legend(loc="upper left")

        fig.tight_layout()
        return fig

    # ----------------------------------------------------------------------- #
    # 8. Coefficient of variation per AY                                       #
    # ----------------------------------------------------------------------- #

    def mack_cv(self) -> plt.Figure:
        """CV (SE / IBNR) per AY — shows how uncertainty grows for younger AYs."""
        cv   = self.mack.cv_ay
        ibnr = self.mack.cl.ibnr
        valid = ~np.isnan(cv) & (ibnr > 0)

        ays_v = [ay for ay, v in zip(self._ays, valid) if v]
        cv_v  = cv[valid] * 100

        colors = [
            _GREEN  if c < 30 else
            _ORANGE if c < 75 else
            _RED
            for c in cv_v
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        bars = ax.bar(ays_v, cv_v, color=colors, edgecolor="white")

        for bar, val in zip(bars, cv_v):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1,
                    f"{val:.1f}%", ha="center", va="bottom",
                    fontsize=9, color="#1F2937")

        ax.axhline(30, color=_GREEN, linestyle="--",
                   linewidth=1, label="30% — low uncertainty")
        ax.axhline(75, color=_RED,   linestyle="--",
                   linewidth=1, label="75% — high uncertainty")

        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.set_xlabel("Accident Year")
        ax.set_ylabel("CV  (SE / IBNR)")
        ax.set_title(
            self._title("Mack Reserve Uncertainty — Coefficient of Variation per AY")
        )
        ax.legend()

        fig.tight_layout()
        return fig

    # ----------------------------------------------------------------------- #
    # Plot all                                                                 #
    # ----------------------------------------------------------------------- #

    def plot_all(self) -> None:
        """Generate and show all 8 charts."""
        charts = [
            ("Triangle Heatmap",        self.triangle_heatmap),
            ("Factor Matrix",           self.factor_matrix),
            ("Development Curves",      self.development_curves),
            ("% Developed",             self.pct_developed),
            ("CL vs BF IBNR",           self.cl_vs_bf_ibnr),
            ("A Priori vs CL Ultimate", self.apriori_vs_cl_ultimate),
            ("Mack Uncertainty",        self.mack_uncertainty),
            ("Mack CV",                 self.mack_cv),
        ]
        for name, fn in charts:
            print(f"Generating: {name}")
            fn()
        plt.show()

