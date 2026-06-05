"""
chain_ladder.py
===============
Chain Ladder (Development) method for non-life insurance loss reserving.

The Chain Ladder projects each accident year's cumulative losses to ultimate
by multiplying the latest observed value by the corresponding CDF to ultimate.
Development factors are estimated from the observed triangle using
volume-weighted averages across accident years.

Mathematics
-----------
Age-to-age factors (volume-weighted):

    f_k = Σ_i C[i, k+1] / Σ_i C[i, k]     (sum over AYs where both known)

CDF to ultimate at period j (with tail factor τ):

    F_j = f_j · f_{j+1} · … · f_{n-2} · τ

Projected ultimate for accident year i (currently at development period j):

    Ĉ_i = C[i, j] · F_j

IBNR for accident year i:

    IBNR_i = Ĉ_i - C[i, j]

Reference
---------
Mack, T. (1993). Distribution-free calculation of the standard error of
chain ladder reserve estimates. ASTIN Bulletin, 23(2), 213–225.
"""

import numpy as np
import pandas as pd
from trΔ import Triangle


class ChainLadder:
    """
    Chain Ladder reserving method.

    Parameters
    ----------
    triangle : Triangle
        A cumulative loss development triangle.
    tail : float
        Tail factor applied beyond the last observed development period.
        Use 1.0 (default) if losses are assumed fully developed at the
        last observed period.

    Attributes
    ----------
    factors : np.ndarray, shape (n_dp - 1,)
        Volume-weighted age-to-age development factors.
    cdf : np.ndarray, shape (n_dp,)
        Cumulative development factors (CDF) to ultimate.
    ultimates : np.ndarray, shape (n_ay,)
        Projected ultimate losses per accident year.
    ibnr : np.ndarray, shape (n_ay,)
        IBNR reserve per accident year.
    total_ibnr : float
        Total IBNR reserve across all accident years.
    """

    def __init__(self, triangle: Triangle, tail: float = 1.0) -> None:
        if not isinstance(triangle, Triangle):
            raise TypeError("triangle must be an instance of Triangle.")
        if tail < 1.0:
            raise ValueError("tail must be >= 1.0.")

        self.triangle = triangle
        self.tail = tail

        # --- Fit: estimate factors and project ---
        self.factors: np.ndarray = triangle.age_to_age_factors()
        self.cdf: np.ndarray = triangle.cdf_to_ultimate(tail=tail)

        self._developed: np.ndarray = self._project_triangle()
        ages = self.triangle.age_of_latest
        self.ultimates: np.ndarray = (
            self.triangle.latest_diagonal * np.array([self.cdf[j] for j in ages])
        )
        self.ibnr: np.ndarray = self.ultimates - triangle.latest_diagonal
        self.total_ibnr: float = float(np.nansum(self.ibnr))

    # ----------------------------------------------------------------------- #
    # Private                                                                  #
    # ----------------------------------------------------------------------- #

    def _project_triangle(self) -> np.ndarray:
        """
        Fill the lower-right corner of the triangle using CL factors.

        For accident year i currently at development period j, the projected
        value at any future period k > j is:

            Ĉ[i, k] = C[i, j] · (F_j / F_k)

        where F_j / F_k = f_j · f_{j+1} · … · f_{k-1} is the partial
        development factor from j to k.

        For the ultimate (k = last period, F_k = tail):
            Ĉ[i, ultimate] = C[i, j] · F_j / tail
        """
        C = self.triangle.cumulative       # already a copy
        ages = self.triangle.age_of_latest
        cdf = self.cdf
        n_dp = self.triangle.n_development_periods

        for i in range(self.triangle.n_accident_years):
            j = ages[i]                    # 0-based index of latest known value
            for k in range(j + 1, n_dp):
                # Guard: both CDFs must be defined (non-NaN)
                if not np.isnan(cdf[j]) and not np.isnan(cdf[k]):
                    C[i, k] = C[i, j] * cdf[j] / cdf[k]

        return C

    # ----------------------------------------------------------------------- #
    # Results                                                                  #
    # ----------------------------------------------------------------------- #

    @property
    def developed_triangle(self) -> pd.DataFrame:
        """
        The completed triangle as a DataFrame.

        Observed cells retain their original values; projected cells are
        filled using Chain Ladder factors. The lower-right corner that was
        NaN in the input is now populated with estimates.

        Returns
        -------
        pd.DataFrame of shape (n_ay, n_dp)
        """
        return pd.DataFrame(
            self._developed,
            index=self.triangle.accident_years,
            columns=self.triangle.development_periods,
        )

    def reserve_summary(self) -> pd.DataFrame:
        """
        Per-accident-year reserve table.

        Columns
        -------
        Latest      : most recent observed cumulative loss
        Ultimate    : projected ultimate loss (Chain Ladder estimate)
        IBNR        : Ultimate − Latest  (the reserve)
        % Developed : fraction of ultimate already emerged (1 / CDF)

        The final row contains column totals (% Developed is left blank).

        Returns
        -------
        pd.DataFrame
        """
        latest = self.triangle.latest_diagonal
        pct_dev = self.triangle.percent_developed(tail=self.tail)
        ages = self.triangle.age_of_latest

        # Map each AY to its % developed at the current development age
        pct_per_ay = np.array([pct_dev[j] for j in ages])

        df = pd.DataFrame(
            {
                "Latest":      latest,
                "Ultimate":    self.ultimates,
                "IBNR":        self.ibnr,
                "% Developed": pct_per_ay,
            },
            index=self.triangle.accident_years,
        )
        df.index.name = "Accident Year"

        total = pd.DataFrame(
            {
                "Latest":      [latest.sum()],
                "Ultimate":    [self.ultimates.sum()],
                "IBNR":        [self.total_ibnr],
                "% Developed": [np.nan],
            },
            index=["Total"],
        )
        total.index.name = "Accident Year"

        return pd.concat([df, total])

    # ----------------------------------------------------------------------- #
    # Display                                                                  #
    # ----------------------------------------------------------------------- #

    def summary(self) -> None:
        """Print a formatted reserving report to stdout."""
        W = 68

        print("=" * W)
        print("Chain Ladder — Loss Reserve Report")
        print(f"  Tail factor  :  {self.tail:.4f}")
        print(f"  Total IBNR   :  {self.total_ibnr:>15,.0f}")
        print("=" * W)

        df = self.reserve_summary()

        fmt = {
            "Latest":      "{:>13,.0f}".format,
            "Ultimate":    "{:>13,.0f}".format,
            "IBNR":        "{:>13,.0f}".format,
            "% Developed": lambda x: f"{x:>11.2%}" if not np.isnan(x) else f"{'—':>11}",
        }
        print(df.to_string(formatters=fmt))

        print("=" * W)
        print("\nAge-to-age factors (volume-weighted):")

        n = self.triangle.n_development_periods
        dp = self.triangle.development_periods
        labels = [f"{dp[k]}→{dp[k+1]}" for k in range(n - 1)]
        factors_series = pd.Series(self.factors, index=labels, name="f_k")
        print(factors_series.to_string(float_format="{:.6f}".format))

        print("\nCDF to ultimate:")
        cdf_series = pd.Series(self.cdf, index=dp, name="CDF")
        print(cdf_series.to_string(float_format="{:.6f}".format))

    def __repr__(self) -> str:
        return (
            f"ChainLadder("
            f"n_ay={self.triangle.n_accident_years}, "
            f"tail={self.tail}, "
            f"total_ibnr={self.total_ibnr:,.0f})"
        )
