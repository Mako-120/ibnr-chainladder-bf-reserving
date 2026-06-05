"""
mack_model.py
=============
Mack (1993) distribution-free standard error for Chain Ladder reserves.

Mack's model makes three assumptions about the development process:

  (M1) E[C_{i,k+1} | C_{i,1}, ..., C_{i,k}] = C_{i,k} · f_k
       (expected future development proportional to current value)

  (M2) Var[C_{i,k+1} | C_{i,1}, ..., C_{i,k}] = C_{i,k} · σ²_k
       (variance also proportional to current value)

  (M3) Accident years are mutually independent.

Under these assumptions, Mack derives closed-form expressions for the
mean squared error (MSE) of both individual AY reserves and the total
reserve — without assuming any parametric distribution for the losses.

Mathematics
-----------
Variance parameters (estimated from the triangle):

    σ²_k = 1/(n_k - 1) · Σ_i C_{i,k} · (C_{i,k+1}/C_{i,k} - f_k)²

where n_k = number of AYs contributing to factor f_k (those with both
C_{i,k} and C_{i,k+1} observed).  When only one pair is available
(n_k = 1), σ²_k is extrapolated from the two preceding estimates:

    σ²_k = min(σ²_{k-1}² / σ²_{k-2},  min(σ²_{k-2}, σ²_{k-1}))

MSE of reserve for a single accident year i (latest at column j_i):

    mse(R_i) = Û²_i · Σ_{k=j_i}^{n-2} [σ²_k/f²_k · (1/Û_{i,k} + 1/S_k)]

MSE of total reserve (accounts for correlated parameter estimation):

    mse(R_total) = Σ_i mse(R_i)
                 + 2 · Σ_{i<l} Û_i · Û_l · Σ_{k=max(j_i,j_l)}^{n-2} [σ²_k/(f²_k · S_k)]

where:
    Û_{i,k}  projected cumulative losses for AY i at development period k
    S_k      Σ_i C_{i,k}  (denominator of volume-weighted factor f_k)

Reference
---------
Mack, T. (1993). Distribution-free calculation of the standard error of
chain ladder reserve estimates. ASTIN Bulletin, 23(2), 213–225.
"""

import numpy as np
import pandas as pd
from trΔ import Triangle
from cl import ChainLadder


class MackModel:
    """
    Distribution-free standard error for Chain Ladder reserves (Mack 1993).

    Parameters
    ----------
    chain_ladder : ChainLadder
        A fitted ChainLadder instance. MackModel uses its triangle,
        factors, CDF, and developed triangle directly.

    Attributes
    ----------
    sigma2 : np.ndarray, shape (n_dp - 1,)
        Estimated variance parameters σ²_k per development period.
    mse_ay : np.ndarray, shape (n_ay,)
        Mean squared error of reserve per accident year.
    se_ay : np.ndarray, shape (n_ay,)
        Standard error of reserve per accident year (sqrt of mse_ay).
    cv_ay : np.ndarray, shape (n_ay,)
        Coefficient of variation per AY: se_ay / |ibnr|.
    mse_total : float
        MSE of total reserve (includes cross-AY covariance terms).
    se_total : float
        Standard error of total reserve.
    cv_total : float
        Coefficient of variation of total reserve.
    """

    def __init__(self, chain_ladder: ChainLadder) -> None:
        if not isinstance(chain_ladder, ChainLadder):
            raise TypeError("chain_ladder must be an instance of ChainLadder.")

        self.cl = chain_ladder
        self.triangle = chain_ladder.triangle

        # Pre-compute S_k denominators (shared across methods)
        self._S = self._factor_denominators()

        # Fit
        self.sigma2: np.ndarray = self._estimate_sigma2()
        self.mse_ay: np.ndarray = self._mse_per_ay()
        self.se_ay: np.ndarray  = np.sqrt(np.maximum(self.mse_ay, 0))
        self.cv_ay: np.ndarray  = self._cv_per_ay()
        self.mse_total: float   = self._mse_total()
        self.se_total: float    = float(np.sqrt(max(self.mse_total, 0)))
        self.cv_total: float    = (
            self.se_total / abs(self.cl.total_ibnr)
            if self.cl.total_ibnr != 0 else np.nan
        )

    # ----------------------------------------------------------------------- #
    # Private helpers                                                          #
    # ----------------------------------------------------------------------- #

    def _factor_denominators(self) -> np.ndarray:
        """
        S_k = Σ_i C_{i,k}  over rows contributing to factor k.

        This is the denominator of the volume-weighted age-to-age factor,
        and appears in the MSE formula as a measure of 'data richness' at
        development period k.
        """
        C = self.triangle.cumulative
        n_dp = self.triangle.n_development_periods
        S = np.full(n_dp - 1, np.nan)

        for k in range(n_dp - 1):
            mask = ~np.isnan(C[:, k]) & ~np.isnan(C[:, k + 1])
            if mask.sum() > 0:
                S[k] = C[mask, k].sum()

        return S

    def _estimate_sigma2(self) -> np.ndarray:
        """
        Estimate variance parameters σ²_k from the observed triangle.

        For periods with only one contributing AY, extrapolate using
        the two preceding estimates (Mack 1993, formula 3.6).
        """
        C = self.triangle.cumulative
        f = self.cl.factors
        n_dp = self.triangle.n_development_periods
        sigma2 = np.full(n_dp - 1, np.nan)

        for k in range(n_dp - 1):
            mask = ~np.isnan(C[:, k]) & ~np.isnan(C[:, k + 1])
            n_k = mask.sum()

            if n_k >= 2:
                indiv_factors = C[mask, k + 1] / C[mask, k]
                sigma2[k] = (
                    C[mask, k] * (indiv_factors - f[k]) ** 2
                ).sum() / (n_k - 1)

        # Extrapolate NaN entries using the last two estimated values
        for k in range(n_dp - 1):
            if np.isnan(sigma2[k]):
                prev = [sigma2[j] for j in range(k) if not np.isnan(sigma2[j])]
                if len(prev) >= 2:
                    s1, s2 = prev[-1], prev[-2]   # σ²_{k-1}, σ²_{k-2}
                    extrapolated = s1 ** 2 / s2 if s2 > 0 else s1
                    sigma2[k] = min(extrapolated, min(s1, s2))
                elif len(prev) == 1:
                    sigma2[k] = prev[-1]

        return sigma2

    def _mse_per_ay(self) -> np.ndarray:
        """
        MSE of reserve for each accident year (Mack 1993, equation 3.5).

            mse(R_i) = Û²_i · Σ_{k=j_i}^{n-2} [σ²_k/f²_k · (1/Û_{i,k} + 1/S_k)]
        """
        C_dev = self.cl._developed
        f = self.cl.factors
        ages = self.triangle.age_of_latest
        n_ay = self.triangle.n_accident_years
        n_dp = self.triangle.n_development_periods

        mse = np.zeros(n_ay)

        for i in range(n_ay):
            j = ages[i]
            ultimate = self.cl.ultimates[i] 

            total = 0.0
            for k in range(j, n_dp - 1):
                if np.isnan(self.sigma2[k]) or f[k] == 0 or np.isnan(f[k]):
                    continue
                c_ik = C_dev[i, k]           # projected value at column k
                s_k  = self._S[k]
                if c_ik <= 0 or np.isnan(c_ik) or np.isnan(s_k) or s_k <= 0:
                    continue
                total += (self.sigma2[k] / f[k] ** 2) * (1 / c_ik + 1 / s_k)

            mse[i] = ultimate ** 2 * total

        return mse

    def _mse_total(self) -> float:
        """
        MSE of total reserve, including cross-AY covariance terms
        arising from shared parameter estimation (Mack 1993, eq. 3.7).

            mse(R_total) = Σ_i mse(R_i)
                         + 2·Σ_{i<l} Û_i · Û_l · Σ_{k=max(j_i,j_l)}^{n-2} [σ²_k/(f²_k·S_k)]
        """
        C_dev = self.cl._developed
        f = self.cl.factors
        ages = self.triangle.age_of_latest
        n_ay = self.triangle.n_accident_years
        n_dp = self.triangle.n_development_periods

        # Cross-AY covariance terms
        cross = 0.0
        for i in range(n_ay):
            for l in range(i + 1, n_ay):
                k_start = max(ages[i], ages[l])
                u_i = self.cl.ultimates[i]
                u_l = self.cl.ultimates[l]

                term = 0.0
                for k in range(k_start, n_dp - 1):
                    if np.isnan(self.sigma2[k]) or f[k] == 0 or np.isnan(f[k]):
                        continue
                    s_k = self._S[k]
                    if np.isnan(s_k) or s_k <= 0:
                        continue
                    term += self.sigma2[k] / (f[k] ** 2 * s_k)

                cross += 2 * u_i * u_l * term

        return float(self.mse_ay.sum() + cross)

    def _cv_per_ay(self) -> np.ndarray:
        """Coefficient of variation per AY: se / |IBNR|."""
        cv = np.full(self.triangle.n_accident_years, np.nan)
        for i, (se, ibnr) in enumerate(zip(self.se_ay, self.cl.ibnr)):
            if ibnr != 0 and not np.isnan(ibnr):
                cv[i] = se / abs(ibnr)
        return cv

    # ----------------------------------------------------------------------- #
    # Results                                                                  #
    # ----------------------------------------------------------------------- #

    def reserve_summary(self) -> pd.DataFrame:
        """
        Per-AY reserve table with Mack standard errors.

        Columns
        -------
        IBNR        : Chain Ladder reserve
        SE          : Mack standard error
        CV          : Coefficient of variation (SE / IBNR)
        IBNR - 1 SE : Lower bound of ±1 SE interval
        IBNR + 1 SE : Upper bound of ±1 SE interval

        Returns
        -------
        pd.DataFrame
        """
        ibnr = self.cl.ibnr

        df = pd.DataFrame(
            {
                "IBNR":        ibnr,
                "SE":          self.se_ay,
                "CV":          self.cv_ay,
                "IBNR - 1 SE": ibnr - self.se_ay,
                "IBNR + 1 SE": ibnr + self.se_ay,
            },
            index=self.triangle.accident_years,
        )
        df.index.name = "Accident Year"

        total = pd.DataFrame(
            {
                "IBNR":        [self.cl.total_ibnr],
                "SE":          [self.se_total],
                "CV":          [self.cv_total],
                "IBNR - 1 SE": [self.cl.total_ibnr - self.se_total],
                "IBNR + 1 SE": [self.cl.total_ibnr + self.se_total],
            },
            index=["Total"],
        )
        total.index.name = "Accident Year"

        return pd.concat([df, total])

    def sigma2_summary(self) -> pd.DataFrame:
        """
        Estimated variance parameters σ²_k and σ_k per development period.

        Rows marked with * indicate extrapolated values (insufficient data).

        Returns
        -------
        pd.DataFrame
        """
        C = self.triangle.cumulative
        n_dp = self.triangle.n_development_periods
        dp = self.triangle.development_periods

        n_pairs = []
        for k in range(n_dp - 1):
            mask = ~np.isnan(C[:, k]) & ~np.isnan(C[:, k + 1])
            n_pairs.append(int(mask.sum()))

        labels = [
            f"{dp[k]}→{dp[k+1]}{'*' if n_pairs[k] < 2 else ''}"
            for k in range(n_dp - 1)
        ]

        return pd.DataFrame(
            {
                "n pairs":  n_pairs,
                "sigma²":   self.sigma2,
                "sigma":    np.sqrt(self.sigma2),
            },
            index=labels,
        )

    # ----------------------------------------------------------------------- #
    # Display                                                                  #
    # ----------------------------------------------------------------------- #

    def summary(self) -> None:
        """Print a formatted Mack model report."""
        W = 72

        print("=" * W)
        print("Mack Model — Distribution-Free Reserve Uncertainty")
        print(f"  Total IBNR  :  {self.cl.total_ibnr:>15,.0f}")
        print(f"  Total SE    :  {self.se_total:>15,.0f}")
        print(f"  Total CV    :  {self.cv_total:>15.2%}")
        print(f"  ±1 SE range :  [{self.cl.total_ibnr - self.se_total:>12,.0f}"
              f",  {self.cl.total_ibnr + self.se_total:>12,.0f}]")
        print("=" * W)

        df = self.reserve_summary()
        fmt = {
            "IBNR":        "{:>12,.0f}".format,
            "SE":          "{:>12,.0f}".format,
            "CV":          lambda x: f"{x:>10.2%}" if not np.isnan(x) else f"{'—':>10}",
            "IBNR - 1 SE": "{:>14,.0f}".format,
            "IBNR + 1 SE": "{:>14,.0f}".format,
        }
        print(df.to_string(formatters=fmt))

        print("=" * W)
        print("\nVariance parameters (σ²_k):  * = extrapolated")
        print(self.sigma2_summary().to_string(
            float_format="{:.4f}".format,
            formatters={"n pairs": "{:>7}".format}
        ))

    def __repr__(self) -> str:
        return (
            f"MackModel("
            f"total_ibnr={self.cl.total_ibnr:,.0f}, "
            f"se_total={self.se_total:,.0f}, "
            f"cv_total={self.cv_total:.2%})"
        )
