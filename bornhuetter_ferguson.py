"""
bornhuetter_ferguson.py
=======================
Bornhuetter-Ferguson (BF) method for non-life insurance loss reserving.

Unlike Chain Ladder, which relies entirely on observed development patterns,
BF blends the observed data with an a priori (prior) estimate of ultimate losses.
This makes BF more stable for young accident years with little observed data.

Mathematics
-----------
A priori ultimate for accident year i:

    μ_i = Premium_i × ELR

Fraction of losses not yet reported at current development period j:

    q_i = 1 - 1 / F_j

where F_j is the CDF to ultimate at development period j (from Chain Ladder).

BF IBNR for accident year i:

    IBNR_i^BF = μ_i × q_i

BF ultimate:

    Û_i^BF = C_{i,j} + IBNR_i^BF

Interpretation
--------------
For a mature AY (large j, F_j ≈ 1.0):  q_i ≈ 0  → BF relies on observed data
For a young AY  (small j, F_j >> 1.0): q_i ≈ 1  → BF relies on the prior μ_i

This is Bayesian credibility: the less data you have, the more weight
goes to the prior belief encoded in Premium × ELR.

Reference
---------
Bornhuetter, R.L. and Ferguson, R.E. (1972). The actuary and IBNR.
Proceedings of the Casualty Actuarial Society, 59, 181–195.
"""

import numpy as np
import pandas as pd
from trΔ import Triangle
from cl import ChainLadder


class BornhuetterFerguson:
    """
    Bornhuetter-Ferguson reserving method.

    Parameters
    ----------
    triangle : Triangle
        A cumulative loss development triangle.
    premiums : array-like, shape (n_ay,)
        Earned premium for each accident year.
    elr : float
        Expected Loss Ratio — the a priori assumption of what fraction
        of premium will ultimately be paid as losses (e.g. 0.70 = 70%).
    tail : float
        Tail factor applied beyond the last development period.
        Default 1.0 (fully developed).

    Attributes
    ----------
    premiums : np.ndarray, shape (n_ay,)
    elr : float
    apriori_ultimate : np.ndarray, shape (n_ay,)
        A priori ultimate losses: Premium_i × ELR.
    pct_unreported : np.ndarray, shape (n_ay,)
        Fraction of losses not yet emerged: 1 - 1/CDF_j per AY.
    ibnr : np.ndarray, shape (n_ay,)
        BF IBNR reserve per accident year.
    ultimates : np.ndarray, shape (n_ay,)
        BF ultimate losses per accident year.
    total_ibnr : float
        Total BF IBNR reserve.

    """

    def __init__(
        self,
        triangle: Triangle,
        premiums: np.ndarray,
        elr: float,
        tail: float = 1.0,
    ) -> None:
        if not isinstance(triangle, Triangle):
            raise TypeError("triangle must be an instance of Triangle.")
        if elr <= 0 or elr > 1:
            raise ValueError("elr must be in (0, 1].")
        if tail < 1.0:
            raise ValueError("tail must be >= 1.0.")

        premiums = np.asarray(premiums, dtype=float)
        if premiums.shape != (triangle.n_accident_years,):
            raise ValueError(
                f"premiums must have shape ({triangle.n_accident_years},), "
                f"got {premiums.shape}."
            )
        if np.any(premiums <= 0):
            raise ValueError("All premiums must be positive.")

        self.triangle = triangle
        self.premiums = premiums
        self.elr = elr
        self.tail = tail

        # Chain Ladder is used only to obtain CDF to ultimate
        self._cl = ChainLadder(triangle, tail=tail)
        self.cdf: np.ndarray = self._cl.cdf

        # --- Core BF calculation ---
        self.apriori_ultimate: np.ndarray = premiums * elr
        self.pct_unreported: np.ndarray = self._percent_unreported()
        self.ibnr: np.ndarray = self.apriori_ultimate * self.pct_unreported
        self.ultimates: np.ndarray = triangle.latest_diagonal + self.ibnr
        self.total_ibnr: float = float(np.nansum(self.ibnr))

    # ----------------------------------------------------------------------- #
    # Private                                                                  #
    # ----------------------------------------------------------------------- #

    def _percent_unreported(self) -> np.ndarray:
        """
        Fraction of ultimate losses not yet emerged per accident year.

            q_i = 1 - 1 / F_j

        where F_j = CDF at the current development period of AY i.
        """
        ages = self.triangle.age_of_latest
        q = np.full(self.triangle.n_accident_years, np.nan)

        for i, j in enumerate(ages):
            if not np.isnan(self.cdf[j]):
                q[i] = 1.0 - 1.0 / self.cdf[j]

        return q

    # ----------------------------------------------------------------------- #
    # Alternative constructor                                                  #
    # ----------------------------------------------------------------------- #

    @classmethod
    def from_chain_ladder(
        cls,
        triangle: Triangle,
        elr: float,
        tail: float = 1.0,
    ) -> "BornhuetterFerguson":
        """
        Construct BF by deriving premiums from Chain Ladder ultimates.

        In practice you always have real premiums. For datasets without
        premiums, this method back-solves for the implied
        premiums given an assumed ELR:

            Premium_i = CL_Ultimate_i / ELR

        so that μ_i = Premium_i × ELR = CL_Ultimate_i.

        This is the standard approach in actuarial literature when
        demonstrating BF on triangles that lack premium data.

        Parameters
        ----------
        triangle : Triangle
        elr : float
            Expected Loss Ratio used to derive premiums from CL ultimates.
        tail : float

        Returns
        -------
        BornhuetterFerguson
        """
        cl = ChainLadder(triangle, tail=tail)
        premiums = cl.ultimates / elr
        return cls(triangle, premiums, elr, tail)

    # ----------------------------------------------------------------------- #
    # Results                                                                  #
    # ----------------------------------------------------------------------- #

    def reserve_summary(self, include_cl: bool = True) -> pd.DataFrame:
        """
        Per-accident-year reserve table.

        Columns
        -------
        Premium        : earned premium per AY
        A Priori Ult.  : μ_i = Premium × ELR
        % Unreported   : q_i = 1 - 1/F_j
        Latest         : most recent observed cumulative loss
        BF Ultimate    : Ĉ_i^BF = Latest + μ_i × q_i
        BF IBNR        : μ_i × q_i
        CL IBNR        : Chain Ladder IBNR (for comparison)

        Parameters
        ----------
        include_cl : bool
            Whether to add a CL IBNR column for comparison. Default True.

        Returns
        -------
        pd.DataFrame
        """
        latest = self.triangle.latest_diagonal

        df = pd.DataFrame(
            {
                "Premium":       self.premiums,
                "A Priori Ult.": self.apriori_ultimate,
                "% Unreported":  self.pct_unreported,
                "Latest":        latest,
                "BF Ultimate":   self.ultimates,
                "BF IBNR":       self.ibnr,
            },
            index=self.triangle.accident_years,
        )
        df.index.name = "Accident Year"

        if include_cl:
            df["CL IBNR"] = self._cl.ibnr

        # Total row
        total_data = {
            "Premium":       self.premiums.sum(),
            "A Priori Ult.": self.apriori_ultimate.sum(),
            "% Unreported":  np.nan,
            "Latest":        latest.sum(),
            "BF Ultimate":   self.ultimates.sum(),
            "BF IBNR":       self.total_ibnr,
        }
        if include_cl:
            total_data["CL IBNR"] = self._cl.total_ibnr

        total = pd.DataFrame(total_data, index=["Total"])
        total.index.name = "Accident Year"

        return pd.concat([df, total])

    # ----------------------------------------------------------------------- #
    # Display                                                                  #
    # ----------------------------------------------------------------------- #

    def summary(self) -> None:
        """Print a formatted BF reserving report."""
        W = 78

        print("=" * W)
        print("Bornhuetter-Ferguson — Loss Reserve Report")
        print(f"  ELR          :  {self.elr:.2%}")
        print(f"  Tail factor  :  {self.tail:.4f}")
        print(f"  Total BF IBNR:  {self.total_ibnr:>15,.0f}")
        print(f"  Total CL IBNR:  {self._cl.total_ibnr:>15,.0f}")
        print("=" * W)

        df = self.reserve_summary(include_cl=True)

        fmt = {
            "Premium":       "{:>12,.0f}".format,
            "A Priori Ult.": "{:>13,.0f}".format,
            "% Unreported":  lambda x: f"{x:>12.2%}" if not np.isnan(x) else f"{'—':>12}",
            "Latest":        "{:>10,.0f}".format,
            "BF Ultimate":   "{:>12,.0f}".format,
            "BF IBNR":       "{:>10,.0f}".format,
            "CL IBNR":       "{:>10,.0f}".format,
        }
        print(df.to_string(formatters=fmt))
        print("=" * W)

    def __repr__(self) -> str:
        return (
            f"BornhuetterFerguson("
            f"elr={self.elr:.2%}, "
            f"tail={self.tail}, "
            f"total_ibnr={self.total_ibnr:,.0f})"
        )
