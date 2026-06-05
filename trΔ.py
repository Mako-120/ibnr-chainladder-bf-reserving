"""
===========
Core data structure for actuarial loss development triangles.

Supports both cumulative and incremental triangles. Missing values in the
lower-right corner (future, unobserved cells) must be represented as np.nan.
"""

import numpy as np
import pandas as pd

class Triangle:
    """
    A loss development triangle used in non-life insurance reserving.

    Parameters
    ----------
    data : np.ndarray or pd.DataFrame
        2-D array of shape (n_accident_years, n_development_periods).
        Use np.nan for unobserved future cells.
    kind : {'cumulative', 'incremental'}
        Whether the input data represents cumulative or incremental losses.
        Defaults to 'cumulative'.
    accident_years : list, optional
        Row labels (e.g. [1981, 1982, …, 1990]).
        Defaults to [1, 2, …, n_accident_years].
    development_periods : list, optional
        Column labels (e.g. [12, 24, …, 120] for months, or [1, 2, …, 10]).
        Defaults to [1, 2, …, n_development_periods].

    Attributes
    ----------
    accident_years : list
    development_periods : list
    n_accident_years : int
    n_development_periods : int

    """

    def __init__(
        self,
        data: np.ndarray | pd.DataFrame,
        kind: str = "cumulative",
        accident_years: list | None = None,
        development_periods: list | None = None,
    ) -> None:
        if kind not in ("cumulative", "incremental"):
            raise ValueError("kind must be 'cumulative' or 'incremental'")

        if isinstance(data, pd.DataFrame):
            accident_years = accident_years or list(data.index)
            development_periods = development_periods or list(data.columns)
            data = data.to_numpy(dtype=float)
        else:
            data = np.array(data, dtype=float)

        if data.ndim != 2:
            raise ValueError("data must be a 2-D array.")

        self._n_ay, self._n_dp = data.shape

        self.accident_years: list = (
            list(accident_years) if accident_years is not None
            else list(range(1, self._n_ay + 1))
        )
        self.development_periods: list = (
            list(development_periods) if development_periods is not None
            else list(range(1, self._n_dp + 1))
        )

        if len(self.accident_years) != self._n_ay:
            raise ValueError("Length of accident_years must match number of rows.")
        if len(self.development_periods) != self._n_dp:
            raise ValueError("Length of development_periods must match number of columns.")

        if kind == "cumulative":
            self._cumulative = data.copy()
            self._incremental = self._cum_to_inc(data)
        else:
            self._incremental = data.copy()
            self._cumulative = self._inc_to_cum(data)

        self._validate()

    @staticmethod
    def _cum_to_inc(cum: np.ndarray) -> np.ndarray:
        """Convert a cumulative triangle to incremental (row-wise differences)."""
        inc = np.full_like(cum, np.nan)
        inc[:, 0] = cum[:, 0]
        for j in range(1, cum.shape[1]):
            mask = ~np.isnan(cum[:, j]) & ~np.isnan(cum[:, j - 1])
            inc[mask, j] = cum[mask, j] - cum[mask, j - 1]
        return inc

    @staticmethod
    def _inc_to_cum(inc: np.ndarray) -> np.ndarray:
        """Convert an incremental triangle to cumulative (row-wise cumsum)."""
        cum = np.full_like(inc, np.nan)
        cum[:, 0] = inc[:, 0]
        for j in range(1, inc.shape[1]):
            mask = ~np.isnan(inc[:, j]) & ~np.isnan(cum[:, j - 1])
            cum[mask, j] = cum[mask, j - 1] + inc[mask, j]
        return cum

    def _validate(self) -> None:
        """
        Ensure the triangle has a valid upper-left data block:
        no NaN values may appear before the last observed cell in any row.
        """
        for i in range(self._n_ay):
            observed = np.where(~np.isnan(self._cumulative[i]))[0]
            if len(observed) == 0:
                raise ValueError(
                    f"Row {i} (accident year {self.accident_years[i]}) "
                    "contains no observed data."
                )
            last = observed[-1]
            if np.any(np.isnan(self._cumulative[i, : last + 1])):
                raise ValueError(
                    f"Row {i} (accident year {self.accident_years[i]}): "
                    "NaN found before the last observed cell. "
                    "The observed block must be contiguous from the left."
                )
                
    @property
    def cumulative(self) -> np.ndarray:
        """Cumulative loss triangle as a numpy array (n_ay × n_dp)."""
        return self._cumulative.copy()

    @property
    def incremental(self) -> np.ndarray:
        """Incremental loss triangle as a numpy array (n_ay × n_dp)."""
        return self._incremental.copy()

    @property
    def n_accident_years(self) -> int:
        """Number of accident years (rows)."""
        return self._n_ay

    @property
    def n_development_periods(self) -> int:
        """Number of development periods (columns)."""
        return self._n_dp

    @property
    def latest_diagonal(self) -> np.ndarray:
        """
        The most recent observed cumulative value for each accident year.

        Returns
        -------
        np.ndarray of shape (n_ay,)
            latest_diagonal[i] = C[i, age_of_latest[i]]
        """
        diag = np.full(self._n_ay, np.nan)
        for i in range(self._n_ay):
            observed = np.where(~np.isnan(self._cumulative[i]))[0]
            if len(observed) > 0:
                diag[i] = self._cumulative[i, observed[-1]]
        return diag

    @property
    def age_of_latest(self) -> np.ndarray:
        """
        0-based column index of the latest observed value per accident year.

        Returns
        -------
        np.ndarray of shape (n_ay,) with dtype int
            e.g. for a 10×10 triangle: [9, 8, 7, …, 1, 0]
        """
        ages = np.full(self._n_ay, -1, dtype=int)
        for i in range(self._n_ay):
            observed = np.where(~np.isnan(self._cumulative[i]))[0]
            if len(observed) > 0:
                ages[i] = observed[-1]
        return ages

    @property
    def is_square(self) -> bool:
        """True if the triangle has equal numbers of AYs and development periods."""
        return self._n_ay == self._n_dp


    def age_to_age_factors(self) -> np.ndarray:
        """
        Volume-weighted (chain-ladder) age-to-age development factors.

        For each development period k the factor is defined as:

            f_k = Σ_i C[i, k+1]  /  Σ_i C[i, k]

        where the sums run over all accident years i for which *both*
        C[i, k] and C[i, k+1] are observed (not NaN).

        Returns
        -------
        np.ndarray of shape (n_dp - 1,)
            f[0]  →  factor from period 0 to period 1
            f[-1] →  factor from the second-to-last to the last period
        """
        C = self._cumulative
        factors = np.full(self._n_dp - 1, np.nan)

        for k in range(self._n_dp - 1):
            mask = ~np.isnan(C[:, k]) & ~np.isnan(C[:, k + 1])
            if mask.sum() > 0:
                factors[k] = C[mask, k + 1].sum() / C[mask, k].sum()

        return factors

    def simple_average_factors(self, last_n: int | None = None) -> np.ndarray:
        """
        Simple (unweighted) average of individual age-to-age factors per column.

        Parameters
        ----------
        last_n : int, optional
            If given, average only the last `last_n` available factors per column.
            Useful for down-weighting older, less relevant development experience.

        Returns
        -------
        np.ndarray of shape (n_dp - 1,)
        """
        matrix = self.age_to_age_matrix().to_numpy()
        factors = np.full(self._n_dp - 1, np.nan)

        for k in range(self._n_dp - 1):
            col = matrix[:, k]
            col = col[~np.isnan(col)]
            if last_n is not None:
                col = col[-last_n:]
            if len(col) > 0:
                factors[k] = col.mean()

        return factors

    def cdf_to_ultimate(self, tail: float = 1.0) -> np.ndarray:
        """
        Cumulative development factors (CDF) to ultimate for each development period.

        Computed as the product of age-to-age factors from that period onward,
        times the optional tail factor beyond the last observed period.

        Parameters
        ----------
        tail : float
            Factor beyond the last development period (default 1.0 = fully developed).

        Returns
        -------
        np.ndarray of shape (n_dp,)
            cdf[k] is the factor that takes cumulative losses at period k to ultimate.
            cdf[-1] == tail  (the last period itself needs only the tail).

        Examples
        --------
        If age-to-age factors are [f0, f1, f2] and tail=1.0:
            cdf = [f0*f1*f2*tail, f1*f2*tail, f2*tail, tail]
        """
        f = self.age_to_age_factors()
        cdf = np.full(self._n_dp, np.nan)
        cdf[-1] = tail

        for k in range(self._n_dp - 2, -1, -1):
            if not np.isnan(f[k]) and not np.isnan(cdf[k + 1]):
                cdf[k] = f[k] * cdf[k + 1]

        return cdf

    def percent_developed(self, tail: float = 1.0) -> np.ndarray:
        """
        Fraction of ultimate losses already emerged at each development period.

        Defined as 1 / CDF(k), i.e. the reciprocal of the CDF to ultimate.

        Parameters
        ----------
        tail : float
            Tail factor (default 1.0).

        Returns
        -------
        np.ndarray of shape (n_dp,)
        """
        cdf = self.cdf_to_ultimate(tail=tail)
        return 1.0 / cdf

    def age_to_age_matrix(self) -> pd.DataFrame:
        """
        Individual age-to-age factors for every (accident year, development period) pair.

        Each cell [i, k] = C[i, k+1] / C[i, k]. NaN where either value is missing.
        Useful for diagnostics: spotting outliers and testing the stability of
        the link-ratio assumption across accident years.

        Returns
        -------
        pd.DataFrame of shape (n_ay, n_dp - 1)
            Columns labelled as "period_k → period_{k+1}".
        """
        C = self._cumulative
        n_cols = self._n_dp - 1
        matrix = np.full((self._n_ay, n_cols), np.nan)

        for i in range(self._n_ay):
            for k in range(n_cols):
                if not np.isnan(C[i, k]) and not np.isnan(C[i, k + 1]):
                    matrix[i, k] = C[i, k + 1] / C[i, k]

        col_labels = [
            f"{self.development_periods[k]}→{self.development_periods[k + 1]}"
            for k in range(n_cols)
        ]
        return pd.DataFrame(matrix, index=self.accident_years, columns=col_labels)

    def factor_summary(self, last_n_options: tuple = (3, 5)) -> pd.DataFrame:
        """
        Actuarial factor selection table — the standard summary shown in reserve reports.

        Rows contain alternative averages of the individual link ratios:
        - Volume-weighted average (all years)
        - Simple average (all years)
        - Simple average (last N years) for each N in `last_n_options`

        Parameters
        ----------
        last_n_options : tuple of int
            Which "last N years" simple averages to include (default: 3 and 5).

        Returns
        -------
        pd.DataFrame
            Index: descriptive labels; Columns: development period transitions.
        """
        col_labels = [
            f"{self.development_periods[k]}→{self.development_periods[k + 1]}"
            for k in range(self._n_dp - 1)
        ]

        rows: dict[str, np.ndarray] = {}
        rows["Volume-weighted (all)"] = self.age_to_age_factors()
        rows["Simple average (all)"] = self.simple_average_factors()
        for n in last_n_options:
            rows[f"Simple average (last {n})"] = self.simple_average_factors(last_n=n)

        return pd.DataFrame(rows, index=col_labels).T

    def to_dataframe(self, kind: str = "cumulative") -> pd.DataFrame:
        """
        Return the triangle as a labelled pandas DataFrame.

        Parameters
        ----------
        kind : {'cumulative', 'incremental'}

        Returns
        -------
        pd.DataFrame with accident_years as index, development_periods as columns.
        """
        if kind == "cumulative":
            data = self._cumulative
        elif kind == "incremental":
            data = self._incremental
        else:
            raise ValueError("kind must be 'cumulative' or 'incremental'")

        return pd.DataFrame(
            data,
            index=self.accident_years,
            columns=self.development_periods,
        )

    def summary(self) -> None:
        """Print a human-readable summary: triangle dimensions, latest diagonal, CDFs."""
        cdf = self.cdf_to_ultimate()
        pct = self.percent_developed()
        diag = self.latest_diagonal

        print("=" * 60)
        print(f"Triangle summary")
        print(f"  Accident years      : {self.accident_years[0]} – {self.accident_years[-1]}")
        print(f"  Development periods : {self.development_periods[0]} – {self.development_periods[-1]}")
        print(f"  Shape               : {self._n_ay} × {self._n_dp}")
        print()

        print("Latest diagonal (cumulative):")
        for i, (ay, val) in enumerate(zip(self.accident_years, diag)):
            age_label = self.development_periods[self.age_of_latest[i]]
            print(f"  AY {ay}  →  {val:>12,.0f}  (@ dev period {age_label})")
        print()

        print("CDF to ultimate & % developed:")
        for k, dp in enumerate(self.development_periods):
            if not np.isnan(cdf[k]):
                print(f"  Period {dp:>4}  CDF = {cdf[k]:.4f}   % developed = {pct[k]:.2%}")
        print("=" * 60)

    def __repr__(self) -> str:
        df = self.to_dataframe("cumulative")
        header = (
            f"Triangle  [{self._n_ay} accident years × "
            f"{self._n_dp} development periods]\n"
        )
        body = df.to_string(
            float_format="{:,.0f}".format,
            na_rep="—",
        )
        return header + "\n" + body

    def __str__(self) -> str:
        return self.__repr__()