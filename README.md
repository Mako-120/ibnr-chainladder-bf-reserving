# Insurance Loss Reserving — Chain Ladder, Bornhuetter-Ferguson, Mack Model
Pure-Python implementation of three foundational actuarial reserving methods, with distribution-free uncertainty quantification and Bayesian credibility blending, validated against `chainladder-python` to floating-point precision.

---

## Overview

This project implements the three workhorses of non-life (P&C) insurance loss reserving from scratch, without relying on actuarial libraries. The goal is to expose the mathematical machinery directly and verify it against a reference implementation.

Loss reserving is the problem of estimating **IBNR** (*Incurred But Not Reported*) — losses that have already occurred but are not yet fully settled. The input is a **run-off triangle**: a matrix where rows are accident years (AY) and columns are development periods. Only the upper-left portion is observed at any given valuation date; the lower-right must be projected.

Three methods are implemented in increasing sophistication:

1. **Chain Ladder** — projects ultimates using volume-weighted development factors
2. **Bornhuetter-Ferguson** — blends Chain Ladder CDFs with a premium-based a priori loss estimate (credibility)
3. **Mack Model** — attaches distribution-free standard errors to Chain Ladder reserves

A suite of 8 Matplotlib visualizations is provided via a separate `visualizations.py` module.

---

## Methods

### Chain Ladder (`cl.py`)

The classical development method. Volume-weighted age-to-age factors are estimated from all accident years that share a given transition, then compounded into CDFs to project each AY to ultimate.

**Age-to-age factors (volume-weighted):**
```
f_k = Σ_i C[i, k+1] / Σ_i C[i, k]       (sum over AYs where both periods observed)
```

**CDF to ultimate at development period j (with optional tail factor τ):**
```
F_j = f_j · f_{j+1} · … · f_{n-2} · τ
```

**Projected ultimate and IBNR for accident year i (latest at column j):**
```
Û_i    = C[i, j] · F_j
IBNR_i = Û_i - C[i, j]
```

The projected triangle is filled as `C[i, k] = C[i, j] · F_j / F_k` for all future periods `k > j`.

---

### Bornhuetter-Ferguson (`bornhuetter_ferguson.py`)

BF treats the Chain Ladder CDF as a credibility weight between the observed data and an *a priori* loss estimate derived from earned premium and an assumed Expected Loss Ratio (ELR = 65% for PP auto). This makes it far more stable for young accident years with sparse data.

**A priori ultimate:**
```
μ_i = Premium_i × ELR
```

**Fraction of losses not yet reported at the current development period j:**
```
q_i = 1 - 1 / F_j
```

**BF IBNR and ultimate:**
```
IBNR_i^BF = μ_i · q_i
Û_i^BF    = C[i, j] + IBNR_i^BF
```

**Credibility spectrum:**

| Maturity of AY | F_j | q_i | Weight on prior μ_i |
|---|---|---|---|
| Fully mature | ≈ 1.0 | ≈ 0% | None — relies on observed data |
| Young / immature | >> 1.0 | ≈ 100% | Full — relies entirely on a priori |

Unlike the RAA benchmark (where premium data is unavailable), Hastings provides genuine net earned premium per accident year from the CAS Schedule P database, so BF uses a fully independent prior.

---

### Mack Model (`mack_model.py`)

Mack (1993) derives closed-form mean squared error expressions for Chain Ladder reserves without assuming any parametric loss distribution. The model rests on three assumptions:

```
(M1)  E[C_{i,k+1} | C_{i,1}, …, C_{i,k}] = C_{i,k} · f_k           (proportional mean)
(M2)  Var[C_{i,k+1} | C_{i,1}, …, C_{i,k}] = C_{i,k} · σ²_k        (proportional variance)
(M3)  Accident years are mutually independent.
```

**Variance parameter estimation:**
```
σ²_k = 1/(n_k - 1) · Σ_i C_{i,k} · (C_{i,k+1}/C_{i,k} - f_k)²
```
When only one AY contributes to a transition (`n_k = 1`), σ²_k is extrapolated from the two preceding estimates (Mack 1993, formula 3.6).

**MSE of reserve for a single accident year i (latest at column j_i):**
```
mse(R_i) = Û²_i · Σ_{k=j_i}^{n-2} [ σ²_k / f²_k · (1/Û_{i,k} + 1/S_k) ]
```

**MSE of total reserve — includes cross-AY covariance from shared factor estimation:**
```
mse(R_total) = Σ_i mse(R_i)
             + 2 · Σ_{i<l} Û_i · Û_l · Σ_{k=max(j_i, j_l)}^{n-2} [ σ²_k / (f²_k · S_k) ]
```

where `S_k = Σ_i C_{i,k}` is the volume-weighted denominator at period `k`, and `Û_{i,k}` are projected cumulative values for future development periods.

---

## Data

**Source:** [CAS Loss Reserve Database — NAIC Schedule P](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p)  
**Line:** Private Passenger Auto Liability  
**Company:** Hastings Mut Ins Co (selected from 143 single entities by total net earned premium)

| Property | Value |
|---|---|
| Accident years | 1998 – 2007 (10 rows) |
| Development periods | 1 – 10 (10 columns) |
| Observed cells | 55 (upper-left triangle, data as of year-end 2007) |
| Missing cells | 45 (lower-right — to be projected) |
| Losses | Cumulative paid losses (USD thousands) |
| Premiums | Net earned premium per AY (USD thousands) |
| ELR | 65% — typical for PP auto liability |

**Run-off triangle (cumulative paid losses, USD thousands):**

```
        1      2      3      4      5      6      7      8      9     10
1998 6,537 12,526 15,885 17,126 17,671 17,892 17,994 18,031 18,032 18,035
1999 7,939 14,738 18,348 20,141 20,931 21,536 21,527 21,596 21,637      —
2000 6,892 14,774 18,065 20,570 21,562 21,985 22,227 22,446      —      —
2001 7,565 13,686 17,532 19,289 20,279 20,375 20,555      —      —      —
2002 8,357 15,484 20,491 23,549 24,253 24,607      —      —      —      —
2003 7,648 14,279 18,018 20,187 21,168      —      —      —      —      —
2004 7,500 12,567 15,450 16,469      —      —      —      —      —      —
2005 7,058 12,408 15,740      —      —      —      —      —      —      —
2006 6,086 11,725      —      —      —      —      —      —      —      —
2007 8,685      —      —      —      —      —      —      —      —      —
```

---

## Results

### Chain Ladder

Volume-weighted age-to-age factors taper from 1.863 (periods 1→2) to 1.000 (9→10), reflecting rapid early development typical of PP auto liability:

| Transition | f_k |
|---|---|
| 1→2 | 1.863118 |
| 2→3 | 1.263140 |
| 3→4 | 1.109396 |
| 4→5 | 1.041386 |
| 5→6 | 1.016228 |
| 6→7 | 1.006297 |
| 7→8 | 1.005263 |
| 8→9 | 1.001060 |
| 9→10 | 1.000166 |

| Accident Year | Latest | Ultimate | IBNR | % Developed |
|---|---|---|---|---|
| 1998 | 18,035 | 18,035 | 0 | 100.00% |
| 1999 | 21,637 | 21,641 | 4 | 99.98% |
| 2000 | 22,446 | 22,474 | 28 | 99.88% |
| 2001 | 20,555 | 20,689 | 134 | 99.35% |
| 2002 | 24,607 | 24,923 | 316 | 98.73% |
| 2003 | 21,168 | 21,788 | 620 | 97.16% |
| 2004 | 16,469 | 17,653 | 1,184 | 93.30% |
| 2005 | 15,740 | 18,717 | 2,977 | 84.10% |
| 2006 | 11,725 | 17,611 | 5,886 | 66.58% |
| 2007 | 8,685 | 24,305 | 15,620 | 35.73% |
| **Total** | **181,067** | **207,833** | **26,766** | — |

---

### Bornhuetter-Ferguson — ELR = 65%

BF uses genuine net earned premium from CAS Schedule P. The key divergence from CL occurs for young accident years: AY 2007 (64.3% unreported) draws heavily on the a priori and produces BF IBNR of 12,382 vs. CL IBNR of 15,620 — a 21% reduction reflecting the stabilising effect of the prior when data is sparse.

| Accident Year | Premium | A Priori Ult. | % Unreported | BF IBNR | CL IBNR | Difference |
|---|---|---|---|---|---|---|
| 1998 | 33,439 | 21,735 | 0.00% | 0 | 0 | 0 |
| 1999 | 31,786 | 20,661 | 0.02% | 3 | 4 | −0 |
| 2000 | 30,899 | 20,084 | 0.12% | 25 | 28 | −3 |
| 2001 | 32,124 | 20,881 | 0.65% | 135 | 134 | +1 |
| 2002 | 35,245 | 22,909 | 1.27% | 290 | 316 | −26 |
| 2003 | 36,311 | 23,602 | 2.84% | 671 | 620 | +52 |
| 2004 | 35,852 | 23,304 | 6.70% | 1,562 | 1,184 | +379 |
| 2005 | 32,772 | 21,302 | 15.90% | 3,388 | 2,977 | +411 |
| 2006 | 28,315 | 18,405 | 33.42% | 6,152 | 5,886 | +265 |
| 2007 | 29,641 | 19,267 | 64.27% | 12,382 | 15,620 | −3,238 |
| **Total** | **326,384** | **212,150** | — | **24,608** | **26,766** | **−2,158** |

The overall BF reserve is 8% lower than CL, driven almost entirely by AY 2007. For mature years (1998–2003), BF and CL are virtually identical, as expected from the credibility mechanics.

---

### Mack Model — Reserve Uncertainty

The total CL reserve of 26,766 carries a standard error of 2,378, giving a coefficient of variation of 8.88% — low relative to many long-tail lines, consistent with PP auto's relatively fast development pattern.

| Accident Year | IBNR | SE | CV | IBNR − 1 SE | IBNR + 1 SE |
|---|---|---|---|---|---|
| 1998 | 0 | 0 | — | 0 | 0 |
| 1999 | 4 | 12 | 331.6% | −8 | 16 |
| 2000 | 28 | 36 | 132.2% | −9 | 64 |
| 2001 | 134 | 107 | 80.0% | 27 | 240 |
| 2002 | 316 | 178 | 56.4% | 138 | 494 |
| 2003 | 620 | 264 | 42.7% | 355 | 884 |
| 2004 | 1,184 | 298 | 25.2% | 885 | 1,482 |
| 2005 | 2,977 | 656 | 22.1% | 2,320 | 3,633 |
| 2006 | 5,886 | 822 | 14.0% | 5,064 | 6,709 |
| 2007 | 15,620 | 1,899 | 12.2% | 13,720 | 17,519 |
| **Total** | **26,766** | **2,378** | **8.88%** | **24,389** | **29,144** |

Estimated variance parameters σ²_k (asterisk = extrapolated from preceding periods):

| Transition | n pairs | σ² | σ |
|---|---|---|---|
| 1→2 | 9 | 118.7973 | 10.8994 |
| 2→3 | 8 | 14.9298 | 3.8639 |
| 3→4 | 7 | 16.4739 | 4.0588 |
| 4→5 | 6 | 1.7373 | 1.3181 |
| 5→6 | 5 | 1.6499 | 1.2845 |
| 6→7 | 4 | 0.5321 | 0.7295 |
| 7→8 | 3 | 0.3722 | 0.6101 |
| 8→9 | 2 | 0.0334 | 0.1827 |
| 9→10 * | 1 | 0.0030 | 0.0547 |

σ²_k decreases monotonically toward ultimate, confirming that later-period development is both smaller and more predictable.

---

### Validation

All development factors and per-AY IBNR values match `chainladder-python` to floating-point precision (maximum absolute difference = 0.00e+00 across all nine factors and ten accident years).

---

## Visualizations

`visualizations.py` provides a `ReservingPlots` class generating 8 Matplotlib charts:

| # | Chart | What it shows |
|---|---|---|
| 1 | Triangle heatmap | shape and scale of the run-off triangle |
| 2 | Factor matrix | individual AY factors — stability and outliers |
| 3 | Development curves | observed vs Chain Ladder projected per AY |
| 4 | % Developed | maturity profile of each accident year |
| 5 | CL vs BF IBNR | where and why the two methods diverge |
| 6 | A priori vs CL ultimate | how the prior adjusts the CL projection |
| 7 | Mack uncertainty | IBNR with ±1 SE and ±2 SE intervals |
| 8 | Mack CV | relative uncertainty per accident year |
