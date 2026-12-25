"""
53_rev3_friedman_permutation.py - revision 3: omnibus test across cohorts.

The cohort x configuration table of coverage-aware macro F1 (investigator
labels, broad-6, all twelve configurations) is tested with the Friedman
statistic. Besides the chi-square approximation, the p-value is obtained by a
within-cohort rank permutation test: under the null hypothesis the ranks of
the configurations are exchangeable within each cohort, so the ranks are
permuted independently within every cohort (Monte Carlo, R = 100,000,
seed 42) and the Friedman statistic is recomputed. With three cohorts the
chi-square approximation is not reliable; the permutation p-value is the one
to report.

Two tables are tested:
  primary   GSE125449 HCC cells only (52_rev3_histology_split.py), GSE149614, GSE156625
  mixed     GSE125449 all cells (HCC + iCCA), GSE149614, GSE156625 (as in revision 2)

Outputs (expected_results_rev3/):
  rev3_friedman.csv            statistic, chi-square p, permutation p, mean ranks, mean macro F1
  rev3_friedman_input_<name>.csv
  rev3_summary_published.csv   per configuration: macro F1 per cohort, mean, min coverage
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = 100_000
SEED = 42


def friedman_stat(ranks: np.ndarray) -> float:
    """Friedman chi-square from an (n blocks x k treatments) rank matrix (no tie correction)."""
    n, k = ranks.shape
    rj = ranks.sum(axis=0)
    return 12.0 / (n * k * (k + 1)) * (rj ** 2).sum() - 3.0 * n * (k + 1)


def friedman_stat_batch(ranks: np.ndarray) -> np.ndarray:
    """Same for a stack (R x n x k)."""
    _, n, k = ranks.shape
    rj = ranks.sum(axis=1)
    return 12.0 / (n * k * (k + 1)) * (rj ** 2).sum(axis=1) - 3.0 * n * (k + 1)


def perm_test(mat: pd.DataFrame, seed: int) -> tuple[float, float, float]:
    # rank 1 = best; average ranks for ties, as in scipy's friedmanchisquare
    ranks = np.vstack([rankdata(-row) for row in mat.to_numpy()])
    obs = friedman_stat(ranks)
    rng = np.random.default_rng(seed)
    n, k = ranks.shape
    exceed, done, batch = 0, 0, 10_000
    while done < R:
        b = min(batch, R - done)
        perm = np.stack([rng.permuted(np.broadcast_to(ranks[i], (b, k)), axis=1) for i in range(n)], axis=1)
        exceed += int((friedman_stat_batch(perm) >= obs - 1e-9).sum())
        done += b
    chi2, p_chi2 = friedmanchisquare(*[mat[c].to_numpy() for c in mat.columns])
    return chi2, p_chi2, (exceed + 1) / (R + 1), obs


def main():
    out = os.path.join(ROOT, "expected_results_rev3")
    r2 = pd.read_csv(os.path.join(ROOT, "expected_results_rev2", "rev2_scores.csv"))
    r3 = pd.read_csv(os.path.join(out, "rev3_GSE125449_histology_scores.csv"))
    pub = r2[(r2.GT == "published") & (r2.Vocab == "broad6") & (r2.ToolSet == "all")]
    h = r3[(r3.Vocab == "broad6") & (r3.ToolSet == "all")]
    tools = list(pub[pub.Dataset == "GSE149614"].Tool)
    assert len(tools) == 12

    def table(sub125449: str) -> pd.DataFrame:
        a = h[h.Subset == sub125449].assign(Dataset=f"GSE125449_{sub125449}")
        t = pd.concat([a, pub[pub.Dataset.isin(["GSE149614", "GSE156625"])]])
        return t

    rows, summ = [], []
    for name, sub in [("primary_HCConly", "HCC"), ("mixed_GSE125449", "all")]:
        t = table(sub)
        mat = t.pivot(index="Dataset", columns="Tool", values="MacroF1")[tools]
        assert mat.shape == (3, 12) and not mat.isna().any().any()
        mat.to_csv(os.path.join(out, f"rev3_friedman_input_{name}.csv"))
        chi2, p_chi2, p_perm, obs = perm_test(mat, SEED)
        assert abs(chi2 - obs) < 1e-6 or mat.apply(lambda r: r.duplicated().any(), axis=1).any()
        ranks = mat.rank(axis=1, ascending=False).mean().sort_values()
        rows.append({"Analysis": name, "cohorts": "|".join(mat.index), "n_cohorts": 3, "k_configs": 12,
                     "chi2": chi2, "p_chi2_approx": p_chi2, "p_within_cohort_rank_permutation": p_perm,
                     "R": R, "seed": SEED,
                     "mean_rank": "|".join(f"{k}:{v:.2f}" for k, v in ranks.items())})
        cov = t.pivot(index="Dataset", columns="Tool", values="Coverage")[tools]
        for tl in tools:
            summ.append({"Analysis": name, "Tool": tl,
                         **{f"MacroF1_{d}": mat.loc[d, tl] for d in mat.index},
                         "MacroF1_mean": mat[tl].mean(), "Coverage_min": cov[tl].min(),
                         "MeanRank": ranks[tl]})
    fr = pd.DataFrame(rows)
    fr.to_csv(os.path.join(out, "rev3_friedman.csv"), index=False)
    sm = pd.DataFrame(summ).sort_values(["Analysis", "MacroF1_mean"], ascending=[False, False])
    sm.to_csv(os.path.join(out, "rev3_summary_published.csv"), index=False)
    pd.set_option("display.width", 220)
    print(fr.drop(columns=["mean_rank"]).to_string())
    print(sm.round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
