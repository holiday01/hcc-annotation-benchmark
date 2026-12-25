"""
58_reproduce_table4_frozen.py - reproduce Table 4 from the frozen release files only.

Inputs (all inside this repository / the Zenodo deposit; no AnnData objects, no tool
re-runs, no machine-specific paths):
  predictions_rev2/<GSE>_predictions_rev2.csv.gz   raw per-cell labels of the 12 configurations
  ground_truth/<GSE>_ground_truth.tsv               investigator labels (GSE125449, GSE149614)
  ground_truth/GSE156625_published_ground_truth.tsv investigator labels (GSE156625)
  ground_truth/GSE156625_enrichr_ground_truth.tsv   patient of each GSE156625 cell
  reference_rev3/GSE125449_sample_histology.tsv     GEO "cancer type" of each GSE125449 sample
  scripts/_canonical_broad.py                       label harmonisation rules

Computes, per cohort and configuration, coverage-aware macro F1 on the broad-6 classes
(abstentions and out-of-vocabulary labels count as errors), with the patient-level and
cell-level bootstrap of 31_rescore_common_cells.py (B = 1000, seed 42 + cohort index, same
draw order), so the output is expected to equal the "all" tool-set rows of
expected_results_rev3/primary_HCC/rev2_scores.csv to the printed precision.

Usage (Python >= 3.9 with numpy and pandas only):
  python scripts/58_reproduce_table4_frozen.py                    # GSE125449 HCC samples (primary)
  python scripts/58_reproduce_table4_frozen.py --gse125449 all    # all 19 GSE125449 samples
  python scripts/58_reproduce_table4_frozen.py --check expected_results_rev3/primary_HCC/rev2_scores.csv
Output: table4_reproduced.csv in --out (default: current directory).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("HCCBENCH_ROOT", os.path.dirname(HERE))
sys.path.insert(0, HERE)
import _canonical_broad as cb  # noqa: E402

BROAD6 = ["T/NK", "Myeloid", "Hepatocyte", "B", "Endothelial", "Fibroblast"]
BROAD7_TO_BROAD6 = {"T cell": "T/NK", "TAM": "Myeloid", "B cell": "B", "Malignant cell": "Hepatocyte",
                    "TEC": "Endothelial", "CAF": "Fibroblast", "HPC-like": "Hepatocyte", "Unknown": "Unknown"}
# Column of the frozen prediction file -> configuration name used in the scores tables.
COLS = {"CellTypist": "CellTypist", "SingleR_HPCA": "SingleR", "ScType": "ScType", "CellAssign": "CellAssign",
        "SignacX": "SignacX", "CyteType": "CyteType", "scGPT": "scGPT",
        "Seurat_label_transfer": "SeuratLT", "SingleR_liverref": "SingleRdisco", "scmap": "scmap",
        "scPred": "scPred", "SingleCellNet": "SingleCellNet"}
ORDER = ["CellTypist", "SingleR", "ScType", "CellAssign", "SignacX", "CyteType", "scGPT",
         "SeuratLT", "SingleRdisco", "scmap", "scPred", "SingleCellNet"]
COHORTS = ["GSE125449", "GSE149614", "GSE156625"]
SEED = 42


def _dedup(s):
    s = s.copy()
    s.index = s.index.astype(str)
    return s[~s.index.duplicated()]


def load_truth(ds, subset):
    gtd = os.path.join(ROOT, "ground_truth")
    fname = "GSE156625_published_ground_truth.tsv" if ds == "GSE156625" else f"{ds}_ground_truth.tsv"
    d = pd.read_csv(os.path.join(gtd, fname), sep="\t", index_col=0)
    d.index = d.index.astype(str)
    gt = d["celltype"].astype(str)
    if ds == "GSE125449":
        gt = gt[gt != "unclassified"].map(BROAD7_TO_BROAD6)
    if ds == "GSE156625":
        e = pd.read_csv(os.path.join(gtd, "GSE156625_enrichr_ground_truth.tsv"), sep="\t", index_col=0)
        e.index = e.index.astype(str)
        samples = e["patientno"].astype(str)
    else:
        samples = d["sample"].astype(str)
    if ds == "GSE125449" and subset != "all":
        h = pd.read_csv(os.path.join(ROOT, "reference_rev3", "GSE125449_sample_histology.tsv"), sep="\t")
        keep = set(h.loc[h["histology"] == subset, "sample"])
        assert keep, subset
        gt = gt[samples.reindex(gt.index).isin(keep).to_numpy()]
    if ds == "GSE149614":  # resampling unit = patient (all sites of a patient together)
        samples = samples.str.extract(r"^(HCC\d+)", expand=False).fillna(samples)
    gt = gt[gt.notna() & (gt != "Unknown")]
    return _dedup(gt), _dedup(samples)


def load_predictions(ds, gt_index):
    p = pd.read_csv(os.path.join(ROOT, "predictions_rev2", f"{ds}_predictions_rev2.csv.gz"), index_col=0)
    p.index = p.index.astype(str)
    out = {}
    for col, name in COLS.items():
        raw = p[col]
        if name == "scGPT":
            mapped = raw.astype(str)                 # scGPT already outputs broad-6 classes
        else:
            lut = {u: cb.broad6(u) for u in raw.dropna().unique()}
            mapped = raw.map(lut)
        s = mapped.reindex(gt_index).fillna("NotRun").astype(str)
        s[~s.isin(BROAD6 + ["NotRun"])] = "Unknown"
        if (s != "NotRun").any():
            out[name] = s
    return {t: out[t] for t in ORDER if t in out}


def _cm(yt, yp, K):
    return np.bincount(yt * (K + 1) + yp, minlength=K * (K + 1)).reshape(K, K + 1)


def _macro_f1(cm, present):
    K = cm.shape[0]
    tp = np.diag(cm[:, :K]).astype(float)
    pt, tt = cm[:, :K].sum(0).astype(float), cm.sum(1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pr = np.where(pt > 0, tp / pt, 0.0)
        rc = np.where(tt > 0, tp / tt, 0.0)
        f1 = np.where(pr + rc > 0, 2 * pr * rc / (pr + rc), 0.0)
    return f1[present].mean(), 1 - cm[:, K].sum() / cm.sum(), f1


def evaluate(ds, gt, samples, preds, B, seed):
    K = len(BROAD6)
    lab = {c: i for i, c in enumerate(BROAD6)}
    tools = list(preds)
    ran = np.logical_and.reduce([preds[t] != "NotRun" for t in tools])
    cells = gt.index[ran]
    yt = gt.loc[cells].map(lab).to_numpy(np.int64)
    present = np.bincount(yt, minlength=K) > 0
    enc = {t: preds[t].loc[cells].map(lambda v: lab.get(v, K)).to_numpy(np.int64) for t in tools}
    s_uni, s_codes = np.unique(samples.reindex(cells).fillna("NA").to_numpy(), return_inverse=True)
    n_s, N = len(s_uni), len(cells)
    rng = np.random.default_rng(seed)
    bc = {t: np.empty(B) for t in tools}
    for b in range(B):                                   # cell-level bootstrap (same draw order as 31)
        idx = rng.integers(0, N, N)
        ytb = yt[idx]
        pb = present & (np.bincount(ytb, minlength=K) > 0)
        for t in tools:
            bc[t][b] = _macro_f1(_cm(ytb, enc[t][idx], K), pb)[0]
    bs = {t: np.empty(B) for t in tools}
    psc = {}
    for t in tools:
        flat = s_codes * (K * (K + 1)) + yt * (K + 1) + enc[t]
        psc[t] = np.bincount(flat, minlength=n_s * K * (K + 1)).reshape(n_s, K, K + 1)
    for b in range(B):                                   # patient-level bootstrap
        sidx = rng.integers(0, n_s, n_s)
        for t in tools:
            cm = psc[t][sidx].sum(0)
            bs[t][b] = _macro_f1(cm, present & (cm.sum(1) > 0))[0]
    rows = []
    for t in tools:
        mf1, cov, f1 = _macro_f1(_cm(yt, enc[t], K), present)
        r = {"Dataset": ds, "Tool": t, "N_cells": N, "N_samples": n_s, "Coverage": cov, "MacroF1": mf1,
             "MacroF1_CI_sample_lo": np.quantile(bs[t], 0.025), "MacroF1_CI_sample_hi": np.quantile(bs[t], 0.975),
             "MacroF1_CI_cell_lo": np.quantile(bc[t], 0.025), "MacroF1_CI_cell_hi": np.quantile(bc[t], 0.975)}
        for c, v in zip(BROAD6, f1):
            r[f"F1_{c}"] = v if present[BROAD6.index(c)] else np.nan
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gse125449", choices=["HCC", "iCCA", "all"], default="HCC")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default=".")
    ap.add_argument("--check", default=None, help="rev2_scores.csv of 31_rescore_common_cells.py to compare with")
    a = ap.parse_args()
    rows = []
    for k, ds in enumerate(COHORTS):
        gt, samples = load_truth(ds, a.gse125449)
        rows += evaluate(ds, gt, samples, load_predictions(ds, gt.index), a.B, SEED + k)
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "table4_reproduced.csv"), index=False, float_format="%.6f")
    tab = res.pivot(index="Tool", columns="Dataset", values="MacroF1")[COHORTS]
    tab["Mean"] = tab.mean(axis=1)
    print(tab.sort_values("Mean", ascending=False).round(3).to_string())
    if a.check:
        ref = pd.read_csv(a.check)
        ref = ref[(ref.GT == "published") & (ref.Vocab == "broad6") & (ref.ToolSet == "all")]
        m = res.merge(ref, on=["Dataset", "Tool"], suffixes=("", "_ref"))
        assert len(m) == len(res), (len(m), len(res))
        cols = ["Coverage", "MacroF1", "MacroF1_CI_sample_lo", "MacroF1_CI_sample_hi",
                "MacroF1_CI_cell_lo", "MacroF1_CI_cell_hi"]
        dev = max(float((m[c] - m[c + "_ref"]).abs().max()) for c in cols)
        print(f"max |difference| vs {a.check}: {dev:.2e} over {len(m)} rows x {len(cols)} columns")
        assert dev < 1e-4, "reproduction differs from the reference scores"
        print("OK: identical to the reference scores to their stored precision")


if __name__ == "__main__":
    sys.exit(main())
