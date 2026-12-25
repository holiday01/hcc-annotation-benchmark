"""
52_rev3_histology_split.py - revision 3: GSE125449 scored by histology.

GSE125449 (Ma et al. 2019) contains nine hepatocellular carcinoma (HCC) and ten
intrahepatic cholangiocarcinoma (iCCA) samples, one sample per patient. The
histology of each sample is read from the GEO series matrices
("cancer type:" characteristic) and written to
reference_rev3/GSE125449_sample_histology.tsv.

The per-cell predictions, label mapping and scoring are those of
31_rescore_common_cells.py (imported, unchanged): investigator labels,
coverage-aware macro F1 over the reference classes present, every
configuration scored on the same cells, patient-level and cell-level
bootstrap (B = 1000), label-permutation null. Only the evaluated cell set
changes: GSE125449 is scored on its HCC cells and, separately, on its iCCA
cells, in broad-6 and in the published seven classes.

Outputs (expected_results_rev3/):
  rev3_GSE125449_histology_scores.csv      one row per (subset, vocabulary, configuration)
  rev3_GSE125449_histology_pairwise.csv    paired bootstrap differences
  rev3_GSE125449_histology_cells.csv       cells per subset, sample and class

Usage: python 52_rev3_histology_split.py [--B 1000]
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("rs", os.path.join(HERE, "31_rescore_common_cells.py"))
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

GEO_DIR = os.path.join(ROOT, "reference_rev3", "geo")
SERIES = ["GSE125449-GPL18573_series_matrix.txt.gz", "GSE125449-GPL20301_series_matrix.txt.gz"]
HIST_CODE = {"Hepatocellular carcinoma": "HCC", "Intrahepatic cholangiocarcinoma": "iCCA"}


def read_histology() -> pd.DataFrame:
    rows = []
    for f in SERIES:
        fields = {}
        with gzip.open(os.path.join(GEO_DIR, f), "rt") as fh:
            for line in fh:
                if not line.startswith("!Sample_"):
                    continue
                key, *vals = line.rstrip("\n").split("\t")
                vals = [v.strip('"') for v in vals]
                if key == "!Sample_characteristics_ch1" and vals and vals[0].startswith("cancer type:"):
                    fields["cancer_type"] = [v.split(":", 1)[1].strip() for v in vals]
                elif key == "!Sample_characteristics_ch1" and vals and vals[0].startswith("cell number:"):
                    fields["geo_cell_number"] = [int(v.split(":", 1)[1]) for v in vals]
                elif key in ("!Sample_title", "!Sample_geo_accession", "!Sample_description"):
                    fields[key[len("!Sample_"):]] = vals
        df = pd.DataFrame(fields)
        df["platform"] = re.search(r"GPL\d+", f).group(0)
        rows.append(df)
    h = pd.concat(rows, ignore_index=True).rename(columns={"title": "sample", "geo_accession": "GSM"})
    h["histology"] = h["cancer_type"].map(HIST_CODE)
    assert h["histology"].notna().all(), h
    assert len(h) == 19 and h["sample"].is_unique
    return h[["sample", "GSM", "platform", "description", "cancer_type", "histology", "geo_cell_number"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(ROOT, "expected_results_rev3"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    hist = read_histology()
    hist.to_csv(os.path.join(ROOT, "reference_rev3", "GSE125449_sample_histology.tsv"), sep="\t", index=False)
    print(hist.groupby("histology").size().to_string())
    s2h = dict(zip(hist["sample"], hist["histology"]))

    ds = "GSE125449"
    all_rows, all_pairs, cell_rows, conf_rows = [], [], [], []
    for k, voc in enumerate(["broad6", "broad7"]):
        gt, samples = rs.load_gt_and_samples(ds, "published", voc, "canonical")
        raw_lab, not_run = rs.load_raw_tools(ds, voc, "rev2")
        assert not not_run
        vocab = rs.BROAD6 if voc == "broad6" else rs.BROAD7
        preds = {}
        for t in rs.TOOLS:
            if t not in raw_lab:
                continue
            p = rs.map_raw(t, raw_lab[t], voc).reindex(gt.index)
            assert p.notna().all(), t          # every configuration has a prediction for every cell
            p = p.astype(str)
            p[~p.isin(vocab)] = "Unknown"
            preds[t] = p
        assert len(preds) == 12, list(preds)
        smp = samples.reindex(gt.index)
        assert smp.notna().all() and set(smp.unique()) <= set(s2h)
        histo = smp.map(s2h)
        for sub in ["all", "HCC", "iCCA"]:
            keep = gt.index if sub == "all" else gt.index[(histo == sub).to_numpy()]
            g = gt.loc[keep]
            vc = pd.crosstab(smp.loc[keep], g)
            for s_, r in vc.iterrows():
                for c, n in r.items():
                    if n:
                        cell_rows.append({"Vocab": voc, "Subset": sub, "sample": s_,
                                          "histology": s2h[s_], "class": c, "n_cells": int(n)})
            for t in preds:                     # where each investigator class goes, per configuration
                ct = pd.crosstab(g, preds[t].loc[keep])
                for gc, r in ct.iterrows():
                    for pc, n in r.items():
                        if n:
                            conf_rows.append({"Vocab": voc, "Subset": sub, "Tool": t, "GT": gc,
                                              "Pred": pc, "n_cells": int(n)})
            rows, pairs = rs.evaluate(ds, "published", voc, "all", g, smp.loc[keep],
                                      {t: preds[t].loc[keep] for t in preds}, args.B, rs.SEED + 100 + k)
            for r in rows + pairs:
                r["Subset"] = sub
            all_rows += rows
            all_pairs += pairs
            print(f"\n=== {voc} | {sub} | N = {len(g)} | patients = {smp.loc[keep].nunique()}")
            for r in rows:
                print(f"  {r['Tool']:13s} cov={r['Coverage']:.3f} mF1={r['MacroF1']:.4f} "
                      f"CI_pat=({r['MacroF1_CI_sample_lo']:.3f}, {r['MacroF1_CI_sample_hi']:.3f})")

    cols_first = ["Subset"]
    sc = pd.DataFrame(all_rows)
    sc = sc[cols_first + [c for c in sc.columns if c not in cols_first]]
    sc.to_csv(os.path.join(args.out, "rev3_GSE125449_histology_scores.csv"), index=False)
    pw = pd.DataFrame(all_pairs)
    pw = pw[cols_first + [c for c in pw.columns if c not in cols_first]]
    pw.to_csv(os.path.join(args.out, "rev3_GSE125449_histology_pairwise.csv"), index=False)
    pd.DataFrame(cell_rows).to_csv(os.path.join(args.out, "rev3_GSE125449_histology_cells.csv"), index=False)
    pd.DataFrame(conf_rows).to_csv(os.path.join(args.out, "rev3_GSE125449_histology_confusion.csv"), index=False)
    print("\nwritten to", args.out)


if __name__ == "__main__":
    sys.exit(main())
