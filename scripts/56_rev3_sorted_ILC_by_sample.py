"""
56_rev3_sorted_ILC_by_sample.py - revision 3: flow-sorted ILC cohort (GSE162616) by sample.

The benchmark object (DISCO) contains four of the nine single-cell samples of
GSE162616, identified by their GEO accession in obs["sample"]; their GEO
title, tissue and treatment are read from the series matrix
(reference_rev3/geo/GSE162616_series_matrix.txt.gz). For every sample and
configuration the share of cells assigned to each broad-6 class (canonical
mapping, revision-2 predictions) is reported, so that compartment-specific
patterns and the variation of the B and myeloid calls between samples can be
seen. The design (FACS-sorted ILCs) fixes only the broad lineage (T/NK);
ILC subtypes are not evaluated.

Output: expected_results_rev3/rev3_GSE162616_sorted_ILC_by_sample.csv
"""
import gzip
import importlib.util
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("r31", os.path.join(HERE, "31_rescore_common_cells.py"))
r31 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r31)
DS = "GSE162616"


def geo_samples():
    rows = {}
    with gzip.open(os.path.join(ROOT, "reference_rev3", "geo", "GSE162616_series_matrix.txt.gz"), "rt") as fh:
        for line in fh:
            if not line.startswith("!Sample_"):
                continue
            key, *vals = line.rstrip("\n").split("\t")
            vals = [v.strip('"') for v in vals]
            if key == "!Sample_characteristics_ch1":
                for v in vals:
                    if ":" in v:
                        k = v.split(":", 1)[0].strip()
                        rows.setdefault(k, []).append(v.split(":", 1)[1].strip())
            elif key in ("!Sample_title", "!Sample_geo_accession"):
                rows[key[8:]] = vals
    n = len(rows["geo_accession"])
    return pd.DataFrame({"GSM": rows["geo_accession"], "title": rows["title"],
                         "tissue": rows["tissue"][:n]})


def main():
    import anndata as ad
    a = ad.read_h5ad(r31.H5AD_VAL.format(DS), backed="r")
    smp = pd.Series(a.obs["sample"].astype(str).values, index=a.obs_names.astype(str))
    smp = smp[~smp.index.duplicated()]
    geo = geo_samples().set_index("GSM")
    assert set(smp.unique()) <= set(geo.index), set(smp.unique()) - set(geo.index)
    cells = pd.read_csv(f"{r31.ev.ANNOT_DIR}/{DS}_CellTypist_pred.csv", index_col=0).index.astype(str)
    assert smp.reindex(cells).notna().all()
    raw, _ = r31.load_raw_tools(DS, "broad6", "rev2")
    rows = []
    for t in r31.TOOLS:
        if t not in raw:
            continue
        lab = r31.map_raw(t, raw[t], "broad6").reindex(cells).fillna("NotRun").astype(str)
        assert (lab != "NotRun").all(), t
        for g, idx in smp.reindex(cells).groupby(smp.reindex(cells)).groups.items():
            v = lab.loc[idx]
            r = {"Tool": t, "GSM": g, "GEO_title": geo.loc[g, "title"], "Tissue": geo.loc[g, "tissue"],
                 "N_cells": len(v)}
            for c in r31.BROAD6 + ["Unknown"]:
                r[f"pct_{c}"] = 100 * (v == c).mean()
            r["pct_non_immune"] = r["pct_Hepatocyte"] + r["pct_Endothelial"] + r["pct_Fibroblast"]
            rows.append(r)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "expected_results_rev3"), exist_ok=True)
    out.to_csv(os.path.join(ROOT, "expected_results_rev3", "rev3_GSE162616_sorted_ILC_by_sample.csv"), index=False)
    pd.set_option("display.width", 200)
    print(geo.loc[sorted(smp.unique())].assign(n=smp.value_counts()).to_string())
    print(out.pivot_table(index="Tool", columns="GSM", values="pct_T/NK").round(1).to_string())
    print(out.pivot_table(index="Tool", columns="GSM", values="pct_B").round(1).to_string())
    print(out.pivot_table(index="Tool", columns="GSM", values="pct_Myeloid").round(1).to_string())


if __name__ == "__main__":
    sys.exit(main())
