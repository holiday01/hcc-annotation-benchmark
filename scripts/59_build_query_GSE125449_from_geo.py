"""
59_build_query_GSE125449_from_geo.py - query input for a representative tool re-run, from GEO.

Builds the raw-count query of the 9,752 GSE125449 benchmark cells directly from the
files deposited on GEO by the original authors (download_data.sh layout):
  <geo-dir>/GSE125449/suppl/GSE125449_Set{1,2}_{matrix.mtx,genes.tsv,barcodes.tsv,samples.txt}[.gz]
Cells: the barcodes of predictions_rev2/GSE125449_predictions_rev2.csv.gz, located on GEO by
sample + barcode (sample from ground_truth/GSE125449_ground_truth.tsv). Genes: symbols that
are unique within each set, placed on the union of Set1 and Set2 (absent = 0), then the
benchmark gene filter (detected in >= 5 of these cells; 01_preprocess_benchmark_datasets.py).

Writes <out>/GSE125449/{matrix.mtx, genes.tsv, barcodes.tsv} (genes x cells, Matrix Market),
the layout read by 43_run_reference_tools_rev2.R. Used by run_representative_rerun.sh.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("HCCBENCH_ROOT", os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location("v57", os.path.join(HERE, "57_rev3_validate_counts_geo.py"))
v57 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v57)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo-dir", default=os.environ.get("HCCBENCH_GEO_DIR", os.path.join(ROOT, "data")))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    geo, keys, genes = v57.geo_GSE125449(a.geo_dir)
    pred = pd.read_csv(os.path.join(ROOT, "predictions_rev2", "GSE125449_predictions_rev2.csv.gz"),
                       index_col=0, usecols=[0])
    gt = pd.read_csv(os.path.join(ROOT, "ground_truth", "GSE125449_ground_truth.tsv"), sep="\t", index_col=0)
    bc = pred.index.astype(str)
    want = (gt["sample"].reindex(bc).astype(str) + "|" + bc).to_numpy()
    pos = pd.Series(np.arange(len(keys)), index=keys)
    hit = pos.reindex(want)
    assert hit.notna().all(), f"{int(hit.isna().sum())} benchmark cells not found on GEO"
    m = geo[hit.astype(int).to_numpy()].tocsc()
    keep = np.asarray((m > 0).sum(0)).ravel() >= 5
    m, g = m[:, keep], genes[keep]
    d = os.path.join(a.out, "GSE125449")
    os.makedirs(d, exist_ok=True)
    sio.mmwrite(os.path.join(d, "matrix.mtx"), m.T.tocoo().astype(np.int64), field="integer")
    pd.Series(g).to_csv(os.path.join(d, "genes.tsv"), index=False, header=False)
    pd.Series(bc).to_csv(os.path.join(d, "barcodes.tsv"), index=False, header=False)
    print(f"GSE125449 query from GEO: {m.shape[0]} cells x {m.shape[1]} genes -> {d}")


if __name__ == "__main__":
    sys.exit(main())
