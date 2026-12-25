"""
57_rev3_validate_counts_geo.py - revision 3: check the reconstructed counts against GEO.

33_prepare_counts_rev2.py recovered integer UMI counts from the stored
log-normalised values (counts = round(expm1(X) / min non-zero)). Near-integer
reconstruction shows that a per-cell scale exists, not that it is the original
UMI scale. Here the reconstructed counts are compared, cell by cell and gene by
gene, with the count matrices deposited on GEO by the original authors:

  GSE125449  GSE125449_Set{1,2}_{matrix.mtx,genes.tsv,barcodes.tsv,samples.txt}
             (cells keyed by sample + barcode)
  GSE149614  GSE149614_HCC.scRNAseq.S71915.count.txt (genes x cells, dense text)
  GSE162616  GSM*_{matrix.mtx,features.tsv,barcodes.tsv} per sample
             (cells keyed by GSM + barcode)
  GSE223204  GSM*_{matrix.mtx,features.tsv,barcodes.tsv} per sample (as GSE162616)
  GSE202642  GSE202642_{matrix.mtx,features.tsv,barcodes.tsv}: one aggregated matrix
             whose barcode suffixes -1..-11 number the samples. GEO does not state
             which suffix is which sample, so each suffix is assigned to the GSM whose
             benchmark barcodes it shares most; the assignment must be one-to-one and
             is written to expected_results_rev3/rev3_GSE202642_suffix_to_gsm.csv.

Genes are matched by symbol; symbols that are duplicated on either side are
left out. For every matched cell the counts on the common genes must be
identical.

Output: expected_results_rev3/rev3_counts_vs_geo.csv (one row per cohort)
Usage: python 57_rev3_validate_counts_geo.py [--geo-dir DIR] [--inputs-dir DIR] [GSE ...]
"""
from __future__ import annotations
import os as _hcc_os  # machine-specific roots; override with environment variables
HCCBENCH_DATA = _hcc_os.environ.get("HCCBENCH_DATA_ROOT", "/mnt/10t/assi_result")

import argparse
import gzip
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _open(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def _first(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(paths[0])


def read_10x(mtx, genes, barcodes, gene_col=1):
    m = sio.mmread(mtx).tocsr().T.tocsr()                      # cells x genes
    g = pd.read_csv(genes, sep="\t", header=None)[gene_col].astype(str).to_numpy()
    b = pd.read_csv(barcodes, sep="\t", header=None)[0].astype(str).to_numpy()
    assert m.shape == (len(b), len(g)), (m.shape, len(b), len(g))
    return m, b, g


def geo_GSE125449(geo):
    # Set1 and Set2 were deposited with different gene lists: both are placed on the union of
    # the gene symbols that are unique within each set; a gene absent from a set counts 0.
    d = f"{geo}/GSE125449/suppl"
    parts = []
    for s in ("Set1", "Set2"):
        m, b, g = read_10x(_first(f"{d}/GSE125449_{s}_matrix.mtx", f"{d}/GSE125449_{s}_matrix.mtx.gz"),
                           _first(f"{d}/GSE125449_{s}_genes.tsv", f"{d}/GSE125449_{s}_genes.tsv.gz"),
                           _first(f"{d}/GSE125449_{s}_barcodes.tsv", f"{d}/GSE125449_{s}_barcodes.tsv.gz"))
        smp = pd.read_csv(_first(f"{d}/GSE125449_{s}_samples.txt", f"{d}/GSE125449_{s}_samples.txt.gz"), sep="\t")
        assert (smp["Cell Barcode"].astype(str).to_numpy() == b).all(), s
        gs = pd.Series(g)
        keep = ~gs.duplicated(keep=False).to_numpy()
        parts.append((m[:, np.where(keep)[0]], smp["Sample"].astype(str).to_numpy() + "|" + b, g[keep]))
    genes = np.array(sorted(set(parts[0][2]) | set(parts[1][2])))
    mats, keys = [], []
    for m, k, g in parts:
        col = pd.Index(genes).get_indexer(g)
        coo = m.tocoo()
        mats.append(sp.csr_matrix((coo.data, (coo.row, col[coo.col])), shape=(m.shape[0], len(genes))))
        keys.append(k)
    return sp.vstack(mats).tocsr(), np.concatenate(keys), genes


def geo_GSE149614(geo, keep_cells):
    p = _first(f"{geo}/GSE149614/suppl/GSE149614_HCC.scRNAseq.S71915.count.txt",
               f"{geo}/GSE149614/suppl/GSE149614_HCC.scRNAseq.S71915.count.txt.gz")
    with _open(p) as fh:
        header = fh.readline().rstrip("\n").split("\t")
    cells = np.array(header[1:] if header[0] == "" or len(header) > 71915 else header)
    blocks, genes = [], []
    for ch in pd.read_csv(p, sep="\t", index_col=0, chunksize=1000, header=0, names=None):
        assert list(ch.columns) == list(cells), "column order"
        genes.extend(ch.index.astype(str))
        blocks.append(sp.csr_matrix(ch.to_numpy(dtype=np.int64)))
    m = sp.vstack(blocks).T.tocsr()                               # cells x genes
    return m, cells, np.array(genes)


def geo_per_gsm(geo, gsms, series):
    d = f"{geo}/{series}/suppl"
    files = os.listdir(d)
    mats, keys, genes = [], [], None
    for gsm in sorted(gsms):
        pre = sorted({f.split("matrix.mtx")[0] for f in files if f.startswith(gsm) and "matrix.mtx" in f})
        assert len(pre) == 1, (gsm, pre)
        pre = f"{d}/{pre[0]}"
        m, b, g = read_10x(_first(pre + "matrix.mtx", pre + "matrix.mtx.gz"),
                           _first(pre + "features.tsv", pre + "features.tsv.gz"),
                           _first(pre + "barcodes.tsv", pre + "barcodes.tsv.gz"))
        if genes is None:
            genes = g
        assert (g == genes).all(), gsm
        mats.append(m)
        keys.append(np.array([f"{gsm}|{x}" for x in b]))
    return sp.vstack(mats).tocsr(), np.concatenate(keys), genes


def geo_GSE202642(geo, smp, names):
    d = f"{geo}/GSE202642/suppl"
    m, b, g = read_10x(f"{d}/GSE202642_matrix.mtx.gz", f"{d}/GSE202642_features.tsv.gz",
                       f"{d}/GSE202642_barcodes.tsv.gz")
    core = np.array([x.rsplit("-", 1)[0] for x in b])
    suffix = np.array([x.rsplit("-", 1)[1] for x in b])
    bench_core = pd.Series([x.rsplit("-", 1)[0] for x in names])
    rows = []
    for sfx in sorted(set(suffix), key=int):
        geo_set = set(core[suffix == sfx])
        for gsm in sorted(set(smp)):
            n = int(bench_core[smp == gsm].isin(geo_set).sum())
            rows.append({"GEO_suffix": sfx, "GSM": gsm, "N_shared_barcodes": n,
                         "N_GEO_cells": len(geo_set), "N_benchmark_cells": int((smp == gsm).sum())})
    ov = pd.DataFrame(rows)
    best = ov.loc[ov.groupby("GEO_suffix")["N_shared_barcodes"].idxmax()].copy()
    second = ov.groupby("GEO_suffix")["N_shared_barcodes"].apply(lambda x: sorted(x)[-2])
    best["N_shared_second_best"] = best["GEO_suffix"].map(second).to_numpy()
    assert best["GSM"].is_unique and len(best) == len(set(smp)), best
    best.to_csv(os.path.join(ROOT, "expected_results_rev3", "rev3_GSE202642_suffix_to_gsm.csv"), index=False)
    print(best.to_string(index=False), flush=True)
    to_gsm = dict(zip(best["GEO_suffix"], best["GSM"]))
    keys = np.array([f"{to_gsm[s]}|{c}-1" for s, c in zip(suffix, core)])
    return m, keys, g


def compare(cohort, rec, rkeys, rgenes, geo, gkeys, ggenes):
    def uniq(names):
        s = pd.Series(names)
        return set(s[~s.duplicated(keep=False)])
    common = sorted(uniq(rgenes) & uniq(ggenes))
    rpos = {g: i for i, g in enumerate(rgenes)}
    gpos_g = {g: i for i, g in enumerate(ggenes)}
    ri = np.array([rpos[g] for g in common])
    gi = np.array([gpos_g[g] for g in common])
    gpos = pd.Series(np.arange(len(gkeys)), index=gkeys)
    assert gpos.index.is_unique, "GEO cell keys not unique"
    hit = gpos.reindex(rkeys)
    matched = hit.notna().to_numpy()
    R = rec[matched][:, ri].tocsr().astype(np.int64)
    G = geo[hit[matched].astype(int).to_numpy()][:, gi].tocsr().astype(np.int64)
    D = (R - G).tocsr()
    D.eliminate_zeros()
    row_nnz = np.diff(D.indptr)
    tr, tg = np.asarray(R.sum(1)).ravel(), np.asarray(G.sum(1)).ravel()
    tg_all = np.asarray(geo[hit[matched].astype(int).to_numpy()].sum(1)).ravel()
    tr_all = np.asarray(rec[matched].sum(1)).ravel()
    ratio = tr / np.where(tg > 0, tg, np.nan)
    return {"Dataset": cohort, "N_benchmark_cells": len(rkeys), "N_cells_matched": int(matched.sum()),
            "N_genes_reconstructed": len(rgenes), "N_genes_GEO": len(ggenes), "N_genes_common": len(common),
            "N_cells_identical_on_common_genes": int((row_nnz == 0).sum()),
            "N_entries_differing": int(D.nnz), "Max_abs_difference": int(abs(D).max()) if D.nnz else 0,
            "Total_UMI_common_genes_reconstructed": int(tr.sum()), "Total_UMI_common_genes_GEO": int(tg.sum()),
            "Median_ratio_cell_total_common": float(np.nanmedian(ratio)),
            "Min_ratio_cell_total_common": float(np.nanmin(ratio)),
            "Max_ratio_cell_total_common": float(np.nanmax(ratio)),
            "Median_frac_GEO_UMI_on_reconstructed_genes": float(np.median(tg / np.where(tg_all > 0, tg_all, np.nan))),
            "Median_ratio_cell_total_all_genes": float(np.nanmedian(tr_all / np.where(tg_all > 0, tg_all, np.nan)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo-dir", default=os.environ.get("HCCBENCH_GEO_DIR", (HCCBENCH_DATA + "/GEO_DATA")))
    ap.add_argument("--inputs-dir", default=os.environ.get(
        "HCCBENCH_INPUTS_DIR", (HCCBENCH_DATA + "/HCC/benchmark_datasets/rev2_inputs")))
    ap.add_argument("cohorts", nargs="*", default=["GSE125449", "GSE149614", "GSE162616"])
    args = ap.parse_args()
    rows = []
    for c in args.cohorts:
        a = ad.read_h5ad(f"{args.inputs_dir}/{c}/counts.h5ad")
        rec = sp.csr_matrix(a.X)
        assert np.allclose(rec.data, np.round(rec.data))
        rgenes = a.var_names.astype(str).to_numpy()
        smp = a.obs["sample"].astype(str).to_numpy()
        names = a.obs_names.astype(str).to_numpy()
        if c == "GSE202642":
            geo, gkeys, ggenes = geo_GSE202642(args.geo_dir, smp, names)
            rkeys = np.array([f"{s}|{b}" for s, b in zip(smp, names)])
        elif c == "GSE125449":
            geo, gkeys, ggenes = geo_GSE125449(args.geo_dir)
            rkeys = np.array([f"{s}|{b}" for s, b in zip(smp, names)])
        elif c == "GSE149614":
            geo, gkeys, ggenes = geo_GSE149614(args.geo_dir, names)
            rkeys = names
        elif c in ("GSE162616", "GSE223204"):
            geo, gkeys, ggenes = geo_per_gsm(args.geo_dir, set(smp), c)
            rkeys = np.array([f"{s}|{b}" for s, b in zip(smp, names)])
        else:
            print(f"{c}: no reader / GEO files not present; skipped")
            continue
        r = compare(c, rec, rkeys, rgenes, geo, gkeys, ggenes)
        print(r, flush=True)
        rows.append(r)
    out = os.path.join(ROOT, "expected_results_rev3", "rev3_counts_vs_geo.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)


if __name__ == "__main__":
    sys.exit(main())
