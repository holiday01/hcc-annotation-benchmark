"""
54_rev3_sevenclass_unresolved.py - revision 3: seven-class evaluation of GSE125449
without converting generic hepatic calls into malignancy calls.

Revision-2 rule (_canonical_broad.broad7): a hepatic/epithelial label that is not
progenitor-, cholangiocyte-, biliary- or ductal-type was counted as
"Malignant cell", so configurations without any malignant output class
(e.g. scGPT, whose only epithelial label is "Hepatocyte") received a
malignant-class F1.

Revision-3 rule (broad7_resolved below), applied to the same raw labels:
  * non-hepatic labels: broad-6 class renamed as before (T cell, TAM, B cell,
    TEC, CAF);
  * hepatic/epithelial labels that name malignancy (malignant, HCC,
    hepatocellular, carcinoma, tumour cell)          -> "Malignant cell";
  * hepatic/epithelial labels that name a progenitor, cholangiocyte, biliary,
    ductal, oval or hepatoblast cell and no malignancy -> "HPC-like";
  * all other hepatic/epithelial labels (e.g. "Hepatocyte", "Hepatocytes",
    "Epithelial", "Epithelial_cells")                   -> "Hepatic, unresolved".
At the seven-class level "Hepatic, unresolved" is not a class call: it is
counted like an abstention (error for the cell, excluded from coverage).
Malignant-cell and HPC-like F1 are reported only for configurations whose
output vocabulary on this cohort contains that class.

Scored on all cells, the HCC cells and the iCCA cells (histology from
reference_rev3/GSE125449_sample_histology.tsv, 52_rev3_histology_split.py).

Outputs (expected_results_rev3/):
  rev3_sevenclass_scores.csv        per (subset, configuration): explicit output classes,
                                    7-class coverage and macro F1, per-class F1
  rev3_sevenclass_epithelial.csv    composition of the calls on investigator-labelled
                                    malignant and HPC-like cells
  rev3_sevenclass_label_mapping.csv raw label -> revision-2 class -> revision-3 class
"""
from __future__ import annotations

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
import _canonical_broad as cb  # noqa: E402  (on sys.path via 31)

UNRES = "Hepatic, unresolved"
BROAD7 = rs.BROAD7


def broad7_resolved(label) -> str:
    b6, _ = cb.map_label(label)
    if b6 != "Hepatocyte":
        return cb.B6_TO_B7[b6]
    lo = cb._norm(label).lower().replace("_", " ")
    if lo == "hpc-like":
        return "HPC-like"
    if lo == "malignant cell":
        return "Malignant cell"
    head = re.sub(r"\([^)]*\)", " ", lo)
    if cb._MALIGNANT.search(head):
        return "Malignant cell"
    if cb._HPC.search(head):
        return "HPC-like"
    return UNRES


def main():
    out = os.path.join(ROOT, "expected_results_rev3")
    ds = "GSE125449"
    hist = pd.read_csv(os.path.join(ROOT, "reference_rev3", "GSE125449_sample_histology.tsv"), sep="\t")
    s2h = dict(zip(hist["sample"], hist["histology"]))
    gt, samples = rs.load_gt_and_samples(ds, "published", "broad7", "canonical")
    raw, not_run = rs.load_raw_tools(ds, "broad7", "rev2")
    assert not not_run and len(raw) == 12
    histo = samples.reindex(gt.index).map(s2h)
    assert histo.notna().all()

    preds, maprows, explicit = {}, [], {}
    for t, s in raw.items():
        s = s.reindex(gt.index)
        assert s.notna().all(), t
        if t == "scGPT":                      # scGPT outputs broad-6 labels only
            old = s.map(cb.B6_TO_B7).fillna("Unknown")
            new = s.map(lambda v: UNRES if v == "Hepatocyte" else cb.B6_TO_B7.get(v, "Unknown"))
        else:
            lut_old = {u: cb.broad7(u) for u in s.unique()}
            lut_new = {u: broad7_resolved(u) for u in s.unique()}
            old, new = s.map(lut_old), s.map(lut_new)
        new = new.where(new.isin(BROAD7 + [UNRES]), "Unknown")
        preds[t] = new
        explicit[t] = {c: bool((new == c).any()) for c in ("Malignant cell", "HPC-like")}
        vc = pd.DataFrame({"raw": s.values, "rev2": old.values, "rev3": new.values}).value_counts()
        for (rl, o, n), k in vc.items():
            if o in ("Malignant cell", "HPC-like") or n in ("Malignant cell", "HPC-like", UNRES):
                maprows.append({"Tool": t, "Raw_label": rl, "Rev2_class": o, "Rev3_class": n, "N_cells": int(k)})

    K = len(BROAD7)
    score_rows, epi_rows = [], []
    for sub in ["all", "HCC", "iCCA"]:
        keep = gt.index if sub == "all" else gt.index[(histo == sub).to_numpy()]
        g = gt.loc[keep]
        present = np.array([(g == c).any() for c in BROAD7])
        yt, _ = rs.encode(g, g, BROAD7)
        for t, p in preds.items():
            pk = p.loc[keep]
            _, yp = rs.encode(g, pk, BROAD7)      # UNRES and Unknown both fall in the non-call column
            m = rs.metrics_from_cm(rs.confmat(yt, yp, K), present)
            r = {"Subset": sub, "Tool": t, "N_cells": len(g),
                 "Explicit_malignant_class": explicit[t]["Malignant cell"],
                 "Explicit_HPC_like_class": explicit[t]["HPC-like"],
                 "Coverage_7class": m["coverage"],
                 "Frac_hepatic_unresolved": float((pk == UNRES).mean()),
                 "MacroF1_7class": m["macro_f1"], "Accuracy_7class": m["acc"]}
            for c, f in zip(BROAD7, m["f1"]):
                ok = present[BROAD7.index(c)]
                if c == "Malignant cell":
                    ok = ok and explicit[t]["Malignant cell"]
                if c == "HPC-like":
                    ok = ok and explicit[t]["HPC-like"]
                r[f"F1_{c}"] = f if ok else np.nan
            # macro F1 over the five non-epithelial classes (identical rule in revision 2 and 3)
            five = [i for i, c in enumerate(BROAD7) if c not in ("Malignant cell", "HPC-like") and present[i]]
            r["MacroF1_5_nonepithelial"] = float(np.mean([m["f1"][i] for i in five]))
            score_rows.append(r)
            for truth in ("Malignant cell", "HPC-like"):
                sel = (g == truth).to_numpy()
                if not sel.any():
                    continue
                v = pk[sel]
                epi_rows.append({"Subset": sub, "Tool": t, "Truth": truth, "N": int(sel.sum()),
                                 "Malignant cell": (v == "Malignant cell").mean(),
                                 "HPC-like": (v == "HPC-like").mean(),
                                 UNRES: (v == UNRES).mean(),
                                 "Hepatic lineage (any)": v.isin(["Malignant cell", "HPC-like", UNRES]).mean(),
                                 "Other lineage": v.isin(["T cell", "TAM", "B cell", "TEC", "CAF"]).mean(),
                                 "Unknown": (v == "Unknown").mean()})
    sc = pd.DataFrame(score_rows)
    sc.to_csv(os.path.join(out, "rev3_sevenclass_scores.csv"), index=False)
    ep = pd.DataFrame(epi_rows)
    ep.to_csv(os.path.join(out, "rev3_sevenclass_epithelial.csv"), index=False)
    pd.DataFrame(maprows).sort_values(["Tool", "N_cells"], ascending=[True, False]).to_csv(
        os.path.join(out, "rev3_sevenclass_label_mapping.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["Subset", "Tool", "Explicit_malignant_class", "Explicit_HPC_like_class", "Coverage_7class",
            "Frac_hepatic_unresolved", "MacroF1_5_nonepithelial", "F1_Malignant cell", "F1_HPC-like"]
    print(sc[cols].round(3).to_string(index=False))
    print(ep[ep.Subset == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
