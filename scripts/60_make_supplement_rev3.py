"""
60_make_supplement_rev3.py — supplementary tables (LaTeX) and data files of revision 3
(derived from 48_make_supplement_rev2.py).

Primary (investigator-label) analysis: GSE125449 HCC samples (expected_results_rev3/primary_HCC/).
New in revision 3: GSE125449 sample histology and the all/HCC/iCCA analysis (52), the within-cohort
rank permutation Friedman test (53), the seven-class analysis with generic hepatic labels kept
unresolved (54), GSE162616 by sample (56), reconstructed counts against GEO (57) and the
representative tool re-run (run_representative_rerun.sh).
Writes $HCCBENCH_PAPER_OUT/supplementary_rev3.tex and supp/SupplementaryData{1..5}*.csv.
Every value comes from result files in this repository.
"""
import os as _hcc_os  # machine-specific roots; override with environment variables
HCCBENCH_WORK = _hcc_os.environ.get("HCCBENCH_WORK_ROOT", "/mnt/10t/holiday")
import os
import shutil

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
E = os.environ.get("HCCBENCH_RESULTS", os.path.join(ROOT, "expected_results_rev3", "primary_HCC"))
E2 = os.path.join(ROOT, "expected_results_rev2")
R3 = os.path.join(ROOT, "expected_results_rev3")
OUT = os.environ.get("HCCBENCH_PAPER_OUT", (HCCBENCH_WORK + "/hcc_paper/rev3"))
HIST = pd.read_csv(os.path.join(ROOT, "reference_rev3", "GSE125449_sample_histology.tsv"), sep="\t")
os.makedirs(f"{OUT}/supp", exist_ok=True)
NAME = {"SeuratLT": "Seurat label transfer", "SingleRdisco": "SingleR (liver ref.)",
        "SingleR": "SingleR (HPCA)", "CellAssign": "CellAssign", "CellTypist": "CellTypist",
        "ScType": "ScType", "SignacX": "SignacX", "CyteType": "CyteType", "scGPT": "scGPT",
        "scmap": "scmap", "scPred": "scPred", "SingleCellNet": "SingleCellNet"}
COH = ["GSE125449", "GSE149614", "GSE156625"]
DSL = {"GSE125449": "GSE125449 (HCC)"}          # label of a cohort in the primary analysis
s = pd.read_csv(f"{E}/rev2_scores.csv")
pub = s[(s.GT == "published") & (s.Vocab == "broad6") & (s.ToolSet == "all")]
order = pub.groupby("Tool").MacroF1.mean().sort_values(ascending=False).index.tolist()


def esc(x):
    return str(x).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def sg(x):
    """3 decimals with a typographic minus."""
    return f"{x:.3f}".replace("-", "$-$")


def add(tex):
    key = tex.split("\\label{tab:", 1)[1].split("}", 1)[0]
    parts[key] = tex


def table(caption, label, colspec, header, rows, long=False):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    if long:
        return (f"{{\\footnotesize\n\\begin{{longtable}}{{{colspec}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n"
                f"\\toprule\n{header} \\\\\n\\midrule\n\\endfirsthead\n\\toprule\n{header} \\\\\n\\midrule\n\\endhead\n"
                f"\\bottomrule\n\\endfoot\n{body}\n\\end{{longtable}}}}\n")
    return (f"\\begin{{table}}[H]\n\\centering\n\\footnotesize\n\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{%\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n"
            f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}}}\n\\end{{table}}\n")


parts = {}

# S1 label harmonisation (summary here; full table as Supplementary Data 1)
m = pd.read_csv(f"{E}/rev2_label_mapping.csv")
shutil.copy(f"{E}/rev2_label_mapping.csv", f"{OUT}/supp/SupplementaryData1_label_harmonisation.csv")
summ = (m[m.Vocab == "broad6"].groupby(["Tool", "Mapped"]).N_cells.sum().unstack(fill_value=0))
cols = [c for c in ["T/NK", "Myeloid", "Hepatocyte", "B", "Endothelial", "Fibroblast", "Unknown"] if c in summ.columns]
rows = [[NAME.get(t, t), str(int(m[(m.Tool == t) & (m.Vocab == 'broad6')].Raw_label.nunique()))]
        + [f"{int(summ.loc[t, c]):,}" for c in cols] for t in [x for x in order if x in summ.index]]
add(table("Label harmonisation summary: number of distinct raw labels per tool and cells mapped to each "
                   "evaluation class, summed over the six cohorts. Unknown = abstention (including doublet, artefact "
                   "and unresolved labels). The complete raw label $\\rightarrow$ class table with the rule applied "
                   "and cell counts per cohort is Supplementary Data 1.", "tab:harm",
                   "l" + "r" * (len(cols) + 1), "Tool & Raw labels & " + " & ".join(cols), rows))

# S2 shared reference
ex = pd.read_csv(os.path.join(ROOT, "reference_rev2", "benchmark_series_excluded_from_reference.csv"))
ref = pd.read_csv(os.path.join(ROOT, "reference_rev2", "DISCO_shared_reference_cells.csv"))
rows = [[r.series, str(int(r.n_accessions)), f"{int(r.n_DISCO_samples_removed)}", f"{int(r.n_DISCO_cells_removed):,}"]
        for r in ex.itertuples()]
comp = ref.label.value_counts()
add(table("Shared liver reference. Top: DISCO samples and cells removed because they belong to a benchmark "
                   "series (GSM/SRX accessions from the GEO series matrices and the DISCO-derived objects). "
                   f"Bottom: composition of the {len(ref):,}-cell reference drawn from the remaining "
                   f"{ref['sample'].nunique()} DISCO samples (up to 3,000 cells per class, seed 42).", "tab:ref",
                   "lrrr", "Series & Accessions & DISCO samples removed & DISCO cells removed", rows +
                   [["\\midrule Reference class", "", "", "Cells"]] +
                   [[c, "", "", f"{int(comp[c]):,}"] for c in ["T/NK", "Myeloid", "Hepatocyte", "B", "Endothelial", "Fibroblast"]]))

# S3 scGPT k sensitivity
k = pd.read_csv(f"{E}/rev2_scgpt_k_sensitivity.csv")
rows = [[r.Dataset + (" (all)" if r.Dataset == "GSE125449" and r.GT == "published" else ""),
         "Investigator" if r.GT == "published" else "Database-derived"] +
        [f3(getattr(r, f"MacroF1_k{x}")) for x in (5, 10, 15, 20, 30)] +
        [f3(max(round(getattr(r, f"MacroF1_k{x}"), 3) for x in (5, 10, 15, 20, 30)) -
            min(round(getattr(r, f"MacroF1_k{x}"), 3) for x in (5, 10, 15, 20, 30)))] for r in k.itertuples()]
add(table("scGPT $k$-nearest-neighbour classifier: macro F1 for $k$ = 5, 10, 15 (used), 20 and 30 "
                   "(shared reference; abstentions do not occur). Range: largest minus smallest of the displayed values. "
                   "GSE125449 (all): all 19 samples.", "tab:k", "llrrrrrr",
                   "Cohort & Labels & $k=5$ & $k=10$ & $k=15$ & $k=20$ & $k=30$ & Range", rows))

# S4 coverage and selective metrics
rows = []
for t in order:
    row = [NAME[t]]
    for ds in COH:
        r = pub[(pub.Tool == t) & (pub.Dataset == ds)].iloc[0]
        row += [f"{r.Coverage:.3f}", f3(r.Accuracy), f3(r.Kappa), f3(r.MacroF1_selective)]
    rows.append(row)
hdr = "Tool & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{DSL.get(ds, ds)}}}" for ds in COH)
add(table("Coverage, coverage-aware accuracy and Cohen's kappa, and selective macro F1 (cells to which every "
                   "configuration assigned a class) against investigator-curated labels. Columns per cohort: Cov., Acc., "
                   "$\\kappa$, selective macro F1.", "tab:cov", "l" + "rrrr" * 3, hdr + r" \\ & " +
                   " & ".join(["Cov. & Acc. & $\\kappa$ & Sel. F1"] * 3), rows))

# S5 sorted ILC
so = pd.read_csv(f"{E}/rev2_GSE162616_sorted_ILC_check.csv")
rows = [[NAME.get(r.Source, "Database-derived labels"), f"{r._3:.1f}", f"{r.pct_Myeloid:.1f}", f"{r.pct_B:.1f}",
         f"{r.pct_non_immune:.2f}", f"{r.pct_Unknown:.1f}"] for r in so.itertuples()]
add(table("GSE162616 (flow-sorted innate lymphoid cells): percentage of all 57,261 cells assigned to each "
                   "class (Figure 4).", "tab:sorted", "lrrrrr", "Tool & T/NK & Myeloid & B & Non-immune & Abstention", rows))

# S6 per-class F1
cls = ["T/NK", "Myeloid", "Hepatocyte", "B", "Endothelial", "Fibroblast"]
rows = []
for ds in COH:
    for t in order:
        r = pub[(pub.Tool == t) & (pub.Dataset == ds)].iloc[0]
        rows.append([DSL.get(ds, ds), NAME[t]] + [f3(r[f"F1_{c}"]) for c in cls])
add(table("Per-class F1 against investigator-curated labels (six classes; abstentions count as errors).",
                   "tab:perclass", "ll" + "r" * 6, "Cohort & Tool & " + " & ".join(cls), rows, long=True))

# S7 seven-class GSE125449 (revision 3: generic hepatic labels are "Hepatic, unresolved")
sv = pd.read_csv(f"{R3}/rev3_sevenclass_scores.csv")
sva = sv[sv.Subset == "all"].set_index("Tool")
svo = sva.sort_values("MacroF1_5_nonepithelial", ascending=False).index
rows = []
for t in svo:
    r = sva.loc[t]
    mal = [f3(sv[(sv.Subset == x) & (sv.Tool == t)]["F1_Malignant cell"].iloc[0]) for x in ("all", "HCC", "iCCA")]
    rows.append([NAME[t], "Yes" if r.Explicit_malignant_class else "No", f"{r.Coverage_7class:.3f}",
                 f"{100 * r.Frac_hepatic_unresolved:.1f}", f3(r.MacroF1_5_nonepithelial)] + mal + [f3(r["F1_HPC-like"])])
add(table("GSE125449 scored with its seven published classes (all 19 samples; CellAssign with its seven-class marker "
          "panel). Generic hepatocyte or epithelial labels are not counted as malignant: they form the class "
          "``Hepatic, unresolved'', which is scored as an abstention at the seven-class level. Malignant and HPC-like F1 "
          "are shown only for configurations whose output vocabulary contains that class. Cov.: fraction of cells "
          "assigned one of the seven classes. Non-epithelial macro F1: the five classes T cell, TAM, B cell, TEC and "
          "CAF.", "tab:seven", "llrrrrrrr",
          "Tool & Malignant class & Cov. & Unresolved (\\%) & Non-epith. F1 & Malig. F1 (all) & Malig. F1 (HCC) & "
          "Malig. F1 (iCCA) & HPC-like F1", rows))

ep = pd.read_csv(f"{R3}/rev3_sevenclass_epithelial.csv")
ep = ep[ep.Subset == "all"]
rows = []
for t in svo:
    for tr in ["Malignant cell", "HPC-like"]:
        r = ep[(ep.Tool == t) & (ep.Truth == tr)].iloc[0]
        rows.append([NAME[t], tr.replace(" cell", ""), f"{int(r.N):,}"] + [f"{100 * r[c]:.1f}" for c in
                    ["Malignant cell", "HPC-like", "Hepatic, unresolved", "Other lineage", "Unknown"]])
add(table("GSE125449 investigator-labelled malignant and HPC-like cells (all 19 samples): percentage assigned to "
          "each seven-class output. Unresolved: generic hepatic label; Other: a non-epithelial class; Abst.: "
          "abstention.", "tab:sevenepi", "llrrrrrr",
          "Tool & Label & Cells & Malignant & HPC-like & Unresolved & Other & Abst.",
          rows, long=True))

# S8 decomposition
d = pd.read_csv(f"{E2}/rev2_decomposition.csv")
d = d[d.MacroF1_reported.notna() & d.MacroF1_reruns.notna()]
rows = [[r.Dataset, "Inv." if r.GT == "published" else "DB", "7" if r.Vocab == "broad7" else "6", NAME[r.Tool],
         f3(r.MacroF1_reported), f3(r.MacroF1_rules), f3(r.MacroF1_mapping), f3(r.MacroF1_reruns),
         f3(r.UnknownRate_reported), f3(1 - r.Coverage_reruns)] for r in d.itertuples()]
add(table("Effect of the revised evaluation on the seven tools of the original submission. Reported: original "
                   "submission. Rules: same predictions on common cells with a fixed class set and abstentions counted "
                   "as errors. Mapping: additionally one label harmonisation. Re-runs: additionally SignacX, CellAssign "
                   "and scGPT re-run (final). Abst.: abstention rate as originally reported (over evaluated cells) and "
                   "final. Labels: Inv., investigator; DB, database-derived; classes: 6 or 7. GSE125449: all 19 samples, as in the "
                   "earlier versions.", "tab:decomp",
                   "lllcrrrrrr", "Cohort & Labels & Cl. & Tool & Reported & Rules & Mapping & Re-runs & Abst. orig. & Abst. final", rows, long=True))

# S9 Friedman / Nemenyi
fr = pd.read_csv(f"{E}/rev2_friedman.csv")
desc = {"A": "Database-derived, 6 cohorts, 6 original tools without SignacX",
        "B": "Database-derived, 5 cohorts, 7 original tools",
        "C": "Database-derived, 6 cohorts, configurations not sharing resources with these labels",
        "D": "Investigator labels, 3 cohorts (GSE125449 HCC samples), 7 original tools",
        "E": "Investigator labels, 3 cohorts (GSE125449 HCC samples), all configurations (primary)"}
rows = [[esc(r.Analysis), desc[r.Analysis[0]], str(r.n_datasets), str(r.k_tools), f"{r.chi2:.2f}", f"{r.p:.3g}"]
        for r in fr.itertuples()]
nem = [f for f in os.listdir(E) if f.startswith("rev2_nemenyi_E_")][0]
nm = pd.read_csv(f"{E}/{nem}", index_col=0)
add(table("Friedman tests on macro F1 across cohorts. The Nemenyi post-hoc $p$-values for the primary analysis "
                   f"(E) are in Supplementary Data 3b; the smallest is {np.nanmin(nm.where(~np.eye(len(nm), dtype=bool)).values):.3f}.",
                   "tab:friedman", "lp{6.5cm}rrrr", "Analysis & Description & Cohorts & Configurations & $\\chi^2$ & $p$", rows))

# S10 / S11 CNV
c = pd.read_csv(f"{E}/rev2_cnv_GSE125449.csv")
rows = []
for t in ["CNV call vs published malignant"] + order:
    a = c[(c.Tool == t) & (c.panel == "TB_TAM")].iloc[0]
    b = c[(c.Tool == t) & (c.panel == "TB_only")].iloc[0]
    rows.append([NAME.get(t, "CNV-high cells (vs published)"), "--" if pd.isna(a.get("N_tool_malignant_like")) else f"{int(a.N_tool_malignant_like):,}",
                 f3(a.CNV_Precision), f3(a.CNV_Recall), f3(a.CNV_F1), f3(b.CNV_F1), f3(a.get("PubGT_F1"))])
add(table("GSE125449 CNV check (exploratory). CNV-high: top quartile of the CNV score over all cells of the "
                   "cohort; this is a relative threshold, not a validated malignancy call. Hepatocyte-lineage calls of "
                   "each configuration are compared with the CNV-high cells (T, B and TAM normal reference, baseline; "
                   "T and B cells only, sensitivity) and with the published malignant and HPC-like labels (PubGT F1).",
                   "tab:cnv125", "lrrrrrr",
                   "Tool & Hepatocyte-lineage calls & Precision & Recall & CNV F1 & CNV F1 (T+B) & PubGT F1", rows))
c = pd.read_csv(f"{E}/rev2_cnv_GSE149614.csv").set_index("Tool")
rows = [["Published hepatocytes", f"{int(c.loc['published Hepatocyte'].N_tool_Hepatocyte):,}", "--", "--", "--",
         f"{c.loc['published Hepatocyte'].Frac_Hepatocyte_pred_that_is_CNV_Mal:.3f}"]]
rows += [[NAME[t], f"{int(c.loc[t].N_tool_Hepatocyte):,}", f3(c.loc[t].Precision_CNV_Mal), f3(c.loc[t].Recall_CNV_Mal),
          f3(c.loc[t].F1_CNV_Mal), f3(c.loc[t].Frac_Hepatocyte_pred_that_is_CNV_Mal)] for t in order]
add(table("GSE149614 CNV check (exploratory; T/NK and B normal reference). Hepatocyte calls of each "
                   "configuration against the CNV-high cells (top quartile of the CNV score over all 71,915 cells); "
                   "last column: fraction of hepatocyte calls that are CNV-high.", "tab:cnv149",
                   "lrrrrr", "Tool & Hepatocyte calls & Precision & Recall & F1 & Frac. CNV-high", rows))

# S12-S14
shutil.copy(f"{E}/rev2_scores.csv", f"{OUT}/supp/SupplementaryData2_all_scores.csv")
shutil.copy(f"{R3}/rev3_GSE125449_histology_scores.csv", f"{OUT}/supp/SupplementaryData4_GSE125449_by_histology.csv")
shutil.copy(f"{R3}/rev3_GSE162616_sorted_ILC_by_sample.csv", f"{OUT}/supp/SupplementaryData5_GSE162616_by_sample.csv")
pw = pd.read_csv(f"{E}/rev2_pairwise_bootstrap.csv")
pw.to_csv(f"{OUT}/supp/SupplementaryData3a_pairwise_bootstrap.csv", index=False)
shutil.copy(f"{E}/{nem}", f"{OUT}/supp/SupplementaryData3b_nemenyi_primary.csv")
sim = pd.read_csv(f"{E}/rev2_simulated.csv")
rows = [[NAME.get(r.Tool, r.Tool), f"{r.Coverage:.3f}", f"{r.Accuracy:.3f}", f"{r.MacroF1:.3f}"] +
        [f3(r[f"F1_{c}"]) for c in cls] for _, r in sim.iterrows()]
add(table("Splatter negative control (5,000 cells, six groups; revised scoring rules).", "tab:sim",
                   "lrrr" + "r" * 6, "Tool & Cov. & Acc. & Macro F1 & " + " & ".join(cls), rows))

# Stromal-label mapping sensitivity
gp = pd.read_csv(f"{E}/rev2_sensitivity_reference_gap.csv").set_index(["Mapping", "Scope"])
sm = pd.read_csv(f"{E}/rev2_sensitivity_stromal_mapping.csv").set_index(["Dataset", "Mapping", "Tool"])
rows = []
for sc in COH + ["Mean"]:
    a, b = gp.loc[("canonical", sc)], gp.loc[("lenient", sc)]
    fib = (lambda mp: "" if sc == "Mean" else f" ({sm.loc[(sc, mp, 'SingleR'), 'F1_Fibroblast']:.3f})")
    rows.append([DSL.get(sc, sc) if sc != "Mean" else "Mean of three", f3(a.MacroF1_liver_ref),
                 f3(a.MacroF1_HPCA) + fib("canonical"), f"{sg(a.Difference)} ({sg(a.CI_lo)} to {sg(a.CI_hi)})",
                 f3(b.MacroF1_HPCA) + fib("lenient"), f"{sg(b.Difference)} ({sg(b.CI_lo)} to {sg(b.CI_hi)})"])
add(table("Sensitivity of the reference comparison to the mapping of the HPCA label Tissue\\_stem\\_cells "
          "(mesenchymal stem/stromal cells). Main analysis: mapped to Unknown (excluded lineage). Lenient: mapped to "
          "Fibroblast, like the HPCA label MSC. No other configuration outputs a stem- or stromal-type label, so only "
          "SingleR (HPCA) changes; cells, class set and scoring rules are unchanged. Fibroblast F1 of SingleR (HPCA) in "
          "parentheses. Difference: SingleR (liver ref.) minus SingleR (HPCA), with 95\\% patient-level paired bootstrap "
          "intervals (1,000 resamples).", "tab:stromal", "lrrrrr",
          "Cohort & SingleR (liver ref.) & SingleR (HPCA), main & Difference & SingleR (HPCA), lenient & Difference",
          rows))

# GSE149614 leave-one-patient-out
lo = pd.read_csv(f"{E}/rev2_lopo_GSE149614.csv")
w = lo.pivot(index="Left_out", columns="Tool", values="MacroF1")
full, rest = w.loc["none"], w.drop(index="none")
rows = [[NAME[t], f3(full[t]), f3(rest[t].min()), f3(rest[t].max())] for t in order]
d = rest["SingleRdisco"] - rest["SingleR"]
rows.append(["SingleR (liver ref.) $-$ SingleR (HPCA)", f3(full["SingleRdisco"] - full["SingleR"]), f3(d.min()), f3(d.max())])
add(table(f"GSE149614 leave-one-patient-out: macro F1 against investigator labels with all cells, and the smallest "
          f"and largest value when each of the {len(rest)} patients (all sampling sites of the patient) is removed in turn.",
          "tab:lopo", "lrrr", "Configuration & All patients & Minimum & Maximum", rows))

# GSE149614 CNV-high hepatocytes by sample
cb = pd.read_csv(f"{E}/rev2_cnv_GSE149614_by_sample.csv")
SITE = {"T": "tumour", "N": "non-tumour liver", "P": "portal-vein tumour thrombus", "L": "lymph-node metastasis"}
rows = [[r.Group, SITE[r.Group[-1]], f"{r.N_hepatocytes:,}", f"{r.N_CNV_high:,}", f"{100 * r.Fraction_CNV_high:.1f}",
         f"{r.Median_CNV_score:.4f}"] for r in cb[cb.Unit == "sample"].itertuples()]
rows += [["\\midrule All " + SITE[r.Group], "", f"{r.N_hepatocytes:,}", f"{r.N_CNV_high:,}",
          f"{100 * r.Fraction_CNV_high:.1f}", f"{r.Median_CNV_score:.4f}"]
         for r in cb[cb.Unit == "site"].set_index("Group").loc[["T", "P", "L", "N"]].reset_index().itertuples()]
a = cb[cb.Unit == "all"].iloc[0]
rows.append(["All samples", "", f"{a.N_hepatocytes:,}", f"{a.N_CNV_high:,}", f"{100 * a.Fraction_CNV_high:.1f}",
             f"{a.Median_CNV_score:.4f}"])
t = cb[cb.Unit == "threshold"].iloc[0]
add(table(f"GSE149614: CNV-high cells among investigator-labelled hepatocytes, by sample and sampling site "
          f"(exploratory). CNV-high: CNV score at or above the 75th percentile over all {t.N_hepatocytes:,} cells "
          f"({t.N_CNV_high:,} cells; threshold {t.Median_CNV_score:.4f}). Sampling site is not a cell-level malignancy "
          f"label, and the cohort has a single lymph-node sample.", "tab:cnvsample", "llrrrr",
          "Sample & Site & Hepatocytes & CNV-high & \\% & Median CNV score", rows))

# ── revision 3 ──
# GSE125449 samples and histology
c7 = pd.read_csv(f"{R3}/rev3_GSE125449_histology_cells.csv")
c7 = c7[(c7.Vocab == "broad7") & (c7.Subset == "all")].pivot_table(index="sample", columns="class", values="n_cells",
                                                                    fill_value=0, aggfunc="sum")
hs = HIST.set_index("sample").sort_values(["histology", "sample"])
rows = [[esc(smp), r.GSM, "Set " + r.description.split()[1], r.histology, f"{int(c7.loc[smp].sum()):,}",
         f"{int(c7.loc[smp].get('Malignant cell', 0)):,}", f"{int(c7.loc[smp].get('HPC-like', 0)):,}"]
        for smp, r in hs.iterrows()]
add(table("GSE125449 samples. Histology: GEO sample characteristic ``cancer type'' (series matrices of GPL18573, "
          "Set 1, and GPL20301, Set 2). Cells: investigator-labelled benchmark cells (unclassified cells excluded); "
          "Malignant and HPC-like: investigator labels.", "tab:histology", "lllcrrr",
          "Sample & GEO accession & Set & Histology & Cells & Malignant & HPC-like", rows))

# GSE125449 all / HCC / iCCA
hsc = pd.read_csv(f"{R3}/rev3_GSE125449_histology_scores.csv")
hsc = hsc[(hsc.Vocab == "broad6") & (hsc.ToolSet == "all")].set_index(["Subset", "Tool"])
ho = hsc.loc["HCC"].MacroF1.sort_values(ascending=False).index


def _ci(r):
    return f"{r.MacroF1:.3f} ({r.MacroF1_CI_sample_lo:.2f}--{r.MacroF1_CI_sample_hi:.2f})"


rows = [[NAME[t], _ci(hsc.loc[("all", t)]), _ci(hsc.loc[("HCC", t)]), _ci(hsc.loc[("iCCA", t)]),
         f3(hsc.loc[("HCC", t)]["F1_Hepatocyte"]), f3(hsc.loc[("iCCA", t)]["F1_Hepatocyte"])] for t in ho]
nn = {x: int(hsc.loc[x].N_common.iloc[0]) for x in ("all", "HCC", "iCCA")}
add(table(f"GSE125449 by histology: macro F1 (six classes; 95\\% sample-level bootstrap interval) on all 19 samples "
          f"({nn['all']:,} cells), the nine HCC samples ({nn['HCC']:,} cells; primary analysis) and the ten intrahepatic "
          f"cholangiocarcinoma samples ({nn['iCCA']:,} cells), and F1 of the hepatocyte-lineage class (investigator "
          f"malignant and HPC-like cells) in each histology.", "tab:split", "lrrrrr",
          "Tool & All samples & HCC & iCCA & Hep. F1 (HCC) & Hep. F1 (iCCA)", rows))

# GSE125449 hepatocyte-lineage cells (investigator malignant + HPC-like) by histology: where they go
cf = pd.read_csv(f"{R3}/rev3_GSE125449_histology_confusion.csv")
cf = cf[(cf.Vocab == "broad6") & (cf.GT == "Hepatocyte") & (cf.Subset.isin(["HCC", "iCCA"]))]
CLS = ["Hepatocyte", "T/NK", "Myeloid", "B", "Endothelial", "Fibroblast", "Unknown"]
pc = cf.pivot_table(index=["Subset", "Tool"], columns="Pred", values="n_cells", aggfunc="sum", fill_value=0)
pc = pc.reindex(columns=CLS, fill_value=0)
pct = pc.div(pc.sum(axis=1), axis=0) * 100
nh = {x: int(pc.loc[x].sum(axis=1).iloc[0]) for x in ("HCC", "iCCA")}
rows = []
for sub in ("HCC", "iCCA"):
    for t in ho:
        rows.append([sub if t == ho[0] else "", NAME[t]] + [f"{pct.loc[(sub, t), c]:.1f}" for c in CLS])
add(table(f"GSE125449 investigator-labelled hepatocyte-lineage cells (malignant and HPC-like; {nh['HCC']:,} cells in "
          f"the HCC samples, {nh['iCCA']:,} in the iCCA samples): percentage assigned to each six-class output by "
          f"each configuration. Unknown: abstention.", "tab:splitcells", "llrrrrrrr",
          "Samples & Tool & Hepatocyte & T/NK & Myeloid & B & Endothelial & Fibroblast & Unknown", rows))

# Friedman: chi-square approximation and within-cohort rank permutation
fp = pd.read_csv(f"{R3}/rev3_friedman.csv")
DESC = {"primary_HCConly": "GSE125449 HCC samples, GSE149614, GSE156625 (primary)",
        "mixed_GSE125449": "GSE125449 all 19 samples, GSE149614, GSE156625"}


rows = []
for r in fp.itertuples():
    n0 = int(round(r.p_within_cohort_rank_permutation * (r.R + 1) - 1))
    pp = ((f"$\\leq 1\\times10^{{-5}}$" if n0 == 0 and int(r.R) == 100000 else f"{r.p_within_cohort_rank_permutation:.2g}")
          + f" ({n0} of {int(r.R):,})")
    rows.append([DESC[r.Analysis], str(r.n_cohorts), str(r.k_configs), f"{r.chi2:.2f}", f"{r.p_chi2_approx:.3f}", pp])
add(table("Friedman test on macro F1 against investigator labels with three cohorts and twelve configurations: "
          "$p$ from the $\\chi^2$ approximation and from the exact-in-design within-cohort rank permutation test "
          f"({int(fp.R.iloc[0]):,} random permutations of the configuration ranks within each cohort, seed "
          f"{int(fp.seed.iloc[0])}; $p = (1 + $ number of permuted statistics $\\geq$ observed$) / (R + 1)$; in "
          "parentheses, the number of permuted statistics at least as large as the observed one).",
          "tab:friedperm", "p{6.2cm}rrrrr", "Cohorts & Cohorts (n) & Configurations & $\\chi^2$ & $p$ ($\\chi^2$ approx.) & "
          "$p$ (permutation)", rows))

# GSE162616 by sample
bs = pd.read_csv(f"{R3}/rev3_GSE162616_sorted_ILC_by_sample.csv")
gsm = sorted(bs.GSM.unique())
ttl = bs.drop_duplicates("GSM").set_index("GSM")
rows = []
for t in [x for x in order if x in set(bs.Tool)]:
    row = [NAME[t]]
    for g in gsm:
        r = bs[(bs.Tool == t) & (bs.GSM == g)].iloc[0]
        row.append(f"{r['pct_T/NK']:.1f} / {r.pct_B:.1f} / {r.pct_Myeloid:.1f}")
    rows.append(row)
hdr = "Tool & " + " & ".join(f"{g} ({ttl.loc[g, 'GEO_title']}; {int(ttl.loc[g, 'N_cells']):,})" for g in gsm)
add(table("GSE162616 (flow-sorted innate lymphoid cells) by sample: percentage of cells assigned to T/NK / B / "
          "myeloid. The four samples of the analysed object are GEO "
          + ", ".join(f"{g} ({ttl.loc[g, 'GEO_title']}, {esc(ttl.loc[g, 'Tissue'])})" for g in gsm)
          + ". The sorting design fixes the broad lineage only; ILC subtypes are not evaluated.",
          "tab:sortedsample", "l" + "r" * len(gsm), hdr, rows))

# CNV signal by investigator label and histology (GSE125449)
cs = pd.read_csv(f"{E2}/cnv/GSE125449_TB_TAM_cnv_scores.csv.gz", index_col=0)
thr = np.percentile(cs.cnv_score, 75)
gt125 = pd.read_csv(os.path.join(ROOT, "ground_truth", "GSE125449_ground_truth.tsv"), sep="\t", index_col=0)
cs["histology"] = gt125["sample"].map(HIST.set_index("sample").histology).reindex(cs.index).values
assert cs.histology.notna().all()
rows = []
for g in cs.groupby("ground_truth").cnv_score.median().sort_values(ascending=False).index:
    row = [esc(g)]
    for h in ("HCC", "iCCA"):
        x = cs[(cs.ground_truth == g) & (cs.histology == h)]
        row += [f"{len(x):,}", "--" if not len(x) else f"{100 * (x.cnv_score >= thr).mean():.1f}",
                "--" if not len(x) else f"{x.cnv_score.median():.4f}"]
    rows.append(row)
add(table(f"GSE125449 CNV signal by investigator label and histology (exploratory; T, B and TAM normal reference). "
          f"CNV-high: score at or above the 75th percentile over all {len(cs):,} cells (threshold {thr:.4f}).",
          "tab:cnvhist", "lrrrrrr", "Investigator label & \\multicolumn{3}{c}{HCC samples} & "
          "\\multicolumn{3}{c}{iCCA samples} \\\\ & Cells & \\% CNV-high & Median & Cells & \\% CNV-high & Median",
          rows))

# reconstructed counts vs GEO, and the representative re-run
cg = pd.read_csv(f"{R3}/rev3_counts_vs_geo.csv").set_index("Dataset")
SRC = {"GSE125449": "GEO counts, processed here", "GSE149614": "GEO counts, processed here",
       "GSE162616": "DISCO (uniform re-processing)", "GSE202642": "DISCO (uniform re-processing)",
       "GSE223204": "DISCO (uniform re-processing)"}
g6 = pd.read_csv(f"{R3}/rev3_GSE202642_suffix_to_gsm.csv")
rows = [[ds, SRC[ds], f"{int(r.N_benchmark_cells):,}", f"{int(r.N_cells_matched):,}", f"{int(r.N_genes_common):,}",
         f"{int(r.N_cells_identical_on_common_genes):,}", f"{int(r.N_entries_differing):,}",
         f"{r.Median_ratio_cell_total_common:.3f}"] for ds, r in cg.loc[[d for d in SRC if d in cg.index]].iterrows()]
add(table("Raw counts recovered from the stored normalised values (counts = expm1(X) divided by the smallest non-zero "
          "value of each cell) compared, cell by cell and gene by gene, with the count matrices deposited on GEO by the "
          "original authors. Cells were matched by sample and barcode, genes by unique symbol. Ratio: median over cells "
          "of the recovered total count divided by the GEO total count on the compared genes. For the three DISCO-derived "
          "objects the recovered counts follow DISCO's uniform re-processing of the raw reads, not the authors' "
          "matrices. GSE202642 is deposited as one matrix of 11 samples whose barcode suffixes number the samples; "
          f"each suffix was assigned to the sample sharing most of its barcodes (one-to-one; at least "
          f"{int(g6.N_shared_barcodes.min()):,} shared barcodes, against at most "
          f"{int(g6.N_shared_second_best.max()):,} for any other sample).",
          "tab:countsgeo", "llrrrrrr", "Cohort & Analysed object & Cells & Matched on GEO & Genes compared & "
          "Cells identical & Entries differing & Ratio", rows))
rr = pd.read_csv(f"{R3}/rev3_representative_rerun_SingleRdisco_GSE125449.csv")
rows = []
for sub in ("HCC", "all"):
    a, b = (rr[(rr.Subset == sub) & (rr.Labels == x)].iloc[0] for x in ("frozen", "rerun"))
    rows.append(["HCC samples" if sub == "HCC" else "All 19 samples", f"{int(a.N_cells):,}",
                 f"{int(a.N_differing_cells):,}", f"{a.MacroF1:.3f}", f"{b.MacroF1:.3f}"])
add(table("Representative re-run from public files: SingleR with the shared liver reference on GSE125449, starting from "
          "the GEO count matrices (scripts/run\\_representative\\_rerun.sh: query built by "
          "59\\_build\\_query\\_GSE125449\\_from\\_geo.py; tool run by 43\\_run\\_reference\\_tools\\_rev2.R; "
          "R 4.5.2, SingleR 2.12.0, Seurat 5.5.0), compared with the deposited per-cell predictions. Cells with a "
          "different label and macro F1 (six classes) of the deposited and re-run labels.",
          "tab:rerun", "lrrrr", "Cells & N & Different label & Macro F1, deposited & Macro F1, re-run", rows))

# final order = order of first mention in the manuscript (rev3/src/supp_order.txt from patch_rev3.py)
ORDER = ["histology", "split", "splitcells", "countsgeo", "ref", "k", "harm", "seven", "sevenepi", "lopo", "friedman", "friedperm", "rerun", "stromal", "cov", "sorted", "sortedsample", "perclass", "decomp", "cnv125", "cnvhist", "cnv149", "cnvsample", "sim"]
assert sorted(ORDER) == sorted(parts), (sorted(parts), sorted(ORDER))

doc = r"""\documentclass[11pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{booktabs,graphicx,float,amsmath,lmodern,caption,longtable}
\usepackage[T1]{fontenc}
\usepackage{hyperref}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\title{Supplementary Information\\[4pt]\large Benchmarking Cell-Type Annotation Tools for Hepatocellular
Carcinoma Single-Cell RNA Sequencing Across Six Cohorts}
\date{}
\begin{document}
\maketitle
\noindent Supplementary Data files (Excel workbooks): \textbf{Data 1}, label harmonisation table (every raw label of every tool,
the class it maps to, the rule applied and the number of cells per cohort);
\textbf{Data 2}, all scores (every cohort, reference, vocabulary, tool set and tool, with bootstrap intervals and
permutation nulls); \textbf{Data 3}, two files: paired bootstrap differences between tools (Data 3a; exploratory
intervals, not adjusted for multiple comparisons) and Nemenyi $p$-values of the primary analysis (Data 3b);
\textbf{Data 4}, GSE125449 scores on all samples and by histology (HCC, intrahepatic cholangiocarcinoma);
\textbf{Data 5}, GSE162616 class percentages by sample and configuration. In the primary analysis GSE125449 is
represented by its nine HCC samples.

""" + "\n".join(parts[k] for k in ORDER) + r"""
\begin{figure}[H]
\centering
\includegraphics[width=0.75\linewidth]{figures/FigureS1.pdf}
\caption{Secondary analysis: macro F1 against database-derived labels on all six cohorts. $\ast$ScType shares marker
resources with these labels and CyteType their cluster partition on four cohorts; their scores measure concordance with
the same procedure rather than accuracy.}
\end{figure}
\end{document}
"""
with open(f"{OUT}/supplementary_rev3.tex", "w") as fh:
    fh.write(doc)
print("supplement written")
