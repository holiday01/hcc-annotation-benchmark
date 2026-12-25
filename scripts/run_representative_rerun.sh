#!/usr/bin/env bash
# Representative tool re-run (revision 3): SingleR with the shared liver reference on GSE125449,
# starting from the count matrices deposited on GEO, compared cell by cell with the frozen
# predictions (predictions_rev2/GSE125449_predictions_rev2.csv.gz, column SingleR_liverref).
#
#   Query   : GEO GSE125449 Set1/Set2 counts -> 59_build_query_GSE125449_from_geo.py
#   Reference: shared DISCO liver reference (42_build_shared_reference.py; cell list in
#             reference_rev2/DISCO_shared_reference_cells.csv), directory given by
#             HCCBENCH_REFERENCE_DIR (matrix.mtx, genes.tsv, barcodes.tsv, cells.csv)
#   Tool    : 43_run_reference_tools_rev2.R --tools SingleRdisco GSE125449
#             (R 4.5.2, SingleR 2.12.0, Seurat 5.5.0; de.method "classic", pruned labels)
#
# Usage: HCCBENCH_GEO_DIR=./data HCCBENCH_REFERENCE_DIR=/path/DISCO_reference \
#        PYTHON=python RSCRIPT=Rscript bash scripts/run_representative_rerun.sh [workdir]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
PYTHON="${PYTHON:-python}"
RSCRIPT="${RSCRIPT:-Rscript}"
WORK="${1:-$ROOT/rerun_rev3}"
: "${HCCBENCH_REFERENCE_DIR:?set HCCBENCH_REFERENCE_DIR to the shared reference directory}"
mkdir -p "$WORK/inputs" "$WORK/out"
ln -sfn "$HCCBENCH_REFERENCE_DIR" "$WORK/inputs/DISCO_reference"
"$PYTHON" "$HERE/59_build_query_GSE125449_from_geo.py" --out "$WORK/inputs"
HCCBENCH_INPUTS_DIR="$WORK/inputs" HCCBENCH_ANNOT_OUT="$WORK/out" \
  "$RSCRIPT" "$HERE/43_run_reference_tools_rev2.R" --tools SingleRdisco GSE125449
"$PYTHON" - "$ROOT" "$WORK" <<'EOF'
import sys, pandas as pd
root, work = sys.argv[1:3]
new = pd.read_csv(f"{work}/out/GSE125449_SingleRdisco_pred.csv", index_col=0)["pred_celltype"].astype(str)
old = pd.read_csv(f"{root}/predictions_rev2/GSE125449_predictions_rev2.csv.gz", index_col=0)["SingleR_liverref"].astype(str)
old = old.reindex(new.index)
same = (new == old)
print(f"cells: {len(new)}; identical labels: {int(same.sum())} ({100 * same.mean():.2f}%)")
if not same.all():
    print(pd.crosstab(old[~same], new[~same]).to_string())
pd.DataFrame({"frozen": old, "rerun": new}).to_csv(f"{work}/GSE125449_SingleRdisco_rerun_vs_frozen.csv")
EOF
