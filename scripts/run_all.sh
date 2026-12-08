#!/usr/bin/env bash
# Main grid: datasets x backbones x shots x seeds. Resumable (finished episodes are skipped).
#   bash scripts/run_all.sh data results
set -euo pipefail
DATA=${1:-data}
OUT=${2:-results}
EPISODES=${EPISODES:-1000}
DATASETS=${DATASETS:-"deepglobe kvasir chest fss1000 suim"}
BACKBONES=${BACKBONES:-"dinov3_vitb16 dinov3_vits16 dinov3_vitl16 dinov2_vitb14"}
SHOTS=${SHOTS:-"1 5"}
SEEDS=${SEEDS:-"0 1 2"}

for bb in $BACKBONES; do
  for ds in $DATASETS; do
    [ -d "$DATA/$ds" ] || { echo "skip $ds (not in $DATA)"; continue; }
    for k in $SHOTS; do
      for s in $SEEDS; do
        python -m augvote.eval --data-root "$DATA" --dataset "$ds" --backbone "$bb" \
          --shots "$k" --seed "$s" --episodes "$EPISODES" --out "$OUT"
      done
    done
  done
done
python -m augvote.analysis "$OUT" --md "$OUT/report.md"
