#!/usr/bin/env bash
#BSUB -q gsla_high_gpu
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=24000]"
#BSUB -gpu num=1:j_exclusive=yes:gmem=16GB
# EXTRA='--tag k15 --set K=15' for variants. One decoder arm, seeds run back to back (docs/V3_TRACKING.md). From SemanticSCVIVA/:
#   DATASET=human_bm_raw ARM=A1 SEEDS="0 1 2" bsub -J st_A1 -oo ~/logs/st_human_bm_raw_A1.log < notebooks/v3/jobs_st_train.sh
set -euo pipefail
: "${DATASET:?}" "${ARM:?}"
source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
cd /home/projects/nyosef/zvise/SemanticSCVIVA
echo "[$(date)] host=$(hostname) job=${LSB_JOBID:-} dataset=$DATASET arm=$ARM seeds=${SEEDS:-0}"
for s in ${SEEDS:-0}; do
  python -u notebooks/v3/train_single_type.py --dataset "$DATASET" --arm "$ARM" --seed "$s" ${EXTRA:-}
done
echo "[$(date)] done"
