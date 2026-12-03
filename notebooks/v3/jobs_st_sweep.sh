#!/usr/bin/env bash
#BSUB -q gsla_high_gpu
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=8000]"
#BSUB -gpu num=1:j_exclusive=yes:gmem=16GB
# Several tuning variants of one arm back to back (docs/V3_TRACKING.md, V3.1). From SemanticSCVIVA/:
#   DATASET=human_bm ARM=A2 CONFIGS="k15:K=15 dec1000:decor_weight=1000" SEEDS="0" bsub -J .. -oo .. < notebooks/v3/jobs_st_sweep.sh
# CONFIGS: space-separated tag:key=val[,key=val]
set -euo pipefail
: "${DATASET:?}" "${ARM:?}" "${CONFIGS:?}"
source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
cd /home/projects/nyosef/zvise/SemanticSCVIVA
echo "[$(date)] host=$(hostname) job=${LSB_JOBID:-} dataset=$DATASET arm=$ARM configs=$CONFIGS seeds=${SEEDS:-0}"
for c in $CONFIGS; do
  tag=${c%%:*}; sets=${c#*:}
  for s in ${SEEDS:-0}; do
    python -u notebooks/v3/train_single_type.py --dataset "$DATASET" --arm "$ARM" --seed "$s" --tag "$tag" --set ${sets//,/ }
  done
done
echo "[$(date)] done"
