#!/usr/bin/env bash
#BSUB -q gsla_high_gpu
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=8000]"
#BSUB -gpu num=1:j_exclusive=yes:gmem=12GB
# GPU baseline, seeds back to back. From SemanticSCVIVA/:
#   DATASET=human_bm METHOD=ldvae SEEDS="0 1 2" bsub -J .. -oo .. < notebooks/v3/jobs_st_baseline.sh
set -euo pipefail
: "${DATASET:?}" "${METHOD:?}"
source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
cd /home/projects/nyosef/zvise/SemanticSCVIVA
for s in ${SEEDS:-0}; do
  python -u notebooks/v3/baselines_single_type.py --dataset "$DATASET" --method "$METHOD" --seed "$s"
done
echo "[$(date)] done"
