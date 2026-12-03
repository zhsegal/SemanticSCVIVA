#!/usr/bin/env bash
#BSUB -J mouse_xenium_build
#BSUB -q medium
#BSUB -n 4
#BSUB -R "span[hosts=1] rusage[mem=64000]"
#BSUB -oo /home/projects/nyosef/zvise/logs/mouse_xenium_build.out.log
#BSUB -eo /home/projects/nyosef/zvise/logs/mouse_xenium_build.err.log
# bsub < notebooks/jobs_mouse_build.sh      smoke: BUILD_ARGS=--smoke bsub < notebooks/jobs_mouse_build.sh
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
cd /home/projects/nyosef/zvise/SemanticSCVIVA
echo "[$(date)] host=$(hostname) job=$LSB_JOBID"
python -u notebooks/build_mouse_xenium.py ${BUILD_ARGS:-} 2>&1 | tee /home/projects/nyosef/zvise/logs/mouse_xenium_build.stdout.log
