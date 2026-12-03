#!/usr/bin/env bash
# bsub job: run a SemanticSCVIVA python script in neural_nmf_env from the repo root (args passed through). E.g.
#   bsub -q short -n 4 -R "span[hosts=1] rusage[mem=4000]" -J st_bench -oo ~/logs/st_bench.log \
#        bash notebooks/v3/_run_py.sh notebooks/v3/bench_single_type.py --dataset spleen
set -euo pipefail
source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
cd /home/projects/nyosef/zvise/SemanticSCVIVA
echo "[$(date)] host=$(hostname) job=${LSB_JOBID:-} args=$*"
python -c "import torch; print('cuda:', torch.cuda.is_available())"
python -u "$@"
echo "[$(date)] done"
