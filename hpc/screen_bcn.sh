#!/bin/bash
# d_init screen for Bcn40 / Bcn80, stage 1 (decision #35, 2026-12-08): the Bcn20 procedure (500 candidates x 10
# SafeReactive rollouts, candidate rng 0), one full rome node per instance. See experiments/screen_dinit.py.
#
# Usage (login node, ~/Code_v2):
#   sbatch --job-name=rl_screen_bcn40g hpc/screen_bcn.sh bcnmixed40g
#   sbatch --job-name=rl_screen_bcn80g hpc/screen_bcn.sh bcnmixed80g
# Then: python -P experiments/screen_dinit.py top results/_screen/<inst>.json
#       python configs/gen_paper_exp.py --screen-floors <inst> results/_screen/<inst>.json
#       WALLTIME=36:00:00 bash hpc/submit.sh hpc/registries/bcn_screen_floors_<inst>.json 0-5
#SBATCH --job-name=rl_screen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=08:00:00
#SBATCH --partition=rome
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err

INST="${1:?usage: sbatch hpc/screen_bcn.sh <instance, e.g. bcnmixed40g>}"
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source ~/.local/venv/bin/activate
cd ~/Code_v2/
mkdir -p hpc/logs results/_screen
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[screen] $INST host=$(hostname) start=$(date -Is)"
PYTHONPATH=. python -P experiments/screen_dinit.py run "instances/instance_${INST}.json" "results/_screen/${INST}.json" \
    --n-cand 500 --n-roll 10 --workers "${SLURM_CPUS_PER_TASK:-128}" --cand-seed 0
python -P experiments/screen_dinit.py top "results/_screen/${INST}.json" --k 10
echo "[screen] done=$(date -Is)"
