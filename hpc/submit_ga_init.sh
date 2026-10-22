#!/bin/bash
# SLURM array for the GA planner's shared t=0 solves (experiments/ga_init_solve.py).
# Each array element runs ONE bundle task: up to 16 single-threaded t=0 solves side by
# side on the 16-core slot; each writes the snapshot its evaluation configs load
# (agent.extra.init_plan_path). Same node/billing setup as hpc/submit_array.sh.
#
# Usage (login node, from ~/Code_v2/):
#   sbatch --time=50:00:00 --job-name=rl_syn1_init --array=0-1 hpc/submit_ga_init.sh hpc/registries/syn1_init.json
# Then make the evaluation arrays wait for the task that writes their snapshots:
#   sbatch --dependency=afterok:<jobid>_1 ... hpc/submit_array.sh hpc/registries/syn1_ga.json
#SBATCH --job-name=rl_ga_init
#SBATCH --cpus-per-task=16
#SBATCH --time=50:00:00
#SBATCH --partition=rome
#SBATCH --output=hpc/logs/%x_%A_%a.out
#SBATCH --error=hpc/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=robbert.bosch@pm.me

BUNDLE="${1:?usage: sbatch --array=A-B hpc/submit_ga_init.sh <bundle.json>}"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source ~/.local/venv/bin/activate

cd ~/Code_v2/
mkdir -p hpc/logs

echo "[ga_init] job=${SLURM_JOB_NAME} id=${SLURM_ARRAY_JOB_ID} task=${SLURM_ARRAY_TASK_ID} bundle=${BUNDLE} host=$(hostname) start=$(date -Is)"
python experiments/ga_init_solve.py --bundle "${BUNDLE}" --task "${SLURM_ARRAY_TASK_ID}"
echo "[ga_init] task=${SLURM_ARRAY_TASK_ID} done=$(date -Is)"
