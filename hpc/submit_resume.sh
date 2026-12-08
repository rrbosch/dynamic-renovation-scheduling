#!/bin/bash
# Fill the MISSING evaluation episodes of incomplete runs (synthesis, 2026-11-02).
#
# Like hpc/submit_array.sh, but each array element runs hpc/resume_missing_eval.py on ONE registry entry:
# it reads the episode ids already in results/<run_name>/eval_episodes.csv and runs exactly the missing
# ones of 0..final_eval_episodes-1 (the normal auto-resume reruns ids c..n-1 and would duplicate/skip
# episodes when a walltime kill left holes). Rows are appended; nothing is overwritten.
#
# Usage (login node):
#   cd ~/Code_v2/
#   sbatch --time=90:00:00 --job-name=rl_syn5_resume --array=0-7 hpc/submit_resume.sh hpc/registries/syn5_resume.json
#   # check first, no compute:  python hpc/resume_missing_eval.py --registry hpc/registries/syn5_resume.json --expe_id 0 --dry-run

#SBATCH --job-name=rl_resume
#SBATCH --cpus-per-task=16
#SBATCH --time=90:00:00
#SBATCH --partition=rome
#SBATCH --output=hpc/logs/%x_%A_%a.out
#SBATCH --error=hpc/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=robbert.bosch@pm.me

REG="${1:?usage: sbatch --array=A-B hpc/submit_resume.sh <registry.json>}"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source ~/.local/venv/bin/activate

cd ~/Code_v2/
mkdir -p hpc/logs

echo "[resume] job=${SLURM_JOB_NAME} id=${SLURM_ARRAY_JOB_ID} task=${SLURM_ARRAY_TASK_ID} registry=${REG} host=$(hostname) start=$(date -Is)"
python hpc/resume_missing_eval.py --registry "${REG}" --expe_id "${SLURM_ARRAY_TASK_ID}"
echo "[resume] task=${SLURM_ARRAY_TASK_ID} done=$(date -Is)"
