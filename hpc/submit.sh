#!/bin/bash
# Thin submit wrapper: derive a descriptive SLURM job name from the registry filename,
# then dispatch the array via hpc/submit_array.sh.
#
# Job-name convention: hpc/registries/<experiment>_<appendix>.json  ->  rl_<experiment>_<appendix>
#   (appendix optional, e.g. v2, sf15). Logs land at hpc/logs/rl_<...>_<jobid>_<task>.{out,err}.
#
# Usage:
#   bash hpc/submit.sh <registry.json> <array-spec>
#   e.g.  bash hpc/submit.sh hpc/registries/sf15_0a.json 0-7      # job rl_sf15_0a, tasks 0..7
#         bash hpc/submit.sh hpc/registries/sf15_0a.json 2        # single smoke task
#
# (Equivalent explicit form:
#    sbatch --job-name=rl_sf15_0a --array=0-7 hpc/submit_array.sh hpc/registries/sf15_0a.json )
#
# The HQ worker-spawn script that used to live here is deprecated — the SLURM job array
# (submit_array.sh) needs no login-node daemon. See git history for the old HyperQueue path.
set -e

reg="${1:?usage: bash hpc/submit.sh <registry.json> <array-spec>   e.g. hpc/registries/sf15_0a.json 0-7}"
array="${2:?missing array spec, e.g. 0-7 or 2 or 1,5,9}"

if [[ ! -f "$reg" ]]; then
    echo "ERROR: registry not found: $reg" >&2
    exit 1
fi

name="rl_$(basename "${reg%.json}")"
echo "Submitting: job-name=$name  registry=$reg  array=$array"
# Walltime: submit_array.sh carries the 58 h default; override per dispatch with the
# WALLTIME env var (Snellius rome max = 5 days), e.g.
#   WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp3b.json 0-239
walltime="${WALLTIME:-58:00:00}"
echo "Walltime: $walltime"
# CPUs per task: submit_array.sh carries 16; override with CPUS (e.g. the R5 wraps run one 50-worker wave:
#   CPUS=50 WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/r5_exp2_bcn20.json 0-10)
cpus_arg=()
if [[ -n "${CPUS:-}" ]]; then
    echo "CPUs per task: $CPUS"
    cpus_arg=(--cpus-per-task="$CPUS")
fi
sbatch --time="$walltime" "${cpus_arg[@]}" --job-name="$name" --array="$array" hpc/submit_array.sh "$reg"
