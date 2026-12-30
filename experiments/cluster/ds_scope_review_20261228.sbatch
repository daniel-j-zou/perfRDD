#!/bin/bash
# Two small simulations the author asked for in the weekly scope review of 2026-12-28:
#   WHAT=a6    Appendix 6 with Phi = [-1.5, 1.5], so that (A2)(i) holds (T = [-3, 3], window
#              [-1.28, 1.28]); 500 data sets at n = 1,000 to 64,000, then the large-sample limits.
#   WHAT=rate  rate of the threshold estimate when the spread of eta depends on X (Section 7
#              remark): step maximizer against the location-scale pair sum, 1,000 data sets.
# Sizes from local timings (2026-12-29, one core): a6 0.06 / 0.12 / 0.42 / 1.63 s per data set
# (two designs, two fits), about 0.6 CPU-hours; rate 1.4 s at 16,000 and 5.4 s at 32,000 per
# data set for the pair sum (about 22 s at 64,000), about 9 CPU-hours. Limits allow 2.5 times.
#
# Submit from the repository root on Great Lakes:
#   mkdir -p experiments/runs/logs_20261228
#   sbatch --export=ALL,WHAT=a6 --time=00:30:00 --output=experiments/runs/logs_20261228/%x_%j.out \
#       experiments/cluster/ds_scope_review_20261228.sbatch
#   sbatch --export=ALL,WHAT=rate --time=03:00:00 --output=experiments/runs/logs_20261228/%x_%j.out \
#       experiments/cluster/ds_scope_review_20261228.sbatch
#SBATCH --job-name=ds-scope-1228
#SBATCH --account=stats_dept1
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --time=03:00:00

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH="$PWD" MPLBACKEND=Agg
PY="${PY:-$HOME/envs/perfrdd/bin/python}"
WHAT="${WHAT:?set WHAT to a6 or rate}"
case "$WHAT" in
  a6)   OUT=experiments/runs/ds_appendix6_rerun_phi15 ;;
  rate) OUT=experiments/runs/ds_rate_no_independence ;;
  *)    echo "unknown WHAT=$WHAT" >&2; exit 1 ;;
esac
mkdir -p "$OUT"
{
    echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) job=${SLURM_JOB_ID} cpus=${SLURM_CPUS_PER_TASK}"
    echo "what=${WHAT} commit=$(git rev-parse HEAD) python=$("$PY" --version 2>&1)"
    git status --short --untracked-files=no
} > "${OUT}/provenance.txt"

if [[ "$WHAT" == a6 ]]; then
    srun --cpu-bind=cores "$PY" -m experiments.scripts.ds_appendix6_rerun --policy -1.5 1.5 \
        --workers "${SLURM_CPUS_PER_TASK}" --out "$OUT"
    "$PY" -m experiments.scripts.ds_appendix6_rerun --policy -1.5 1.5 --limits --out "$OUT"
    "$PY" -m experiments.scripts.ds_appendix6_rerun --policy -1.5 1.5 --check-crossing \
        > "${OUT}/crossing.txt"
else
    srun --cpu-bind=cores "$PY" -m experiments.scripts.ds_rate_no_independence --reps 1000 \
        --n-ls 1000 2000 4000 8000 16000 32000 64000 \
        --workers "${SLURM_CPUS_PER_TASK}" --out "$OUT"
fi
echo JOB_DONE
