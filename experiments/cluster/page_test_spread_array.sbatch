#!/bin/bash
# Spread of the budget curve for the largest dose tests of the data page (author, 2027-01-02, about the
# cluster: "I want you to use that first to give me the info I need"). The page gives CHIP and MIPS one
# random halving each; this runs 20 halvings and 100 bootstrap resamples of each of the five tests with
# experiments/scripts/page_test_spread.py. Seeds do not depend on how the work is split.
#
# Submit from the repository root on Great Lakes. Needs two git-ignored files, copied from the Mac:
#   experiments/datasets/chip_premiums/data/processed/acs_children_2015_2019.parquet
#   experiments/datasets/mips_qpp/data/processed/mips_2017_2024.parquet
#   export OUT=experiments/runs/page_test_spread; mkdir -p $OUT
#   sbatch --output=$OUT/%x_%A_%a.out experiments/cluster/page_test_spread_array.sbatch
# One piece alone (the sizing test):
#   TEST=mips_qpp:apm_next KIND=draw START=0 COUNT=1 sbatch --array=0 --partition=debug --time=01:00:00 ...
# Pieces 0-9: halvings (2 per test, 10 each). Pieces 10-59: resamples (10 per test, 10 each).
#SBATCH --job-name=page-spread
#SBATCH --account=stats_dept1
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --array=0-59
#SBATCH --requeue

set -euo pipefail

OUT="${OUT:-experiments/runs/page_test_spread}"
mkdir -p "${OUT}"
TESTS=(mips_qpp:present mips_qpp:apm_next mips_qpp:score_next chip_premiums:insured chip_premiums:public)
i="${SLURM_ARRAY_TASK_ID}"
if [[ -z "${TEST:-}" ]]; then
    COUNT=10
    TEST="${TESTS[$((i % 5))]}"
    if (( i < 10 )); then KIND=halving; START=$(( (i / 5) * 10 )); else KIND=draw; START=$(( ((i - 10) / 5) * 10 )); fi
fi

# Memory, not CPUs, sets the price (20 GB costs as much as 4 CPUs), so the linear algebra uses the 4 CPUs.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONHASHSEED=0 PYTHONPATH="$PWD" MPLBACKEND=Agg
PY="${PY:-$HOME/envs/perfrdd/bin/python}"

{
    echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${i}"
    echo "test=${TEST} kind=${KIND} start=${START} count=${COUNT} cpus=${SLURM_CPUS_PER_TASK}"
    echo "commit=$(git rev-parse HEAD) python=$("$PY" --version 2>&1)"
    git status --short --untracked-files=no
} > "${OUT}/provenance_${SLURM_ARRAY_JOB_ID}_${i}.txt"

srun --cpu-bind=cores "$PY" -m experiments.scripts.page_test_spread run --test "$TEST" --kind "$KIND" --start "$START" --count "$COUNT" --out "$OUT"
echo SPREAD_DONE
