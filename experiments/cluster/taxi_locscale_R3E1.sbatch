#!/bin/bash
# Combined taxi row of Table taxi-robust (author, 2026-12-02: "Add the combined row"): the
# R3-E1 score (cubic B-spline in log distance) together with the location-scale fit
# (Poisson scale, the paper's location-scale row), 999 bootstrap draws. Draw b keeps the
# seeds of R2-E1's draw b, so the draws pair with taxi_section6/R2-E1_draws.jsonl and
# taxi_section6_R3-E1/R3-E1_draws.jsonl (pairing is done locally after the copy back).
#
# Submit from the repository root on Great Lakes (needs the ignored data file
# experiments/datasets/taxi/data/processed/vts_credit.parquet, copied by the author):
#   OUT=experiments/runs/taxi_locscale_row_R3-E1; mkdir -p $OUT
#   sbatch --output=$OUT/%x_%j.out experiments/cluster/taxi_locscale_R3E1.sbatch
#SBATCH --job-name=taxi-locscale-r3e1
#SBATCH --account=stats_dept1
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G
#SBATCH --time=02:15:00
#SBATCH --requeue

set -euo pipefail

# Sizes: on the Mac (2026-12-02) the point estimate takes 30 s and a draw about 21 s per
# CPU; the location-scale row on the day draws took 40-44 min on 8 CPUs x 3 GB (jobs
# 66278466-7). So about 45-60 min here, about 8 CPU-hours (about $0.12); the limit allows
# about 2.5 times that for slow nodes. A requeued job resumes from the saved draws.

OUT=experiments/runs/taxi_locscale_row_R3-E1
mkdir -p "${OUT}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH="$PWD" MPLBACKEND=Agg
PY="${PY:-$HOME/envs/perfrdd/bin/python}"

{
    echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname)"
    echo "job=${SLURM_JOB_ID} cpus=${SLURM_CPUS_PER_TASK}"
    echo "commit=$(git rev-parse HEAD) python=$("$PY" --version 2>&1)"
    git status --short --untracked-files=no
} > "${OUT}/provenance.txt"

srun --cpu-bind=cores "$PY" -m experiments.scripts.taxi_locscale_row --spec R3-E1 \
    --point --keys ls_poisson additive_empirical \
    --boot 999 --boot-key ls_poisson --workers "${SLURM_CPUS_PER_TASK}"
