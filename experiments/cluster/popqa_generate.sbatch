#!/bin/bash
# Both outcomes of every unit of a stage with Qwen3-8B on one A40 (online_settings.tex 4.1).
# Needs popqa_bm25.sbatch's output for the same stage. Submit from ~/src/perfRDD:
#   STAGE=pilot LIMIT=64 TAG=test sbatch --time=00:30:00 experiments/cluster/popqa_generate.sbatch
#   STAGE=pilot sbatch experiments/cluster/popqa_generate.sbatch
#SBATCH --job-name=popqa_gen
#SBATCH --account=stats_dept1
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
STAGE=${STAGE:-pilot}
LIMIT=${LIMIT:-0}
TAG=${TAG:-$STAGE}
POPQA_ROOT=${POPQA_ROOT:-/scratch/stats_dept_root/stats_dept1/zoudj/popqa}
OUT=${OUT:-$HOME/src/perfRDD/experiments/runs/popqa_$STAGE}
export HF_HOME="$POPQA_ROOT/hf_home"
export VLLM_CACHE_ROOT="$POPQA_ROOT/vllm_cache"
module load python/3.12.1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
{ echo "job $SLURM_JOB_ID on $(hostname), $(date -Is)"; echo "commit $(git -C ~/src/perfRDD rev-parse HEAD)";
  echo "stage $STAGE, limit $LIMIT, tag $TAG"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT/provenance_gen_$TAG.txt"
~/envs/llm/bin/python experiments/scripts/popqa_generate.py --popqa "$POPQA_ROOT/data/test.tsv" \
    --units "$OUT/units_$STAGE.jsonl" --passages "$OUT/passages_$STAGE.jsonl" \
    --model "$POPQA_ROOT/models/Qwen3-8B" --out "$OUT/rows_$TAG.jsonl" --limit "$LIMIT" \
    --history-cache "$OUT/history_answers.json" 2>&1 | tail -40 | tee -a "$OUT/provenance_gen_$TAG.txt"
echo GEN_DONE
