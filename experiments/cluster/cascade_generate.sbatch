#!/bin/bash
# One model's answers to the cascade units on one A40 (online_settings.tex 4.2). Needs
# units_$STAGE.jsonl and inputs_$STAGE.json (made on the Mac by cascade_units.py) in $OUT and the
# models of cascade_setup.sbatch. A rerun with the same TAG continues where the last one stopped.
# Submit from ~/src/perfRDD:
#   MODEL=Qwen3-4B TAG=4b_test LIMIT=64 sbatch --time=00:20:00 experiments/cluster/cascade_generate.sbatch
#   MODEL=Qwen3-1.7B TAG=1p7b KEEP=1 sbatch --time=00:45:00 experiments/cluster/cascade_generate.sbatch
#   MODEL=Qwen3-4B TAG=4b KEEP=1 sbatch --time=01:00:00 experiments/cluster/cascade_generate.sbatch
#   MODEL=Qwen3-32B-AWQ TAG=32b DTYPE=auto sbatch --time=04:00:00 experiments/cluster/cascade_generate.sbatch
# In a full queue short jobs start sooner. An array splits the units into SHARDS parts, each with its
# own answers_$TAG_s<k>.jsonl, which cascade_grade.py reads together:
#   MODEL=Qwen3-32B-AWQ TAG=32b DTYPE=auto SHARDS=8 sbatch --array=0-7 --time=00:45:00 experiments/cluster/cascade_generate.sbatch
# The unquantized Qwen3-32B would need two A40s:  GPUS=2 ... sbatch --gpus=2 --mem=96G ...
#SBATCH --job-name=cascade_gen
#SBATCH --account=stats_dept1
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
: "${MODEL:?set MODEL, a directory name in \$POPQA_ROOT/models}" "${TAG:?set TAG}"
STAGE=${STAGE:-pilot}; LIMIT=${LIMIT:-0}; DTYPE=${DTYPE:-bfloat16}; GPUS=${GPUS:-1}; KEEP=${KEEP:-0}
MAX_TOKENS=${MAX_TOKENS:-1024}
POPQA_ROOT=${POPQA_ROOT:-/scratch/stats_dept_root/stats_dept1/zoudj/popqa}
OUT=${OUT:-$HOME/src/perfRDD/experiments/runs/cascade_$STAGE}
export HF_HOME="$POPQA_ROOT/hf_home" VLLM_CACHE_ROOT="$POPQA_ROOT/vllm_cache" HF_HUB_OFFLINE=1
module load python/3.12.1
extra=(); if [ "$KEEP" = 1 ]; then extra+=(--keep-logprobs); fi
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  extra+=(--shard "$SLURM_ARRAY_TASK_ID/${SHARDS:?set SHARDS to the array length}"); TAG=${TAG}_s$SLURM_ARRAY_TASK_ID
fi
{ echo "job $SLURM_JOB_ID on $(hostname), $(date -Is)"; echo "commit $(git -C ~/src/perfRDD rev-parse HEAD)";
  echo "model $MODEL, stage $STAGE, limit $LIMIT, tag $TAG, dtype $DTYPE, gpus $GPUS, max tokens $MAX_TOKENS";
  sha256sum "$OUT/units_$STAGE.jsonl" "$OUT/inputs_$STAGE.json";
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; } | tee -a "$OUT/provenance_$TAG.txt"
~/envs/llm/bin/python experiments/scripts/cascade_generate.py --inputs "$OUT/inputs_$STAGE.json" \
    --units "$OUT/units_$STAGE.jsonl" --model "$POPQA_ROOT/models/$MODEL" --out "$OUT/answers_$TAG.jsonl" \
    --dtype "$DTYPE" --gpus "$GPUS" --max-tokens "$MAX_TOKENS" --limit "$LIMIT" "${extra[@]}" \
    2> >(tr '\r' '\n' | grep -vE 'it/s|s/it' >&2)
echo GEN_DONE
