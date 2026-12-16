#!/bin/bash
# Models for the model-cascade pilot (manuscript online_settings.tex, Section 4.2), 31.5 GB, all
# Apache 2.0, to scratch next to Qwen3-8B. Submit only after the author has approved the downloads.
# Uses the environments of popqa_setup.sbatch (~/envs/bm25 for the download tool, ~/envs/llm).
# Submit from ~/src/perfRDD:  sbatch experiments/cluster/cascade_setup.sbatch
#SBATCH --job-name=cascade_setup
#SBATCH --account=stats_dept1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.log
set -euo pipefail
POPQA_ROOT=${POPQA_ROOT:-/scratch/stats_dept_root/stats_dept1/zoudj/popqa}
export HF_HOME="$POPQA_ROOT/hf_home"
module load python/3.12.1
# does this vLLM still read AWQ weights? (checked before the large download)
~/envs/llm/bin/python - <<'PY'
from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS as M
assert "awq" in M, f"no AWQ support: {sorted(M)}"
print("AWQ supported")
PY
get() {  # repository, revision, expected gigabytes of weights
  dir="$POPQA_ROOT/models/${1#*/}"
  ~/envs/bm25/bin/hf download "$1" --revision "$2" --local-dir "$dir" > /dev/null
  echo "$1 $2 $(du -sh "$dir" | cut -f1), weights $(cat "$dir"/*.safetensors | wc -c) bytes, expected about $3 GB, $(date -Is)"
}
get Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e 4.06
get Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c 8.04
get Qwen/Qwen3-32B-AWQ 0499c3ac83fdef8810b907a23894ba91e95eddd8 19.33
du -sh "$POPQA_ROOT"/models/*
echo SETUP_DONE
