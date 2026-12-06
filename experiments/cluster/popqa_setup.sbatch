#!/bin/bash
# Environments and downloads for the adaptive-retrieval pool (manuscript online_settings.tex,
# Section 4.1). Author's approval of the downloads and of scratch storage: 2026-12-06.
#   ~/envs/bm25  : Pyserini 2.5.0 without its optional dependencies (BM25 over the JVM),
#                  plus huggingface_hub for the downloads
#   ~/envs/llm   : vLLM (with PyTorch), installed with uv: pip backtracked for over ten minutes
#                  through vLLM's dependency versions without installing anything (job 382408)
#   $POPQA_ROOT  : Qwen/Qwen3-8B, akariasai/PopQA test.tsv, the Pyserini wikipedia-dpr-100w index
# A40 nodes (2026-12-06): driver 595.71.05 (CUDA 13.2), RHEL 8.10, glibc 2.28.
# Submit from ~/src/perfRDD:  sbatch experiments/cluster/popqa_setup.sbatch
#SBATCH --job-name=popqa_setup
#SBATCH --account=stats_dept1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
POPQA_ROOT=${POPQA_ROOT:-/scratch/stats_dept_root/stats_dept1/zoudj/popqa}
mkdir -p "$POPQA_ROOT"/{models,data,index,pip_cache,uv_cache}
export PIP_CACHE_DIR="$POPQA_ROOT/pip_cache" UV_CACHE_DIR="$POPQA_ROOT/uv_cache" UV_LINK_MODE=copy
export HF_HOME="$POPQA_ROOT/hf_home"
module load python/3.12.1 openjdk/21.0.13
echo "node $(hostname); $(python3 --version); $(java -version 2>&1 | head -1); $(date -Is)"

# 1. BM25 environment (pyjnius, numpy, pandas, tqdm, requests; no torch) and the download tool
if [ ! -x ~/envs/bm25/bin/python ]; then python3 -m venv ~/envs/bm25; fi
~/envs/bm25/bin/pip install -q --upgrade pip
~/envs/bm25/bin/pip install -q --no-deps pyserini==2.5.0
~/envs/bm25/bin/pip install -q pyjnius numpy pandas tqdm requests pyyaml huggingface_hub
~/envs/bm25/bin/pip freeze > "$POPQA_ROOT/bm25_freeze.txt"

# 2. BM25 index (Pyserini prebuilt wikipedia-dpr-100w, Lucene 10.4.0, 21,015,324 passages), in the background
TAR=lucene-inverted.wikipedia-dpr-100w.20260508.deb4c7b.tar
MD5=1ef94a97f2ac418577d1e6a9ecf44806
(
  cd "$POPQA_ROOT/index"
  if ! ls -d lucene-inverted.wikipedia-dpr-100w.*/ >/dev/null 2>&1; then
    curl -sS -L -C - -o "$TAR" "https://rgw.cs.uwaterloo.ca/pyserini/indexes/lucene/$TAR"
    echo "$MD5  $TAR" | md5sum -c -
    tar xf "$TAR" && rm -f "$TAR"
  fi
  echo "index done $(date -Is)"
) > "$POPQA_ROOT/index_download.log" 2>&1 &
IDX=$!

# 3. Model and data from Hugging Face
~/envs/bm25/bin/hf download Qwen/Qwen3-8B --local-dir "$POPQA_ROOT/models/Qwen3-8B" > /dev/null
~/envs/bm25/bin/hf download akariasai/PopQA test.tsv --repo-type dataset --local-dir "$POPQA_ROOT/data" > /dev/null
~/envs/bm25/bin/python - <<EOF
from huggingface_hub import HfApi
api = HfApi()
print("Qwen3-8B revision", api.model_info("Qwen/Qwen3-8B").sha)
print("PopQA revision", api.dataset_info("akariasai/PopQA").sha)
EOF
echo "HF downloads done $(date -Is)"

# 4. vLLM environment, with uv
if [ ! -x ~/envs/llm/bin/python ]; then python3 -m venv ~/envs/llm; fi
~/envs/llm/bin/pip install -q uv
~/envs/llm/bin/uv pip install --python ~/envs/llm/bin/python vllm
~/envs/llm/bin/uv pip freeze --python ~/envs/llm/bin/python > "$POPQA_ROOT/llm_freeze.txt"
~/envs/llm/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "vLLM done $(date -Is)"

wait $IDX
cat "$POPQA_ROOT/index_download.log"
ls -la "$POPQA_ROOT/index" "$POPQA_ROOT/models/Qwen3-8B" "$POPQA_ROOT/data"
du -sh "$POPQA_ROOT"/* ~/envs/llm ~/envs/bm25
echo SETUP_DONE
