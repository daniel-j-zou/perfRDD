#!/bin/bash
# Draw the units of a stage and retrieve the top 5 BM25 passages for each (online_settings.tex 4.1).
# Submit from ~/src/perfRDD:  STAGE=pilot sbatch experiments/cluster/popqa_bm25.sbatch
#SBATCH --job-name=popqa_bm25
#SBATCH --account=stats_dept1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
STAGE=${STAGE:-pilot}
POPQA_ROOT=${POPQA_ROOT:-/scratch/stats_dept_root/stats_dept1/zoudj/popqa}
OUT=${OUT:-$HOME/src/perfRDD/experiments/runs/popqa_$STAGE}
INDEX=$(ls -d "$POPQA_ROOT"/index/lucene-inverted.wikipedia-dpr-100w.*/ | head -1)
mkdir -p "$OUT"
module load python/3.12.1 openjdk/21.0.13
PY=~/envs/bm25/bin/python
{ echo "job $SLURM_JOB_ID on $(hostname), $(date -Is)"; echo "commit $(git -C ~/src/perfRDD rev-parse HEAD)";
  echo "stage $STAGE, index $INDEX"; } > "$OUT/provenance_bm25.txt"
$PY experiments/scripts/popqa_units.py --popqa "$POPQA_ROOT/data/test.tsv" --stage "$STAGE" --out "$OUT/units_$STAGE.jsonl"
$PY experiments/scripts/popqa_bm25.py --units "$OUT/units_$STAGE.jsonl" --index "$INDEX" \
    --out "$OUT/passages_$STAGE.jsonl" --k 5 --threads "$SLURM_CPUS_PER_TASK" 2>&1 | tee -a "$OUT/provenance_bm25.txt"
echo BM25_DONE
