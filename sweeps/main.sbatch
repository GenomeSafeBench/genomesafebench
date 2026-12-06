#!/usr/bin/env bash
#SBATCH --job-name=gsb-main
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=scavenger
#SBATCH --partition=scavenger
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|v100|l40s|h200|rtxpro6000"
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-97%40
#SBATCH --output=logs/main-%A_%a.out
#SBATCH --error=logs/main-%A_%a.out
# 784 configs, CHUNK=8 -> 98 array tasks (0..97). Resumable: completed tags skipped.
set -uo pipefail
# Submit from the repository root (sbatch sweeps/main.sbatch); set PY to your Python.
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-python}
export PYTHONUNBUFFERED=1; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
CFG=sweeps/configs.tsv
CHUNK=8
START=$(( SLURM_ARRAY_TASK_ID * CHUNK + 1 ))
END=$(( START + CHUNK - 1 ))
echo "task $SLURM_ARRAY_TASK_ID -> lines $START..$END on $(hostname)"
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

for LN in $(seq $START $END); do
  ROW=$(sed -n "${LN}p" "$CFG"); [ -z "$ROW" ] && continue
  read -r MODEL DS PRIV CLIP NOISE SEED EPOCHS MAXC <<< "$ROW"
  TAG="${MODEL}__${DS}__${PRIV}__c${CLIP}__n${NOISE}__s${SEED}"
  if [ -f "results/runs/${TAG}.json" ]; then echo "skip $TAG"; continue; fi
  echo "--- run $TAG ---"
  $PY -m genomesafe.run --model "$MODEL" --dataset "$DS" --privacy "$PRIV" \
      --clip "$CLIP" --noise "$NOISE" --seed "$SEED" --epochs "$EPOCHS" \
      --batch 64 --max_cells "$MAXC" --out results/runs \
      || echo "RUN_ERROR $TAG"
done
echo "task $SLURM_ARRAY_TASK_ID done"
