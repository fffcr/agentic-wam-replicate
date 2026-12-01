#!/bin/bash
#SBATCH --job-name=fcr_svg_success
#SBATCH --chdir=/public/home/terrypei/fcr_ws
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:NVIDIAH200:1
#SBATCH --mem=96G
#SBATCH --time=12:00:00

# One SVG-adaptive run: 20 complete episodes in one task, evaluated sequentially.
# Create runs/sparse_success/logs and pass absolute --output/--error on submission.
set -eo pipefail
repo=/public/home/terrypei/fcr_ws/AW-SVG/aw-svg
svg_env=/public/home/terrypei/fcr_ws/AW-SVG/envs-conda-svg
base_env=/public/home/terrypei/fcr_ws/AW-0/envs-conda-test
python="$base_env/bin/python"
cd "$repo"

export PATH="$base_env/bin:$PATH"
export PYTHONPATH="$repo/src:$svg_env/lib/python3.10/site-packages"
export LD_LIBRARY_PATH="$svg_env/lib:$base_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/public/home/terrypei/fcr_ws/AW-0/hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export AGENTICWAM_DEPLOY_DTYPE=bf16
export AGENTICWAM_FAST_JOINT=0 AGENTICWAM_TORCH_COMPILE=
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
unset AGENTICWAM_ATTENTION_PROBE

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "Submit as a single job, without --array."
    exit 2
fi
export AGENTICWAM_SPARSE_ATTENTION=adaptive
export AGENTICWAM_SPARSE_SPATIAL_FRAMES="${SPARSE_SPATIAL_FRAMES:-1}"
export AGENTICWAM_SPARSE_TEMPORAL_RADIUS="${SPARSE_TEMPORAL_RADIUS:-1}"
export AGENTICWAM_SPARSE_TEMPORAL_EXCLUDE_CURRENT=0
export AGENTICWAM_SPARSE_SAMPLE_ROWS=24 AGENTICWAM_SPARSE_QUERY_CHUNK=128
export AGENTICWAM_SPARSE_SEED=0 AGENTICWAM_SPARSE_DENSE_STEPS=0 AGENTICWAM_SPARSE_DENSE_LAYERS=0
run="${SLURM_JOB_ID:?Run this script through sbatch}"
export AGENTICWAM_SPARSE_LOG="$repo/runs/sparse_success/usage_${run}.jsonl"
export TMPDIR="$repo/runs/sparse_success/tmp_${run}"
mkdir -p "$TMPDIR"
task="${EVAL_TASK:-click_alarmclock}"
episodes=20
eval_seed="${EVAL_SEED:-0}"
tag="svg_success_${run}_${AGENTICWAM_SPARSE_ATTENTION}"
policy="agenticwam_svg_${run}_policy"
log="$repo/runs/eval_logs/${tag}_${task}_s${eval_seed}.log"

hostname
nvidia-smi
git log -1 --oneline
git status --short
echo "MODE=$AGENTICWAM_SPARSE_ATTENTION TASK=$task EPISODES=$episodes SEED=$eval_seed"
echo "SPATIAL_FRAMES=$AGENTICWAM_SPARSE_SPATIAL_FRAMES TEMPORAL_RADIUS=$AGENTICWAM_SPARSE_TEMPORAL_RADIUS"
echo "USAGE_LOG=$AGENTICWAM_SPARSE_LOG"
echo "INFERENCE_LOG=$log"

# Numerical checks run on CPU before loading any checkpoint or simulator.
"$python" -B scripts/check_sparse_attention.py --require-torch

set +e
srun "$python" -B robotwin/hybrid_eval/launch.py \
    --config wam --mode wam --task "$task" --proto demo_clean \
    --episodes "$episodes" --seed "$eval_seed" --shard-gpu 0 \
    --tag "$tag" --no-render --extra paths=cluster \
    "EVALUATION.policy_name=$policy"
run_rc=$?
set -e
echo "ROLLOUT_EXIT_CODE=$run_rc"
if [ -f "$log" ]; then tail -n 80 "$log"; fi

"$python" -B - "$tag" "$task" "$episodes" "$eval_seed" <<'PY'
import json
import os
import sys
from collections import Counter
from pathlib import Path
mode = os.environ["AGENTICWAM_SPARSE_ATTENTION"]
path = Path(os.environ["AGENTICWAM_SPARSE_LOG"])
assert path.is_file(), "Missing sparse usage audit: cannot validate experiment"
choices, changed, count = Counter(), 0, 0
for line in path.open():
    row = json.loads(line)
    assert row["mode"] == mode == "adaptive"
    if row.get("replaced_queries", 0):
        count += 1
        changed += row["max_output_change"] > 0
        choices.update(str(head) for batch in row["head_patterns"] for head in batch)
assert count and changed, "No actual output replacement observed"
print("SPARSE_REPLACEMENT_AUDIT_OK:", count, "calls; changed:", changed,
      "; head choices (0=spatial, 1=temporal):", dict(choices))

tag, task, requested, seed = sys.argv[1:]
pattern = f"*/{tag}_{task}_g0_s{seed}/{task}/run_meta.json"
matches = list((Path.cwd()/"evaluate_results/robotwin").glob(pattern))
assert len(matches) == 1, f"Expected one completed run record, found {matches}"
meta = json.loads(matches[0].read_text())
result = meta.get("result") or {}
assert result.get("rc") == 0, f"Evaluation process failed: {result}"
assert result.get("total") == int(requested) == 20, f"Incomplete run: {result}"
success = result["success"]
assert 0 <= success <= 20, f"Invalid success count: {success}"
print(f"SVG_COMPLETE_20_EPISODES: {success}/20 => {success/20:.1%}")
print("RESULT_METADATA:", matches[0])
PY
exit "$run_rc"
