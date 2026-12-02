#!/bin/bash
#SBATCH --job-name=fcr_svg_release
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:NVIDIAH200:1
#SBATCH --mem=96G
#SBATCH --time=12:00:00

# Submit with --chdir="$HOME/fcr_ws" and absolute --output/--error paths.
# Create log directories before sbatch; Slurm opens its logs before this script.
# Default: release standard, click_alarmclock/clean, 10 sequential shards on 1 GPU.
# Twelve hours is an allocation limit, not a guaranteed completion estimate.

# User workspace on the cluster. SBATCH directives cannot expand $HOME or ~.
set -euo pipefail
workspace="${FCR_WS:-$HOME/fcr_ws}"
repo="${EVAL_REPO:-$workspace/AW-SVG/aw-svg}"
base_env="$workspace/AW-0/envs-conda-test"
python="$base_env/bin/python"
cd "$repo"
export PATH="$base_env/bin:$PATH"
svg_env="$workspace/AW-SVG/envs-conda-svg"
export PYTHONPATH="$repo/src:$svg_env/lib/python3.10/site-packages"
export LD_LIBRARY_PATH="$svg_env/lib:$base_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="$workspace/AW-0/hf-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export AGENTICWAM_DEPLOY_DTYPE=bf16
export AGENTICWAM_FAST_JOINT=0 AGENTICWAM_TORCH_COMPILE=
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export AGENTICWAM_HYBRID_SITE="${EVAL_SITE:-$repo/configs/robotwin/site.yaml}"
unset AGENTICWAM_ATTENTION_PROBE
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo 'Submit a single job, without --array; benchmark manages the shards.' >&2
    exit 2
fi
export AGENTICWAM_SPARSE_ATTENTION=adaptive
export AGENTICWAM_SPARSE_SPATIAL_FRAMES="${SPARSE_SPATIAL_FRAMES:-1}"
export AGENTICWAM_SPARSE_TEMPORAL_RADIUS="${SPARSE_TEMPORAL_RADIUS:-1}"
export AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA="${SPARSE_KEEP_CROSS_CAMERA:-1}"
case "$AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA" in
    0|1) ;;
    *) echo 'SPARSE_KEEP_CROSS_CAMERA must be 0 or 1' >&2; exit 2 ;;
esac
export AGENTICWAM_SPARSE_JOINT_CAMERAS="${SPARSE_JOINT_CAMERAS:-0}"
case "$AGENTICWAM_SPARSE_JOINT_CAMERAS" in
    0|1) ;;
    *) echo 'SPARSE_JOINT_CAMERAS must be 0 or 1' >&2; exit 2 ;;
esac
export AGENTICWAM_SPARSE_TEMPORAL_EXCLUDE_CURRENT=0
export AGENTICWAM_SPARSE_SAMPLE_ROWS=24 AGENTICWAM_SPARSE_QUERY_CHUNK=128
export AGENTICWAM_SPARSE_SEED=0 AGENTICWAM_SPARSE_DENSE_STEPS=0 AGENTICWAM_SPARSE_DENSE_LAYERS=0
# No episode/shard/seed override by default: benchmark.yaml standard is authoritative.
# Current release: 100 episodes, 10 shards, seed_base=0 -> seeds 0..9.
# This is a task/protocol subset of the release suite, not the full 50-task suite.
tasks="${EVAL_TASKS:-${EVAL_TASK:-click_alarmclock}}"
protocols="${EVAL_PROTOCOLS:-clean}"
plan="${EVAL_PLAN:-standard}"
dry_run="${EVAL_DRY_RUN:-0}"
[[ "$dry_run" == 0 || "$dry_run" == 1 ]] || { echo 'EVAL_DRY_RUN must be 0 or 1' >&2; exit 2; }
# There is intentionally no EVAL_SEED override: seed_base comes from the release plan.
if [ -n "${EVAL_SEED:-}" ]; then
    echo 'Unset EVAL_SEED: release benchmark assigns seed_base + shard index.' >&2
    exit 2
fi
if [ "$dry_run" = 1 ]; then
    run="${SLURM_JOB_ID:-preview}"
else
    run="${SLURM_JOB_ID:?Submit through sbatch, or use EVAL_DRY_RUN=1 for a plan preview}"
fi
name="svg_release_${run}"
policy="agenticwam_svg_${run}_policy"
args=(wam --tasks "$tasks" --protocols "$protocols" --plan "$plan"
      --gpus 0 --per-gpu 1 --name "$name")
for key in EVAL_EPISODES EVAL_SHARDS; do
    value="${!key:-}"
    if [ -n "$value" ]; then
        [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "$key must be a positive integer" >&2; exit 2; }
        if [ "$key" = EVAL_EPISODES ]; then args+=(--episodes "$value"); else args+=(--shards "$value"); fi
    fi
done
if [ -n "${EVAL_CKPT:-}" ]; then args+=(--ckpt "$EVAL_CKPT"); fi
if [ "$dry_run" = 1 ]; then args+=(--dry-run); fi
# --launch-args must be last. Keep the original cluster Hydra path selection.
args+=(--launch-args --extra "paths=${EVAL_PATHS:-cluster}" "EVALUATION.policy_name=$policy")
echo "REPO=$repo SITE=$AGENTICWAM_HYBRID_SITE NAME=$name MODE=adaptive"
if [ "$AGENTICWAM_SPARSE_JOINT_CAMERAS" = 1 ]; then
    echo 'MASK_VERSION=joint_camera_v3 JOINT_CAMERAS=1 KEEP_CROSS_CAMERA=0 (effective)'
    echo 'Spatial time windows and temporal spatial neighborhoods apply across every camera.'
else
    echo "MASK_VERSION=cross_camera_v2 JOINT_CAMERAS=0 KEEP_CROSS_CAMERA=$AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA"
fi
if [ "$AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA" = 1 ] && [ "$AGENTICWAM_SPARSE_JOINT_CAMERAS" = 0 ]; then
    echo 'Cross-camera keys are retained. For 3 latent frames with 1 conditioned frame, S3 spatial is dense-equivalent.'
fi
echo "TASKS=$tasks PROTOCOLS=$protocols PLAN=$plan GPU=0 PER_GPU=1"
echo "BENCHMARK_DIR=$repo/evaluate_results/robotwin_benchmark/$name"
# Show resolved assets: launch.py can override HF_HOME and the Python via site.yaml.
"$python" -B - <<'PREFLIGHT'
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'robotwin'))
from hybrid_eval import config
site = config.site()
settings = config.eval_config('wam', site)
print('RESOLVED_SITE_AND_MODEL:', json.dumps({'site': {key: site.get(key) for key in ('python_bin', 'robotwin_root', 'aspire_root', 'hf_cache_policy', 'diffsynth_model_base', 'dataset_stats', 'code_model', 'robotwin_release_dir')}, 'wam': settings}, indent=2))
PREFLIGHT
if [ "$dry_run" = 1 ]; then
    exec "$python" -B scripts/eval_robotwin_release.py "${args[@]}"
fi
hostname
nvidia-smi
git log -1 --oneline
git status --short
export AGENTICWAM_SPARSE_LOG="$repo/runs/sparse_success/usage_${run}.jsonl"
export TMPDIR="$repo/runs/sparse_success/tmp_${run}"
mkdir -p "$TMPDIR"
echo "USAGE_LOG=$AGENTICWAM_SPARSE_LOG"
echo "SPATIAL_FRAMES=$AGENTICWAM_SPARSE_SPATIAL_FRAMES TEMPORAL_RADIUS=$AGENTICWAM_SPARSE_TEMPORAL_RADIUS"
"$python" -B scripts/check_sparse_attention.py --require-torch
# Release -> benchmark -> launch -> run_task; one GPU serializes the shards.
set +e
srun "$python" -B scripts/eval_robotwin_release.py "${args[@]}"
run_rc=$?
set -e
echo "RELEASE_EXIT_CODE=$run_rc"
if [ "$run_rc" -ne 0 ]; then exit "$run_rc"; fi

# report.py may display partial rates: independently require every planned shard.
"$python" -B - "$name" <<'AUDIT'
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
name = sys.argv[1]
folder = Path('evaluate_results/robotwin_benchmark') / name
manifest = json.loads((folder / 'manifest.json').read_text())
assert manifest['name'] == name
assert manifest['jobs'], 'Empty benchmark manifest'
cells = defaultdict(lambda: [0, 0, 0])
for job in manifest['jobs']:
    path = Path(job['results_dir']) / 'run_meta.json'
    meta = json.loads(path.read_text())
    result = meta.get('result') or {}
    assert meta['task'] == job['task'] and meta['seed'] == job['seed'], path
    assert meta['proto'] == job['task_config'] and meta['tag'] == job['tag'], path
    assert meta['ckpt'] == manifest['ckpt'], path
    assert meta.get('finished') and result.get('rc') == 0, (path, result)
    assert result.get('total') == job['episodes'], (path, result)
    success, total = result['success'], result['total']
    assert isinstance(success, int) and 0 <= success <= total, (path, result)
    cell = cells[(job['task'], job['protocol'])]
    cell[0] += success
    cell[1] += total
    cell[2] += 1
for (task, protocol), (success, total, shards) in sorted(cells.items()):
    print(f'COMPLETE_TASK_RESULT: {task}/{protocol} {success}/{total} => {success/total:.1%}; {shards} shards')
path = Path(os.environ['AGENTICWAM_SPARSE_LOG'])
assert path.is_file(), 'Missing sparse usage audit'
calls = changed = sparsified_heads = selected_heads = 0
retained = 0.0
joint_cameras = os.environ['AGENTICWAM_SPARSE_JOINT_CAMERAS'] == '1'
keep_cross_camera = os.environ['AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA'] == '1' and not joint_cameras
mask_version = 'joint_camera_v3' if joint_cameras else 'cross_camera_v2'
for line in path.open():
    row = json.loads(line)
    assert row['mode'] == 'adaptive', row
    assert row['mask_version'] == mask_version, 'Mixed or outdated mask audit'
    assert row['joint_cameras'] == joint_cameras, 'Joint-camera policy mismatch'
    assert row['keep_cross_camera'] == keep_cross_camera, 'Cross-camera policy mismatch'
    if row.get('replaced_queries', 0):
        calls += 1
        changed += row['max_output_change'] > 0
        n, sparse = row['selected_heads'], row['sparsified_heads']
        fraction = row['selected_video_key_fraction']
        assert 0 <= sparse <= n and n > 0, row
        assert 0 < fraction <= 1, row
        assert sparse > 0 or fraction == 1.0, row
        selected_heads += n
        sparsified_heads += sparse
        retained += n * fraction
assert calls, 'No attention output replacement calls observed'
print('SELECTED_SPARSE_HEADS:', sparsified_heads, '/', selected_heads)
print('MEAN_SELECTED_VIDEO_KEY_FRACTION:', retained / selected_heads)
if sparsified_heads:
    assert changed, 'Sparse heads selected but no actual output change observed'
    print('SPARSE_REPLACEMENT_AUDIT_OK:', calls, 'calls;', changed, 'changed')
else:
    print('DENSE_EQUIVALENT_SELECTION: all selected masks retain every video key; do not report as sparse success or speedup')
print('RELEASE_ALL_SHARDS_COMPLETE:', folder / 'manifest.json')
print('REPORT:', folder / 'report.md')
AUDIT
