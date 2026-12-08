#!/bin/bash
#SBATCH --job-name=g1-reach-stability-single
#SBATCH --partition=gpuA800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=7:00:00
#SBATCH --exclude=g02n03,g04n05,g02n05

set -euo pipefail
umask 077

if [[ $# != 3 ]]; then
  echo "Usage: sbatch $0 <commit> <shared archive> <sha256>" >&2
  exit 2
fi
commit=$1
archive=$2
archive_sha256=$3
base="$HOME/scut-2026-mymjlab"
venv="$base/mymjlab/.venv"
ufo_data_root="$base/ufo-g1-balls/data-prep-4f1a6f6"
ufo_python="$base/ufo-quad/code/.venv/bin/python"
lafan_file=lafan_g1_no_dance_balls_10s.pkl
job_dir="$base/mjlab-g1-reach/runs/$SLURM_JOB_ID"
code_dir="$job_dir/code"
num_envs=4096

printf 'commit=%s archive=%s sha256=%s\n' "$commit" "$archive" "$archive_sha256"
printf '%s  %s\n' "$archive_sha256" "$archive" | sha256sum --check --strict
mkdir -p -- "$(dirname -- "$job_dir")"
mkdir -- "$job_dir" "$code_dir"
tar -xf "$archive" -C "$code_dir"

export MUJOCO_GL=egl UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_CACHE_PATH="$job_dir/warp"
"$venv/bin/python" -u - <<'PY'
import torch

if torch.cuda.device_count() != 1 or "A800" not in torch.cuda.get_device_name(0):
    raise RuntimeError("Expected one visible A800 for the single-GPU experiment.")
torch.zeros(1, device="cuda")
torch.cuda.synchronize()
print(f"[CUDA preflight] OK ({torch.cuda.get_device_name(0)}, torch CUDA {torch.version.cuda})")
PY

export MJLAB_G1_REACH_MOTIONS="$job_dir/lafan.npz"
(
  cd "$ufo_data_root/processed"
  awk -v file="$lafan_file" '$2 == "./" file || $2 == file' processed.sha256 |
    sha256sum --check --strict
)
"$ufo_python" -u "$code_dir/scripts/convert_g1_lafan_reach.py" \
  "$ufo_data_root/processed/$lafan_file" "$MJLAB_G1_REACH_MOTIONS" \
  --ufo-g1-xml "$ufo_data_root/code/ufo/data/robots/g1/g1_29dof.xml"

# The archive contains mjlab and the exact pinned RSL-RL submodule.
export PYTHONPATH="$code_dir/src:$code_dir/src/rsl_rl${PYTHONPATH:+:$PYTHONPATH}"
echo "node=$SLURM_JOB_NODELIST gpu_count=1 num_envs=$num_envs max_iterations=5000"
cd "$job_dir"
"$venv/bin/python" -u "$code_dir/src/mjlab/scripts/train.py" \
  Mjlab-ReachAmp-Sparse-Flat-Unitree-G1 --env.scene.num-envs "$num_envs" --agent.seed 42 \
  --agent.max-iterations 5000 --agent.logger tensorboard \
  --agent.run-name "g1_reach_stability_$SLURM_JOB_ID" --agent.upload-model False
