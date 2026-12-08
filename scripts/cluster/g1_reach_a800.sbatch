#!/bin/bash
#SBATCH --job-name=g1-reach-stability
#SBATCH --partition=gpuA800
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=7:00:00
#SBATCH --exclude=g02n03,g04n05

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
gpus_per_node=4
workers=$((SLURM_JOB_NUM_NODES * gpus_per_node))

if [[ "$workers" != 8 || $((num_envs % workers)) != 0 ]]; then
  echo "Expected eight workers and an even share of $num_envs environments." >&2
  exit 2
fi
printf 'commit=%s archive=%s sha256=%s\n' "$commit" "$archive" "$archive_sha256"
printf '%s  %s\n' "$archive_sha256" "$archive" | sha256sum --check --strict
mkdir -p -- "$(dirname -- "$job_dir")"
mkdir -- "$job_dir" "$code_dir"
tar -xf "$archive" -C "$code_dir"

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
export MUJOCO_GL=egl UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export MJLAB_TRAIN_LOG_DIR="$job_dir/train"
export WARP_CACHE_PATH="$job_dir/warp"
export NCCL_DEBUG=WARN
master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
master_port=$((20000 + SLURM_JOB_ID % 20000))
envs_per_worker=$((num_envs / workers))
echo "nodes=$SLURM_JOB_NODELIST workers=$workers envs_per_worker=$envs_per_worker total_envs=$num_envs max_iterations=5000"
cd "$job_dir"
srun --label --kill-on-bad-exit=1 --ntasks="$SLURM_JOB_NUM_NODES" \
  --ntasks-per-node=1 --gres="gpu:$gpus_per_node" --gpu-bind=none \
  --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  "$venv/bin/python" -u -m torch.distributed.run \
  --nnodes="$SLURM_JOB_NUM_NODES" --nproc-per-node="$gpus_per_node" \
  --rdzv-backend=c10d --rdzv-endpoint="$master_addr:$master_port" \
  --rdzv-id="$SLURM_JOB_ID" --max-restarts=0 \
  "$code_dir/src/mjlab/scripts/train.py" Mjlab-ReachAmp-Sparse-Flat-Unitree-G1 \
  --gpu-ids all --env.scene.num-envs "$envs_per_worker" \
  --agent.max-iterations 5000 --agent.logger tensorboard \
  --agent.run-name "g1_reach_stability_$SLURM_JOB_ID" --agent.upload-model False
