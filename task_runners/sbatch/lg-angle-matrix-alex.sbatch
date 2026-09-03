#!/usr/bin/env bash
#SBATCH --job-name=csp-lg-angle-matrix-alex
#SBATCH --output=task_runners/logs/%x-%A_%a.out
#SBATCH --error=task_runners/logs/%x-%A_%a.err
#SBATCH --array=0-0
#SBATCH --time=36:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#
# Line graph x bond-angle diffusion, crossed 2x2.
# Split: Alexandria DS-A/B (6603/825/825), 1 seed
# reproduces: Table 3 (tab:inverse_ablation), extended to cross both factors
#
# 4 array element(s) at the default seeds. Needs, in order: data-alex.
#
# The four cells come from alignn.inverse.ablations.MATRIX. The task declares
# select_on="structural", so every cell selects best_model.pt on the
# lattice+coordinate loss -- the part all four share. Do not override that
# with --select-on total unless you mean to break the comparison.
#
# Account, partition, QoS, constraint and the exact --gres come from
# task_runners/cluster.env, applied by submit.sh, which also resizes the array
# to match the seeds actually requested:
#
#     bash task_runners/submit.sh lg-angle-matrix-alex --seeds 0
#
# The walltime above is a placeholder and has not been measured on any
# particular machine. Generation, not training, dominates: price it with the
# harness's 20_pilot.sh before trusting this number.
#

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source task_runners/common.sh

# shellcheck disable=SC2086  # CSP_RUN_ARGS is a deliberate word-split
python task_runners/run_task.py lg-angle-matrix-alex \
    --unit "${SLURM_ARRAY_TASK_ID:-0}" \
    ${CSP_RUN_ARGS:-}
