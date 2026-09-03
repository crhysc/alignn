# Shared bootstrap, sourced by every script in task_runners/sbatch.
#
# Reads cluster.env, loads modules, activates the conda environment and
# exports the variables the underlying scripts read (ALIGNN_RUNS,
# ATOMBENCH_REPO, SCORE_ENV).  Sourcing this from an interactive shell is a
# perfectly good way to get the same environment by hand.

set -euo pipefail

CSP_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSP_REPO="$(cd "$CSP_HERE/.." && pwd)"

# shellcheck disable=SC1091
[ -f "$CSP_HERE/cluster.env" ] && source "$CSP_HERE/cluster.env"

if [ -n "${CSP_MODULES:-}" ] && command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    module load ${CSP_MODULES}
fi

# The data-preparation tasks are pure crystallography -- prepare_data.py and
# prepare_alex_data.py import pymatgen and jarvis-tools and no torch at all --
# so they need the SCORING environment, where pymatgen deliberately lives.  The
# training environment does not have it, and putting it there would risk the
# numpy/pandas pins of a working torch install for no benefit.  A data sbatch
# says so by exporting CSP_WANT_SCORE_ENV=1 before sourcing this file; the
# switch happens here because cluster.env is sourced above and would otherwise
# overwrite any CSP_ENV the caller set.
if [ "${CSP_WANT_SCORE_ENV:-0}" = "1" ] && [ -n "${CSP_SCORE_ENV:-}" ]; then
    CSP_ENV="$CSP_SCORE_ENV"
fi

if [ -n "${CSP_ENV:-}" ]; then
    if [ -x "$CSP_ENV/bin/python" ]; then
        # Activate by PATH, not `conda activate`.  A conda on PATH is not
        # necessarily runnable where the job lands: on a heterogeneous cluster
        # the submit host and the compute node can differ in architecture (here
        # the login/CPU nodes are x86_64 and the GPU nodes aarch64), and the
        # x86_64 conda launcher simply fails to execute on the GPU node.  A
        # prefix env needs nothing from conda at run time anyway.
        export PATH="$CSP_ENV/bin:$PATH"
        export CONDA_PREFIX="$CSP_ENV"
    else
        # shellcheck disable=SC1091
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "$CSP_ENV"
    fi
fi

# score.sh switches to this environment itself, if it is set.
export SCORE_ENV="${CSP_SCORE_ENV:-}"
[ -n "${CSP_ATOMBENCH_REPO:-}" ] && export ATOMBENCH_REPO="$CSP_ATOMBENCH_REPO"
export ALIGNN_RUNS="${CSP_RUNS:-$CSP_REPO/runs}"
export PYTHONUNBUFFERED=1

if [ -n "${CSP_PRE_RUN_HOOK:-}" ]; then
    eval "$CSP_PRE_RUN_HOOK"
fi

cd "$CSP_REPO"

echo "repo:      $CSP_REPO"
echo "runs:      $ALIGNN_RUNS"
echo "python:    $(command -v python)"
echo "host:      $(hostname)"
echo "job:       ${SLURM_JOB_ID:-none} array element ${SLURM_ARRAY_TASK_ID:-none}"
