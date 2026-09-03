#!/usr/bin/env bash
# Run symmetrize_predictions.py in an environment that has pymatgen.
#
#   bash scripts/atombench/symmetrize.sh --csv in.csv --out out.csv --symprec 0.1
#
# Exists for the same reason score.sh does, and switches environments the same
# way.  symmetrize_predictions.py imports pymatgen, which in a two-environment
# setup lives in the SCORING environment, not the training one -- but the task
# runner invokes every stage as a bare `python`, which resolves to whichever
# environment the job activated, i.e. the training one.  Calling the script
# directly from a task therefore fails with ModuleNotFoundError on any site
# that keeps the two apart, which is the arrangement the README recommends
# (AtomBench's dependencies pin numpy==1.19.5 / pandas==1.2.4 and would wreck
# a working torch install).
#
#   SCORE_ENV   conda environment to switch into; unset means "use the
#               current one", which is correct for a single-environment site.
#
# Every argument is forwarded unchanged, so --sweep works too.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

if [ -n "${SCORE_ENV:-}" ]; then
    if [ -x "$SCORE_ENV/bin/python" ]; then
        # PATH activation, not `conda activate`: on a heterogeneous cluster the
        # conda launcher may be built for a different architecture than the
        # node running this.  A prefix env needs nothing from conda at runtime.
        export PATH="$SCORE_ENV/bin:$PATH"
        export CONDA_PREFIX="$SCORE_ENV"
    else
        # shellcheck disable=SC1091
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "$SCORE_ENV"
    fi
fi

exec python -u "$HERE/symmetrize_predictions.py" "$@"
