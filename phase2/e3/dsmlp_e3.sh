#!/bin/bash
# DSMLP batch job for E3. Submit from the datahub login node with:
#   launch-scipy-ml.sh -W ECE285_FA26_002 -g 1 -v 1080ti -B -- /bin/bash "$HOME/private/ECE 285/ece285-objective-testing/phase2/e3/dsmlp_e3.sh"
# Usage inside the pod: bash phase2/e3/dsmlp_e3.sh [run-id]
set -u
# DSMLP pods report the host's cores (e.g. 256), not the pod's CPU limit; pin the thread count to it.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
RUN_ID=${1:-e3_main_01}
cd "$(dirname "$0")/../.." || exit 1
LOG="$RUN_ID.log"
echo "=== batch start $(date) on $(hostname)" >> "$LOG"
/opt/conda/bin/python phase2/e3/run_e3.py --run-id "$RUN_ID" --beta-sweep >> "$LOG" 2>&1
status=$?
if [ $status -eq 0 ]; then
  /opt/conda/bin/python phase2/e3/summarize_e3.py "phase2/results/e3/$RUN_ID" >> "$LOG" 2>&1
  status=$?
fi
echo "=== batch end $(date) exit $status" >> "$LOG"
exit $status
