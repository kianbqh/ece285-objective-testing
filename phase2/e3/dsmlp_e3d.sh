#!/bin/bash
# GPU batch job for the DDPM behavior study (E3-D). Resumable: re-submit the same run ID to continue.
#   launch-scipy-ml.sh -W ECE285_FA26_002 -g 1 -v 1080ti -B -- /bin/bash "$HOME/private/ECE 285/ece285-objective-testing/phase2/e3/dsmlp_e3d.sh" [run-id]
# Two pods (e.g. -W ECE285_FA26_002 and -W ECE284_FA26_001) can run the same run ID at once: runs are claimed
# one at a time, and each pod writes its own log, $RUN_ID.<pod>.log.
set -u
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
RUN_ID=${1:-e3d_01}
cd "$(dirname "$0")/../.." || exit 1
PY=/opt/conda/bin/python
LOG="$RUN_ID.$(hostname).log"
echo "=== start $(date) on $(hostname), commit $(git rev-parse --short HEAD)" >> "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$LOG" 2>&1
[ -e "phase2/results/e3d/${RUN_ID}_pilot/runs.jsonl" ] || $PY phase2/e3/ddpm_behavior.py --run-id "${RUN_ID}_pilot" --pilot >> "$LOG" 2>&1
$PY phase2/e3/ddpm_behavior.py --run-id "$RUN_ID" >> "$LOG" 2>&1
$PY phase2/e3/summarize_e3d.py "phase2/results/e3d/$RUN_ID" >> "$LOG" 2>&1
echo "=== end $(date) exit $?" >> "$LOG"
