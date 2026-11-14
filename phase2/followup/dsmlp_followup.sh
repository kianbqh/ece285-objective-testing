#!/bin/bash
# Group A follow-up experiments on a DSMLP CPU pod. Submit from the datahub login node with:
#   launch-scipy-ml.sh -W ECE285_FA26_002 -c 4 -m 8 -B -- /bin/bash "$HOME/private/ECE 285/ece285-objective-testing/phase2/followup/dsmlp_followup.sh" [run-id] [e3-run-id]
# Needs the E1 results (phase2/results/e1/*/e1.jsonl, phase2/results/e1_sweep/sweep_01) and a finished E3 run.
set -u
# DSMLP pods report the host's cores (e.g. 256), not the pod's CPU limit; pin the thread count to it.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
RUN_ID=${1:-followup_01}
E3_RUN=${2:-e3_cpu_01}
cd "$(dirname "$0")/../.." || exit 1
PY=/opt/conda/bin/python
OUT="phase2/results/followup/$RUN_ID"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "=== start $(date) on $(hostname), commit $(git rev-parse --short HEAD)" | tee -a "$LOG"
step() {  # name, command...: run one experiment, keep going if it fails
  local name=$1; shift
  echo "=== $name $(date +%T)" | tee -a "$LOG"
  "$@" >> "$LOG" 2>&1
  local code=$?
  echo "=== $name exit $code" | tee -a "$LOG"
}
step tests $PY -m pytest phase2/followup/test_followup.py phase2/e3/test_e3.py -q
step a1_ablation $PY phase2/followup/ablation.py --out "$OUT"
step a2_baselines $PY phase2/followup/baselines.py --out "$OUT"
step a4_diagnosis $PY phase2/followup/diagnose.py --out "$OUT"
step a3_floor $PY phase2/followup/floor.py --out "$OUT"
step a5a_a6_gmm_fid $PY phase2/followup/gmm_fid.py --e3-run "phase2/results/e3/$E3_RUN" --out "$OUT"
step a5b_fix_at_k $PY phase2/followup/fix_at_k.py --out "$OUT"
{
  echo "# Follow-up experiments: $RUN_ID"
  echo
  echo "Commit $(git rev-parse HEAD), E3 run $E3_RUN, finished $(date)."
  for f in a1_ablation a2_generic_baselines a4_diagnosis a3_detection_floor a5a_a6_gmm_fid a5b_fix_at_k; do
    echo
    if [ -f "$OUT/$f.md" ]; then sed 's/^#/##/' "$OUT/$f.md"; else echo "## $f: missing (see run.log)"; fi
  done
} > "$OUT/followup_report.md"
echo "=== end $(date)" | tee -a "$LOG"
