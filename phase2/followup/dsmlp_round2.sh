#!/bin/bash
# Second CPU batch: E3 on the conv VAE (implementation B), its sample quality, real-bug replay, check cost.
#   launch-scipy-ml.sh -W ECE285_FA26_002 -c 4 -m 8 -B -- /bin/bash "$HOME/private/ECE 285/ece285-objective-testing/phase2/followup/dsmlp_round2.sh" [run-id]
set -u
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
RUN_ID=${1:-round2_01}
cd "$(dirname "$0")/../.." || exit 1
PY=/opt/conda/bin/python
OUT="phase2/results/followup/$RUN_ID"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "=== start $(date) on $(hostname), commit $(git rev-parse --short HEAD)" | tee -a "$LOG"
step() { local name=$1; shift; echo "=== $name $(date +%T)" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== $name exit $?" | tee -a "$LOG"; }
step tests $PY -m pytest phase2/followup/test_followup.py phase2/e3/test_e3.py phase2/e2/test_e2.py -q
step e3_convb $PY phase2/e3/run_e3.py --run-id e3_convb_cpu_01 --implementation b --beta-sweep
step e3_convb_summary $PY phase2/e3/summarize_e3.py phase2/results/e3/e3_convb_cpu_01
step a5a_a6_convb $PY phase2/followup/gmm_fid.py --e3-run phase2/results/e3/e3_convb_cpu_01 --out "$OUT/convb_gmm_fid"
step r1_real_bugs $PY phase2/followup/realbugs.py --out "$OUT"
step c2_cost $PY phase2/followup/cost.py --out "$OUT"
{
  echo "# Follow-up round 2: $RUN_ID"; echo; echo "Commit $(git rev-parse HEAD), finished $(date)."
  for f in phase2/results/e3/e3_convb_cpu_01/e3_report.md "$OUT/convb_gmm_fid/a5a_a6_gmm_fid.md" "$OUT/r1_real_bugs.md" "$OUT/c2_check_cost.md"; do
    echo; if [ -f "$f" ]; then sed 's/^#/##/' "$f"; else echo "## $f: missing (see run.log)"; fi
  done
} > "$OUT/round2_report.md"
echo "=== end $(date)" | tee -a "$LOG"
