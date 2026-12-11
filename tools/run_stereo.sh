#!/usr/bin/env bash
# Repeated stereo runs on the NEU isec sequence: pairs 1+3 (0.33 m baseline) and 0+4 (0.66 m baseline).
# Real-time playback is kept; both pairs run in parallel per repetition. Outputs go to results/runs/.
# Usage: run_stereo.sh [REPS=5]
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ORB=$ROOT/ORB_SLAM3
DATA=$ROOT/../datasets
REPS=${1:-5}

for pair in "1 3" "0 4"; do
  python3 "$ROOT/tools/stereo_setup.py" $pair > /dev/null || exit 1
done

for rep in $(seq 1 "$REPS"); do
  for pair in "1 3" "0 4"; do
    set -- $pair
    name=cam$1_cam$2
    out=$ROOT/results/runs/stereo_${name}_run$rep
    D=$DATA/neu_converted/stereo_$name
    mkdir -p "$out"
    (cd "$out" && "$ORB/Examples/Stereo/stereo_euroc" "$ORB/Vocabulary/ORBvoc.txt" \
      "$ORB/Examples/Stereo/NEU_stereo_$name.yaml" "$D" "$D/times.txt" > run.log 2>&1; echo "exit=$?" >> run.log) &
  done
  wait
  echo "stereo rep $rep done $(date +%T)"
done
