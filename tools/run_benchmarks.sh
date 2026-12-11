#!/usr/bin/env bash
# Repeated monocular runs: EuRoC MH01-05 (N repetitions, 5 sequences in parallel) then NEU isec cam0.
# Real-time playback is kept, so tracking behaviour matches a normal run. Outputs go to results/runs/.
# Usage: run_benchmarks.sh [EUROC_REPS=5] [NEU_LAST_REP=1] [NEU_FIRST_REP=1]
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ORB=$ROOT/ORB_SLAM3
DATA=$ROOT/../datasets
REPS=${1:-5}
NEU_LAST=${2:-1}
NEU_FIRST=${3:-1}
declare -A DIR=([MH01]=MH_01_easy [MH02]=MH_02_easy [MH03]=MH_03_medium [MH04]=MH_04_difficult [MH05]=MH_05_difficult)

for rep in $(seq 1 "$REPS"); do
  for s in MH01 MH02 MH03 MH04 MH05; do
    out=$ROOT/results/runs/euroc_${s}_run$rep
    mkdir -p "$out"
    (cd "$out" && "$ORB/Examples/Monocular/mono_euroc" "$ORB/Vocabulary/ORBvoc.txt" \
      "$ORB/Examples/Monocular/EuRoC.yaml" "$DATA/euroc/${DIR[$s]}" \
      "$ORB/Examples/Monocular/EuRoC_TimeStamps/$s.txt" > run.log 2>&1; echo "exit=$?" >> run.log) &
  done
  wait
  echo "euroc rep $rep done $(date +%T)"
done

for rep in $(seq "$NEU_FIRST" "$NEU_LAST"); do
  out=$ROOT/results/runs/neu_cam0_run$rep
  D=$DATA/neu_converted/isec_cam0
  mkdir -p "$out"
  (cd "$out" && "$ORB/Examples/Monocular/mono_euroc" "$ORB/Vocabulary/ORBvoc.txt" \
    "$ORB/Examples/Monocular/NEU_cam0.yaml" "$D" "$D/times.txt" > run.log 2>&1; echo "exit=$?" >> run.log)
  echo "neu rep $rep done $(date +%T)"
done
