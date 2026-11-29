#!/usr/bin/env bash
# D327 (ㄹ): 보조 판독 폐루프 **4칸**(6.4·7.4 m × 두 조준, D304와 같다).
# 해독기·임계는 로봇 적합 판독 보고서에서 읽는다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d327/state.log"
RO="reports/f3_gf_readouts_v5c_robot.json"
SEED=20291101
mkdir -p runs/d327/logs
[ -f "$RO" ] || { echo "$(date -Is) (ㄹ) 실패 - $RO 없다" | tee -a "$STATE"; exit 1; }
CELLS=("6.4 0.15 20" "7.4 0.15 20" "6.4 0.00 20" "7.4 0.00 20")
DETS="circuit_shuffled_gf_s1,circuit_shuffled_gf_s2,circuit_shuffled_gf_s3,circuit_shuffled_gf_s4,circuit_shuffled_gf_s5,circuit_hemi_gf_s3,circuit_hemi_gf_s2"
for cell in "${CELLS[@]}"; do
  set -- $cell
  d="$1"; aim="$2"; eps="$3"
  tag="d${d/./p}_off${aim/./p}"
  OUT="reports/f3_d327_sec_${tag}.json"
  if [ -f "$OUT" ]; then
    echo "$(date -Is) (ㄹ) 건너뜀 ${tag}" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) (ㄹ) 칸 ${d} m · 조준 ${aim} 시작" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$DETS" --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --readout-report "$RO" \
      --plan-start "runs/d327/plan_start_sec_${tag}.json" \
      --dump-closed-loop "reports/f3_d327_sec_records_${tag}.json" \
      --out "$OUT" \
      > "runs/d327/logs/sec_${tag}.log" 2>&1 || {
        echo "$(date -Is) (ㄹ) 실패 ${tag}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) (ㄹ) ${tag} 끝" | tee -a "$STATE"
done
echo "$(date -Is) (ㄹ) 보조 판독 끝" | tee -a "$STATE"
