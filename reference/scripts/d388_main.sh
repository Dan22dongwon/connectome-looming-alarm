#!/usr/bin/env bash
# D388 폐루프: 가중치 보존 전역 섞기 s1~s5를 주 판독 8칸(판정 7칸)에서 돌린다.
# 판독마다 ⑥의 계획 번호에서 시작한다(--plan-start) - D327·D376과 같은 방식이다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d388/state.log"
RO="reports/f3_gf_readouts_d388.json"
SEED=20291101
mkdir -p runs/d388/logs
[ -f "$RO" ] || { echo "$(date -Is) D388 폐루프 실패 - $RO 없다" | tee -a "$STATE"; exit 1; }
CELLS=(
  "4.4 0.15 20" "5.4 0.15 20" "6.4 0.15 20" "7.4 0.15 20"
  "4.4 0.00 7"  "5.4 0.00 20" "6.4 0.00 20" "7.4 0.00 20"
)
DETS="circuit_keepw_gf_s1,circuit_keepw_gf_s2,circuit_keepw_gf_s3,circuit_keepw_gf_s4,circuit_keepw_gf_s5"
echo "$(date -Is) D388 폐루프 시작 - 가중치 보존 섞기 5개 × 8칸" | tee -a "$STATE"
for cell in "${CELLS[@]}"; do
  set -- $cell
  d="$1"; aim="$2"; eps="$3"
  tag="d${d/./p}_off${aim/./p}"
  out="reports/f3_d388_keepw_${tag}.json"
  if [ -f "$out" ]; then
    echo "$(date -Is) D388 건너뜀 ${tag}" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) D388 칸 ${d} m · 조준 ${aim} 시작" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$DETS" --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --readout-report "$RO" \
      --plan-start "runs/d388/plan_start_main_${tag}.json" \
      --dump-closed-loop "reports/f3_d388_keepw_records_${tag}.json" \
      --out "$out" \
      > "runs/d388/logs/main_${tag}.log" 2>&1 || {
        echo "$(date -Is) D388 실패 ${tag}" | tee -a "$STATE"; exit 1; }
  grep -E "폐루프 규칙 회피" "runs/d388/logs/main_${tag}.log" | tee -a "$STATE"
  echo "$(date -Is) D388 칸 ${tag} 끝" | tee -a "$STATE"
done
echo "$(date -Is) D388 폐루프 끝" | tee -a "$STATE"
