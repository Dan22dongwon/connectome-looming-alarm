#!/usr/bin/env bash
# P0-5 (D399) 폐루프: 경보 × 방향 2 × 2의 **신규 두 칸**을 주 판독 8칸에서 돌린다.
#   X2 = 경보 ⑥ GF · 방향 ⑧ 좌우 전용      (x2_gf_alarm_side_dir)
#   X3 = 경보 ⑧ 좌우 전용 · 방향 ⑥ GF      (x3_side_alarm_gf_dir)
# 나머지 두 칸(⑥ · ⑧)은 **이미 있는 실행**을 짝으로 쓴다 - 다시 돌리지 않는다.
#
# 두 축의 보정은 **부모 팔의 것 그대로**다 `[확실]`:
#   GF 경보  = reports/f3_alarm_timing_v5c_pooled_fa010.json (⑥의 등록 보정)
#   좌우 경보 = reports/p0/f3_readouts_camera_side.json       (⑧의 P0-2 보정)
# 새 보정은 하지 않는다. 계획 번호는 ⑥의 것에서 시작한다(--plan-start).
# 기존 파일은 덮지 않는다: 결과는 reports/f3_p0_5_* 로만 쓴다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/p0_5/state.log"
RO="reports/p0/f3_readouts_camera_side.json"
TIMING="reports/f3_alarm_timing_v5c_pooled_fa010.json"
SEED=20291101
mkdir -p runs/p0_5/logs
[ -f "$RO" ] || { echo "$(date -Is) P0-5 실패 - $RO 없다" | tee -a "$STATE"; exit 1; }
[ -f "$TIMING" ] || { echo "$(date -Is) P0-5 실패 - $TIMING 없다" | tee -a "$STATE"; exit 1; }
CELLS=(
  "4.4 0.15 20" "5.4 0.15 20" "6.4 0.15 20" "7.4 0.15 20"
  "4.4 0.00 7"  "5.4 0.00 20" "6.4 0.00 20" "7.4 0.00 20"
)
DETS="x2_gf_alarm_side_dir,x3_side_alarm_gf_dir"
echo "$(date -Is) P0-5 폐루프 시작 - 교차 팔 둘 × 8칸" | tee -a "$STATE"
for cell in "${CELLS[@]}"; do
  set -- $cell
  d="$1"; aim="$2"; eps="$3"
  tag="d${d/./p}_off${aim/./p}"
  out="reports/f3_p0_5_cross_${tag}.json"
  if [ -f "$out" ]; then
    echo "$(date -Is) P0-5 건너뜀 ${tag}" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) P0-5 칸 ${d} m · 조준 ${aim} 시작" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$DETS" --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --timing "$TIMING" --readout-report "$RO" \
      --plan-start "runs/p0_5/plan_start_main_${tag}.json" \
      --dump-closed-loop "reports/f3_p0_5_cross_records_${tag}.json" \
      --out "$out" \
      > "runs/p0_5/logs/main_${tag}.log" 2>&1 || {
        echo "$(date -Is) P0-5 실패 ${tag}" | tee -a "$STATE"; exit 1; }
  grep -E "폐루프 규칙 회피" "runs/p0_5/logs/main_${tag}.log" | tee -a "$STATE"
  echo "$(date -Is) P0-5 칸 ${tag} 끝" | tee -a "$STATE"
done
echo "$(date -Is) P0-5 폐루프 끝" | tee -a "$STATE"
