#!/usr/bin/env bash
# P0-2 (D395) 폐루프: ⑧ 좌우 전용 기준선을 주 판독 8칸(판정 7칸)에서 돌린다.
# ⑥의 계획 번호에서 시작한다(--plan-start) - D327·D376·D388과 같은 방식이다.
# 기존 파일은 덮지 않는다: 결과는 reports/f3_p0_2_* 로만 쓴다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/p0_2/state.log"
RO="reports/p0/f3_readouts_camera_side.json"
SEED=20291101
mkdir -p runs/p0_2/logs
[ -f "$RO" ] || { echo "$(date -Is) P0-2 실패 - $RO 없다" | tee -a "$STATE"; exit 1; }
CELLS=(
  "4.4 0.15 20" "5.4 0.15 20" "6.4 0.15 20" "7.4 0.15 20"
  "4.4 0.00 7"  "5.4 0.00 20" "6.4 0.00 20" "7.4 0.00 20"
)
DETS="camera_side"
echo "$(date -Is) P0-2 폐루프 시작 - ⑧ 좌우 전용 기준선 × 8칸" | tee -a "$STATE"
for cell in "${CELLS[@]}"; do
  set -- $cell
  d="$1"; aim="$2"; eps="$3"
  tag="d${d/./p}_off${aim/./p}"
  out="reports/f3_p0_2_camera_side_${tag}.json"
  if [ -f "$out" ]; then
    echo "$(date -Is) P0-2 건너뜀 ${tag}" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) P0-2 칸 ${d} m · 조준 ${aim} 시작" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$DETS" --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --readout-report "$RO" \
      --plan-start "runs/p0_2/plan_start_main_${tag}.json" \
      --dump-closed-loop "reports/f3_p0_2_camera_side_records_${tag}.json" \
      --out "$out" \
      > "runs/p0_2/logs/main_${tag}.log" 2>&1 || {
        echo "$(date -Is) P0-2 실패 ${tag}" | tee -a "$STATE"; exit 1; }
  grep -E "폐루프 규칙 회피" "runs/p0_2/logs/main_${tag}.log" | tee -a "$STATE"
  echo "$(date -Is) P0-2 칸 ${tag} 끝" | tee -a "$STATE"
done
echo "$(date -Is) P0-2 폐루프 끝" | tee -a "$STATE"
