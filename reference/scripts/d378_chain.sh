#!/usr/bin/env bash
# D378 (D379 등록): ⑥에 가장 불리한 헛경보 맞춤에서도 거리 의존 뒤집힘이 남는가.
# (1) ⑥만 FA<=0.03으로 다시 보정 (2) 임계 교체 + 멈춤 조건 검사 (3) 폐루프 8칸.
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d378/state.log"
SWEEP="reports/f3_alarm_timing_d378_fa003.json"
TIMING="reports/f3_alarm_timing_d378.json"
SEED=20291101
mkdir -p runs/d378/logs

if [ ! -f "$SWEEP" ]; then
  echo "$(date -Is) D378 (1) 정밀 쓸기 시작 - ⑥만 · 캡처 1,536편 · FA<=0.03" | tee -a "$STATE"
  $PY scripts/f3_alarm_timing.py \
      --datasets capture --detectors circuit_gf \
      --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \
      --main-fa-ceiling 0.03 --out "$SWEEP" \
      > runs/d378/logs/sweep.log 2>&1 || {
        echo "$(date -Is) D378 쓸기 실패" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) D378 (1) 정밀 쓸기 끝" | tee -a "$STATE"
else
  echo "$(date -Is) D378 (1) 건너뜀 - $SWEEP 이미 있다" | tee -a "$STATE"
fi

echo "$(date -Is) D378 (2) 임계 교체 + 멈춤 조건" | tee -a "$STATE"
set +e
$PY scripts/d378_threshold.py --sweep "$SWEEP" --out "$TIMING" 2>&1 | tee -a "$STATE"
code=${PIPESTATUS[0]}
set -e
if [ "$code" = "2" ]; then
  echo "$(date -Is) D378 멈춤 조건 발동 - 폐루프를 돌리지 않는다 (등록대로 보고만)" | tee -a "$STATE"
  exit 0
fi
[ "$code" = "0" ] || { echo "$(date -Is) D378 (2) 실패" | tee -a "$STATE"; exit 1; }

CELLS=(
  "4.4 0.15 20" "5.4 0.15 20" "6.4 0.15 20" "7.4 0.15 20"
  "4.4 0.00 7"  "5.4 0.00 20" "6.4 0.00 20" "7.4 0.00 20"
)
echo "$(date -Is) D378 (3) 폐루프 시작 - ⑥·④ 한 회 · 8칸" | tee -a "$STATE"
for cell in "${CELLS[@]}"; do
  set -- $cell
  d="$1"; aim="$2"; eps="$3"
  tag="d${d/./p}_off${aim/./p}"
  out="reports/f3_d378_${tag}.json"
  if [ -f "$out" ]; then
    echo "$(date -Is) D378 건너뜀 ${tag}" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) D378 칸 ${d} m · 조준 ${aim} 시작" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors circuit_gf,engineered --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --timing "$TIMING" --clip-records reports/f3_clip_records_v5c_pooled_fa010.json \
      --dump-closed-loop "reports/f3_d378_records_${tag}.json" \
      --out "$out" \
      > "runs/d378/logs/main_${tag}.log" 2>&1 || {
        echo "$(date -Is) D378 실패 ${tag}" | tee -a "$STATE"; exit 1; }
  grep -E "폐루프 규칙 회피" "runs/d378/logs/main_${tag}.log" | tee -a "$STATE"
  echo "$(date -Is) D378 칸 ${tag} 끝" | tee -a "$STATE"
done
echo "$(date -Is) D378 (3) 폐루프 끝" | tee -a "$STATE"
