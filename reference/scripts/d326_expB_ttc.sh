#!/usr/bin/env bash
# D326 ②: 실험 B의 **⑦ 줄을 고친 임계로 다시 낸다** (D321 오프라인 시드 결함).
# GPU 재촬영은 없다 - 캡처는 그대로 쓰고 감지기 보고만 다시 낸다.
# 다섯 감지기를 **전부** 다시 내고, ④·⑥·②·③이 **옛 값과 같은지** 검사한다
# (D321: 그 넷은 결함이 닿지 않는다 - 다르면 멈춘다).
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
STATE="runs/d326_expB/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
mkdir -p runs/d326_expB/logs
echo "$(date -Is) 실험 B ⑦ 재계산 시작 (네 속도 · 캡처 재사용)" | tee -a "$STATE"

declare -A CAP=(
  [v5c_s5_d7p4]=5 [v5c_s7_d7p4]=7 [v5c_d7p4]=10 [v5c_s12_d7p4]=12
)
for tag in v5c_s5_d7p4 v5c_s7_d7p4 v5c_d7p4 v5c_s12_d7p4; do
  v="${CAP[$tag]}"
  OUT="reports/f3_detect_${tag}_d326.json"
  if [ -f "$OUT" ]; then
    echo "$(date -Is) 건너뜀 ${tag} (이미 있다)" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) 감지기 ${v} m/s" | tee -a "$STATE"
  $PY scripts/f3_detect.py --speeds "$v" --detectors "$DETS" \
      --capture-dir "data/derived/f3_capture_${tag}" \
      --fa-levels 0.0,0.05,0.10,0.20 --out "$OUT" \
      > "runs/d326_expB/logs/detect_${tag}.log" 2>&1 || {
        echo "$(date -Is) 실패 감지기 ${v}" | tee -a "$STATE"; exit 1; }
done

echo "$(date -Is) ④⑥②③ 불변 검사 (D321: ⑦만 바뀌어야 한다)" | tee -a "$STATE"
$PY scripts/d326_expB_check.py \
    > runs/d326_expB/logs/check.log 2>&1 || {
      echo "$(date -Is) 실패 - 불변 검사" | tee -a "$STATE"
      tail -20 runs/d326_expB/logs/check.log | tee -a "$STATE"; exit 1; }
tail -14 runs/d326_expB/logs/check.log | tee -a "$STATE"

echo "$(date -Is) 필요조건 표 재생성" | tee -a "$STATE"
$PY scripts/f3_expB.py \
    --detect-reports "reports/f3_detect_v5c_s5_d7p4_d326.json,reports/f3_detect_v5c_s7_d7p4_d326.json,reports/f3_detect_v5c_d7p4_d326.json,reports/f3_detect_v5c_s12_d7p4_d326.json" \
    --speeds 5,7,10,12 --launch-distance 7.4 \
    --out reports/f3_expB_d326.json \
    > runs/d326_expB/logs/table.log 2>&1 || {
      echo "$(date -Is) 실패 표" | tee -a "$STATE"; exit 1; }
tail -12 runs/d326_expB/logs/table.log | tee -a "$STATE"
echo "$(date -Is) 실험 B ⑦ 재계산 끝" | tee -a "$STATE"
