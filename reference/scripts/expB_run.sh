#!/usr/bin/env bash
# 실험 B (D271): 속도 5·7·10·12 m/s에서 **필요조건 표**. 학습 없음.
# 10 m/s·7.4 m 캡처와 감지기 보고는 이미 있다(D281) - 다시 찍지 않는다.
# 발사 거리는 네 속도 모두 **7.4 m**(가장 긴 층)으로 맞춘다 - 속도만 바뀌게 둔다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
PY=".venv/bin/python"
V5="./runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
STATE="runs/expB/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
mkdir -p runs/expB/logs
echo "$(date -Is) 실험 B 시작 (속도 5·7·12 캡처 + 감지기, 10은 D281 재사용)" | tee -a "$STATE"

for v in 5 7 12; do
  tag="v5c_s${v}_d7p4"
  CAP="data/derived/f3_capture_${tag}"
  if [ ! -f "${CAP}/manifest_${v}ms.json" ]; then
    echo "$(date -Is) 캡처 ${v} m/s" | tee -a "$STATE"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_capture.py \
        --speed "$v" --distance 7.4 --num_envs 32 --episodes 4 \
        --controller v5 --paired --checkpoint "$V5" --out-dir "$CAP" \
        > "runs/expB/logs/capture_${tag}.log" 2>&1 || {
          echo "$(date -Is) 실패 캡처 ${v}" | tee -a "$STATE"; exit 1; }
  fi
  echo "$(date -Is) 감지기 ${v} m/s (네 FA 기준점)" | tee -a "$STATE"
  env -u PYTHONPATH "$PY" scripts/f3_detect.py --speeds "$v" --detectors "$DETS" \
      --capture-dir "$CAP" --fa-levels 0.0,0.05,0.10,0.20 \
      --out "reports/f3_detect_${tag}.json" \
      > "runs/expB/logs/detect_${tag}.log" 2>&1 || {
        echo "$(date -Is) 실패 감지기 ${v}" | tee -a "$STATE"; exit 1; }
done

echo "$(date -Is) 필요조건 표" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_expB.py \
    --detect-reports "reports/f3_detect_v5c_s5_d7p4.json,reports/f3_detect_v5c_s7_d7p4.json,reports/f3_detect_v5c_d7p4.json,reports/f3_detect_v5c_s12_d7p4.json" \
    --speeds 5,7,10,12 --launch-distance 7.4 \
    --out reports/f3_expB.json \
    > runs/expB/logs/table.log 2>&1 || {
      echo "$(date -Is) 실패 표" | tee -a "$STATE"; exit 1; }
tail -12 runs/expB/logs/table.log | tee -a "$STATE"
echo "$(date -Is) 실험 B 끝" | tee -a "$STATE"
