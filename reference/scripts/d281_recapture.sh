#!/usr/bin/env bash
# D277·D281 재촬영: v5 · 보정각 −3.4°(설정에서 읽는다) · 다섯 거리(네 층 + 확인용 6.0 m).
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
PY=".venv/bin/python"
V5="./runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
STATE="runs/d281_recap/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
for d in 6.0 4.4 5.4 6.4 7.4; do
  tag="v5c_d${d/./p}"
  CAP="data/derived/f3_capture_${tag}"
  if [ ! -f "${CAP}/manifest_10ms.json" ]; then
    echo "$(date -Is) 캡처 ${d} m (보정 설정값)" | tee -a "$STATE"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_capture.py \
        --speed 10 --distance "$d" --num_envs 32 --episodes 4 \
        --controller v5 --paired --checkpoint "$V5" --out-dir "$CAP" \
        > "runs/d281_recap/logs/capture_${tag}.log" 2>&1 || {
          echo "$(date -Is) 실패 캡처 ${d}" | tee -a "$STATE"; exit 1; }
  fi
  echo "$(date -Is) 감지기 ${d} m" | tee -a "$STATE"
  env -u PYTHONPATH "$PY" scripts/f3_detect.py --speeds 10 --detectors "$DETS" \
      --capture-dir "$CAP" --out "reports/f3_detect_${tag}.json" \
      > "runs/d281_recap/logs/detect_${tag}.log" 2>&1 || {
        echo "$(date -Is) 실패 감지기 ${d}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) 끝 ${d} m" | tee -a "$STATE"
done
echo "$(date -Is) 다섯 거리 끝" | tee -a "$STATE"
