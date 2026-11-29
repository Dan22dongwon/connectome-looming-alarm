#!/usr/bin/env bash
# L 측정 (D254·D255): v1과 v5를 각 256환경, 명령 0으로 지켜본다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d254_L/state.log"
for label in v1 v5; do
  out="reports/f1_settle_length_${label}.json"
  if [ -f "$out" ]; then echo "$(date -Is) 건너뜀 ${label}" | tee -a "$STATE"; continue; fi
  echo "$(date -Is) L 측정 ${label}" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f1_settle_length.py \
      --num_envs 256 --label "$label" > "runs/d254_L/logs/${label}.log" 2>&1 || {
        echo "$(date -Is) 실패 ${label}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) 끝 ${label}" | tee -a "$STATE"
done
echo "$(date -Is) 두 회 끝" | tee -a "$STATE"
