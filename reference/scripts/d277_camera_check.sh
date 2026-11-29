#!/usr/bin/env bash
# D277 원인 분해: f3_camera_check 세 번 (v5@8.2 · v5@0 · v1@0). 학습 없음.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
V5="./runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
V1="<LOCAL_HOME>/isaacsim/IsaacLab/logs/rsl_rl/g1_rough/2026-10-20_13-34-40/model_4999.pt"
STATE="runs/d277_camera/state.log"
run() {  # $1 label · $2 checkpoint · $3 보정각
  local label="$1" ckpt="$2" corr="$3"
  local out="reports/f3_camera_check_${label}.json"
  if [ -f "$out" ]; then echo "$(date -Is) 건너뜀 ${label}" | tee -a "$STATE"; return 0; fi
  echo "$(date -Is) 점검 ${label} (보정 ${corr}도)" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_camera_check.py \
      --num_envs 16 --checkpoint "$ckpt" --pitch_correction "$corr" --out "$out" \
      > "runs/d277_camera/logs/${label}.log" 2>&1 || {
        echo "$(date -Is) 실패 ${label}" | tee -a "$STATE"; exit 1; }
}
run v5_corr8p2 "$V5" 8.2
run v5_corr0   "$V5" 0
run v1_corr0   "$V1" 0
run v1_corr8p2 "$V1" 8.2
echo "$(date -Is) 네 점검 끝" | tee -a "$STATE"
