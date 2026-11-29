#!/usr/bin/env bash
# D281: 캡처와 **같은 마운트**(매 정책 스텝 수동 포즈, D96·D100)로 v1·v5의 카메라 기하를
# 보정각 쓸기로 잰다. f3_camera_check은 카메라가 머리를 따라가지 않아(follows_head false)
# 자세 효과를 볼 수 없었다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
V5="./runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
V1="<LOCAL_HOME>/isaacsim/IsaacLab/logs/rsl_rl/g1_rough/2026-10-20_13-34-40/model_4999.pt"
STATE="runs/d281_manual/state.log"
run() {   # $1 label · $2 checkpoint
  local label="$1" ckpt="$2"
  local out="reports/f3_camera_manual_${label}.json"
  if [ -f "$out" ]; then echo "$(date -Is) 건너뜀 ${label}" | tee -a "$STATE"; return 0; fi
  echo "$(date -Is) 수동 마운트 쓸기 ${label}" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_camera_manual.py \
      --num_envs 16 --corrections "0,2,4,6,8.2,10,12" --distance 6.0 \
      --checkpoint "$ckpt" --out "$out" \
      > "runs/d281_manual/logs/${label}.log" 2>&1 || {
        echo "$(date -Is) 실패 ${label}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) 끝 ${label}" | tee -a "$STATE"
}
run v1_6m "$V1"
run v5_6m "$V5"
echo "$(date -Is) 두 회 끝" | tee -a "$STATE"
