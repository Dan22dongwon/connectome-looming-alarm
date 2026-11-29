#!/usr/bin/env bash
# D259 측정: v5_seed20250615를 명령 1.0·2.0으로, v1을 명령 1.0으로.
# 정지 출발 256환경 · 거리 0.17·0.22·0.248·0.27·0.37 · 쓸기와 균형 단계만.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
DIST="0.17,0.22,0.248,0.27,0.37"
V5_CKPT="./runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
mkdir -p runs/d259/logs
STATE="runs/d259/state.log"

one() {   # $1 label · $2 command · $3 checkpoint(빈 값이면 설정의 v1)
  local label="$1" command="$2" ckpt="${3:-}"
  local out="reports/f1_controller_eval_${label}.json"
  if [ -f "$out" ]; then
    echo "$(date -Is) 건너뜀 ${label} (보고가 있다)" | tee -a "$STATE"; return 0
  fi
  echo "$(date -Is) 측정 ${label} (명령 ${command})" | tee -a "$STATE"
  local extra=()
  [ -n "$ckpt" ] && extra=(--checkpoint "$ckpt")
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f1_controller_eval.py \
      --num_envs 256 --label "$label" --max_vy "$command" --sweep "$command" \
      --stages sweep,balance --distances "$DIST" "${extra[@]}" \
      > "runs/d259/logs/${label}.log" 2>&1 || {
        echo "$(date -Is) 실패 ${label}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) 끝 ${label}" | tee -a "$STATE"
}

one "d259_v5_seed20250615_cmd10" 1.0 "$V5_CKPT"
one "d259_v5_seed20250615_cmd20" 2.0 "$V5_CKPT"
one "d259_v1_cmd10" 1.0 ""
echo "$(date -Is) 세 회 끝" | tee -a "$STATE"
