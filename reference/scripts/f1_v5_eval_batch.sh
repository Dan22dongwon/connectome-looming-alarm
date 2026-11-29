#!/usr/bin/env bash
# v5 평가 묶음 (기준 ①~⑥ 그대로 · D241 · D249). 학습은 없다 - 재기만 한다.
#
# 시드마다: 제어기 평가 한 판(쓸기·걷던 중 출발·정지 30 s·균형·자세) + T05 **두 물리
# 스텝**. 이미 보고가 있는 단계는 건너뛴다. 한 회라도 exit≠0이면 멈춘다.
#
# 배포 명령 `[확실]`: 주 시드는 **2.0**(D240), 탐색 시드는 **3.0**(그 학습 범위) -
# 탐색은 같은 기준으로 재지만 **제어기 선택 대상이 아니다**(D236 ①).
# T05는 1차와 같은 조건이다: g1.usd · 256환경 · 30초 · dt 0.005와 0.00125.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/f1_v5/eval_state.log"
mkdir -p runs/f1_v5/logs

eval_one() {        # $1 = 학습 run_id · $2 = 표 이름 · $3 = 배포 명령
  local run_id="$1" label="$2" command="$3"
  local ckpt
  ckpt=$(python3 -c "
import json,sys
from pathlib import Path
p = Path('runs/${run_id}/train.json')
if not p.exists():
    sys.exit('학습 기록이 없다: ' + str(p))
print(json.loads(p.read_text())['last_checkpoint'] or '')
") || exit 1
  if [ -z "$ckpt" ] || [ ! -f "$ckpt" ]; then
    echo "$(date -Is) 멈춤 ${label}: 체크포인트가 없다 (${ckpt})" | tee -a "$STATE"
    exit 1
  fi
  if [ ! -f "reports/f1_controller_eval_${label}.json" ]; then
    echo "$(date -Is) 평가 ${label} (명령 ${command})" | tee -a "$STATE"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f1_controller_eval.py \
        --num_envs 256 --label "$label" --max_vy "$command" --checkpoint "$ckpt" \
        > "runs/f1_v5/logs/eval_${label}.log" 2>&1 || {
          echo "$(date -Is) 실패 ${label} 평가" | tee -a "$STATE"; exit 1; }
  else
    echo "$(date -Is) 건너뜀 ${label} 평가 (보고가 있다)" | tee -a "$STATE"
  fi
  for dt in 0.005 0.00125; do
    local out="reports/f1_v2_t05_${label}_${dt}.json"
    if [ -f "$out" ]; then
      echo "$(date -Is) 건너뜀 ${label} T05 ${dt}" | tee -a "$STATE"
      continue
    fi
    echo "$(date -Is) T05 ${label} dt=${dt}" | tee -a "$STATE"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/p1_env_check.py \
        --stage stand --policy rough --asset g1.usd --num_envs 256 --seconds 30 \
        --physics_dt "$dt" --checkpoint "$ckpt" --out "$out" \
        > "runs/f1_v5/logs/t05_${label}_${dt}.log" 2>&1 || {
          echo "$(date -Is) 실패 ${label} T05 ${dt}" | tee -a "$STATE"; exit 1; }
  done
}

for seed in 20271101 20240312 20250615; do
  eval_one "f1_v5_seed${seed}" "v5_seed${seed}" 2.0
done
echo "$(date -Is) 평가 묶음 끝 - 판정으로 넘어간다" | tee -a "$STATE"
env -u PYTHONPATH .venv/bin/python scripts/f1_v2_check.py --labels v5_seed20271101,v5_seed20240312,v5_seed20250615 --out reports/f1_v5_verdict.json | tee -a "$STATE"
