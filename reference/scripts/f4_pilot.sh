#!/usr/bin/env bash
# 소규모 PPO 파일럿 (D406 ㄹ · 지시서 9절 7단계). **본학습은 돌리지 않는다.**
#
# 한 회라도 exit≠0이면 멈춘다. 이미 `train.json`이 있는 실행은 건너뛴다
# (`f4_train.py`가 덮기를 거부하므로 이어 돌리기가 안전하다).
#
# 규모 `[확실]`: 1024환경 × 300반복 - 등록 상한(1024 × 1000) 안이다. v5에서 이어 간다.
#   phase1 = 정지만 → phase3 = 정지 50 % + 회피(목표 도달 보상)
# 각 단계 뒤 **같은 평가 한 판**을 돌려 퇴화 항목까지 본다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
SEED="${SEED:-20271101}"
ENVS="${ENVS:-1024}"
ITERS="${ITERS:-300}"
STATE="runs/f4_pilot_state.log"
mkdir -p runs

note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

train_one() {      # $1 = phase · $2 = resume (v5 또는 경로)
  local phase="$1" resume="$2"
  local run_id="f4_phase${phase}_seed${SEED}"
  if [ -f "runs/${run_id}/train.json" ]; then
    note "건너뜀 학습 ${run_id} (이미 돌았다)"
    return 0
  fi
  note "학습 시작 ${run_id} (환경 ${ENVS} · 반복 ${ITERS} · 이어서 ${resume})"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_train.py \
      --phase "$phase" --seed "$SEED" --num_envs "$ENVS" --iterations "$ITERS" \
      --resume "$resume" > "runs/${run_id}_train.log" 2>&1 || {
        note "실패 학습 ${run_id} - 멈춘다"; tail -25 "runs/${run_id}_train.log"; exit 1; }
  note "학습 완료 ${run_id}"
}

eval_one() {       # $1 = label · $2 = 체크포인트 · $3 = 명령 상한
  local label="$1" ckpt="$2" top="$3"
  if [ -f "reports/f4_stand_dodge_${label}.json" ]; then
    note "건너뜀 평가 ${label} (보고가 있다)"
    return 0
  fi
  note "평가 시작 ${label} (명령 ${top})"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_stand_dodge_eval.py \
      --label "$label" --checkpoint "$ckpt" --max_vy "$top" --num_envs 256 \
      --stages settle,stand30,dodge,reversal \
      > "runs/f4_eval_${label}.log" 2>&1 || {
        note "실패 평가 ${label} - 멈춘다"; tail -25 "runs/f4_eval_${label}.log"; exit 1; }
  note "평가 완료 ${label}"
}

last_ckpt() {      # $1 = run_id → 마지막 체크포인트 경로
  env -u PYTHONPATH python3 -c "
import json, sys
from pathlib import Path
p = Path('runs/$1/train.json')
if not p.exists():
    sys.exit('학습 기록이 없다: ' + str(p))
print(json.loads(p.read_text(encoding='utf-8'))['last_checkpoint'] or '')"
}

train_one 1 v5
P1=$(last_ckpt "f4_phase1_seed${SEED}") || exit 1
[ -n "$P1" ] && [ -f "$P1" ] || { note "phase1 체크포인트가 없다"; exit 1; }
eval_one "f4p1" "$P1" 2.0

train_one 3 "$P1"
P3=$(last_ckpt "f4_phase3_seed${SEED}") || exit 1
[ -n "$P3" ] && [ -f "$P3" ] || { note "phase3 체크포인트가 없다"; exit 1; }
eval_one "f4p3" "$P3" 2.0

note "파일럿 끝 - 비교표를 만든다"
env -u PYTHONPATH .venv/bin/python scripts/f4_compare.py \
    --labels v1,v5,a_v5stand_v1dodge,f4p1,f4p3 --baseline v5 --apply | tail -40
note "비교표 끝. **본학습은 돌리지 않는다** (D406 ㄹ)"
