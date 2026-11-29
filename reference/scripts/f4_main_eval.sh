#!/usr/bin/env bash
# 본학습 평가: **검증 시드로 고르고 평가 시드로 보고한다** (D408 ㄷ·ㄹ).
#
# 순서 `[확실]`:
#   1) 검증 시드에서 v5를 잰다 (선택 점수의 분모)
#   2) 시드마다 후보 셋(60·80·100 %)을 검증 시드에서 잰다
#   3) 등록 규칙으로 고른다 (scripts/f4_select.py)
#   4) 평가 시드에서 v5를 잰다 (최종 비교의 분모 - 같은 초기 상태·명령 계획)
#   5) 고른 체크포인트를 평가 시드에서 잰다
#   6) 시드 요약과 비교표를 만든다
#
# 한 판이라도 exit≠0이면 멈춘다. 이미 보고가 있는 판은 건너뛴다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
VENV="env -u PYTHONPATH .venv/bin/python"
STATE="runs/f4_main_eval_state.log"
REG="reports/f4/f4_main_registration.json"
mkdir -p runs

note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

read_reg() { env -u PYTHONPATH python3 -c "
import json;d=json.load(open('$REG'));print($1)"; }

VAL_SEED=$(read_reg "d['evaluation']['validation_seed']")
FIN_SEED=$(read_reg "d['evaluation']['final_seed']")
V5=$(read_reg "d['scope']['start_checkpoint']")
SEEDS=$(read_reg "' '.join(str(s) for s in d['scope']['seeds'])")

eval_one() {       # $1 = label · $2 = 체크포인트 · $3 = 평가 시드
  local label="$1" ckpt="$2" seed="$3"
  if [ -f "reports/f4_stand_dodge_${label}.json" ]; then
    note "건너뜀 ${label} (보고가 있다)"
    return 0
  fi
  note "평가 ${label} (시드 ${seed})"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_stand_dodge_eval.py \
      --label "$label" --checkpoint "$ckpt" --max_vy 2.0 --seed "$seed" \
      --num_envs 256 --stages settle,stand30,dodge,reversal \
      > "runs/f4_eval_${label}.log" 2>&1 || {
        note "실패 평가 ${label} - 멈춘다"; tail -25 "runs/f4_eval_${label}.log"; exit 1; }
}

# 1) 검증 시드의 v5
eval_one "v5_val${VAL_SEED}" "$V5" "$VAL_SEED"

# 2) 후보 평가 (검증 시드)
$VENV scripts/f4_select.py --list | tail -n +2 | while read -r label arrow ckpt; do
  [ "$arrow" = "<-" ] || { note "후보 줄을 읽지 못했다: $label $arrow $ckpt"; exit 1; }
  eval_one "$label" "$ckpt" "$VAL_SEED"
done || exit 1

# 3) 선택
note "등록 규칙으로 고른다"
$VENV scripts/f4_select.py --write | tee -a "$STATE"

# 4) 평가 시드의 v5
eval_one "v5_final${FIN_SEED}" "$V5" "$FIN_SEED"

# 5) 고른 체크포인트를 평가 시드에서
for seed in $SEEDS; do
  CK=$(env -u PYTHONPATH python3 -c "
import json
sel = json.load(open('reports/f4/f4_selection.json'))
blk = sel['per_seed']['$seed']
it = blk['pick']['chosen_iteration']
if it is None:
    print('')
else:
    print(next(c['checkpoint'] for c in blk['candidates']
               if c.get('iteration') == it))")
  if [ -z "$CK" ]; then
    note "시드 ${seed}: 선택 없음 - 최종 평가를 돌리지 않는다 (관문을 낮추지 않는다)"
    continue
  fi
  eval_one "f4m_s${seed}_final" "$CK" "$FIN_SEED"
done

# 5b) **등록된 계측기**로 수용 기준 ①~④·⑥을 판정한다 (지시서 §4·§8-5).
#     기준을 다시 쓰지 않고 v2~v5를 판정한 그 도구를 그대로 쓴다.
LABELS=""
for seed in $SEEDS; do
  CK=$(env -u PYTHONPATH python3 -c "
import json
sel = json.load(open('reports/f4/f4_selection.json'))
blk = sel['per_seed']['$seed']
it = blk['pick']['chosen_iteration']
print('' if it is None else next(c['checkpoint'] for c in blk['candidates']
                                 if c.get('iteration') == it))")
  [ -n "$CK" ] || continue
  LAB="f4m_s${seed}"
  LABELS="${LABELS:+$LABELS,}$LAB"
  if [ ! -f "reports/f1_controller_eval_${LAB}.json" ]; then
    note "등록 계측기 평가 ${LAB} (f1_controller_eval, 약 5분)"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f1_controller_eval.py \
        --num_envs 256 --label "$LAB" --max_vy 2.0 --checkpoint "$CK" \
        > "runs/f4_ctrleval_${LAB}.log" 2>&1 || {
          note "실패 ${LAB} 제어기 평가 - 멈춘다"
          tail -25 "runs/f4_ctrleval_${LAB}.log"; exit 1; }
  else
    note "건너뜀 ${LAB} 제어기 평가 (보고가 있다)"
  fi
  for dt in 0.005 0.00125; do
    OUT="reports/f1_v2_t05_${LAB}_${dt}.json"
    [ -f "$OUT" ] && { note "건너뜀 ${LAB} T05 ${dt}"; continue; }
    note "T05 ${LAB} dt=${dt}"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/p1_env_check.py \
        --stage stand --policy rough --asset g1.usd --num_envs 256 --seconds 30 \
        --physics_dt "$dt" --checkpoint "$CK" --out "$OUT" \
        > "runs/f4_t05_${LAB}_${dt}.log" 2>&1 || {
          note "실패 ${LAB} T05 ${dt} - 멈춘다"
          tail -25 "runs/f4_t05_${LAB}_${dt}.log"; exit 1; }
  done
done
if [ -n "$LABELS" ]; then
  note "등록 판정 (f1_v2_check: ${LABELS})"
  $VENV scripts/f1_v2_check.py --labels "$LABELS" \
      --out reports/f4/f4_main_verdict.json | tee -a "$STATE"
else
  note "고른 체크포인트가 없어 등록 판정을 돌리지 않는다"
fi

# 6) 요약
note "시드 요약과 비교표"
$VENV scripts/f4_seed_summary.py --write | tail -40
note "평가 끝"
