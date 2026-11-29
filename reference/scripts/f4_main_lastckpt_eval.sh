#!/usr/bin/env bash
# 등록 규칙이 **아무 후보도 고르지 않았다** (reports/f4/f4_selection.json).
# 그래서 아래는 "고른 정책"의 평가가 아니다. 사전에 고정된 규칙
# — **학습 마지막 체크포인트** (반복 9998) — 을 평가 시드에서 재는
# 기술적 측정이다 `[확실]`. 검증 결과를 보고 고른 것이 아니므로
# 검증/평가 분리를 깨지 않는다. 이 숫자로 성공을 주장하지 않는다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
VENV="env -u PYTHONPATH .venv/bin/python"
STATE="runs/f4_main_lastckpt_state.log"
FIN_SEED=$(env -u PYTHONPATH python3 -c "
import json;print(json.load(open('reports/f4/f4_main_registration.json'))['evaluation']['final_seed'])")
SEEDS="20271101 20240312 20250615"
note() { echo "$(date -Is) $*" | tee -a "$STATE"; }
LABELS=""
for seed in $SEEDS; do
  CK="runs/f4_main_phase3_seed${seed}/rsl_rl/model_9998.pt"
  [ -f "$CK" ] || { note "없다 $CK - 멈춘다"; exit 1; }
  LAB="f4mlast_s${seed}"
  LABELS="${LABELS:+$LABELS,}$LAB"
  if [ ! -f "reports/f4_stand_dodge_${LAB}.json" ]; then
    note "평가 ${LAB} (평가 시드 ${FIN_SEED})"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_stand_dodge_eval.py \
        --label "$LAB" --checkpoint "$CK" --max_vy 2.0 --seed "$FIN_SEED" \
        --num_envs 256 --stages settle,stand30,dodge,reversal \
        > "runs/f4_eval_${LAB}.log" 2>&1 || {
          note "실패 ${LAB} - 멈춘다"; tail -25 "runs/f4_eval_${LAB}.log"; exit 1; }
  else note "건너뜀 ${LAB}"; fi
  if [ ! -f "reports/f1_controller_eval_${LAB}.json" ]; then
    note "등록 계측기 ${LAB} (f1_controller_eval)"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f1_controller_eval.py \
        --num_envs 256 --label "$LAB" --max_vy 2.0 --checkpoint "$CK" \
        > "runs/f4_ctrleval_${LAB}.log" 2>&1 || {
          note "실패 ${LAB} 제어기 평가 - 멈춘다"; tail -25 "runs/f4_ctrleval_${LAB}.log"; exit 1; }
  else note "건너뜀 ${LAB} 제어기 평가"; fi
  for dt in 0.005 0.00125; do
    OUT="reports/f1_v2_t05_${LAB}_${dt}.json"
    [ -f "$OUT" ] && { note "건너뜀 ${LAB} T05 ${dt}"; continue; }
    note "T05 ${LAB} dt=${dt}"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/p1_env_check.py \
        --stage stand --policy rough --asset g1.usd --num_envs 256 --seconds 30 \
        --physics_dt "$dt" --checkpoint "$CK" --out "$OUT" \
        > "runs/f4_t05_${LAB}_${dt}.log" 2>&1 || {
          note "실패 ${LAB} T05 ${dt} - 멈춘다"; tail -25 "runs/f4_t05_${LAB}_${dt}.log"; exit 1; }
  done
done
note "등록 판정 (f1_v2_check: ${LABELS})"
$VENV scripts/f1_v2_check.py --labels "$LABELS" \
    --out reports/f4/f4_main_lastckpt_verdict.json | tee -a "$STATE"
note "마지막 체크포인트 측정 끝"
