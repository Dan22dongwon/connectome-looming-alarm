#!/usr/bin/env bash
# 실행 **전** 관문 검증 (D412 §4): 기존 v5와 F4 세 정책을 **새 관문**으로 먼저 잰다.
# 검증 시드에서만 잰다 - 최종 평가 시드는 선정 뒤 **한 번만** 쓴다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/f4_pilot2_prerun_state.log"
VAL=$(env -u PYTHONPATH python3 -c "
import json;print(json.load(open('reports/f4/f4_pilot2_registration.json'))['evaluation']['validation_seed'])")
note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

declare -A CK=(
  [v5]="runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
  [f4mlast_s20271101]="runs/f4_main_phase3_seed20271101/rsl_rl/model_9998.pt"
  [f4mlast_s20240312]="runs/f4_main_phase3_seed20240312/rsl_rl/model_9998.pt"
  [f4mlast_s20250615]="runs/f4_main_phase3_seed20250615/rsl_rl/model_9998.pt"
)
for lab in v5 f4mlast_s20271101 f4mlast_s20240312 f4mlast_s20250615; do
  ck="${CK[$lab]}"
  out="reports/f4_stand_dodge_${lab}_val${VAL}.json"
  if [ ! -f "$out" ]; then
    note "구간 평가 ${lab} (검증 시드 ${VAL})"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_stand_dodge_eval.py \
      --label "${lab}_val${VAL}" --checkpoint "$ck" --max_vy 2.0 --seed "$VAL" \
      --num_envs 256 --stages settle,stand30,dodge,reversal \
      > "runs/f4_pilot2_eval_${lab}.log" 2>&1 || {
        note "실패 ${lab} 구간 평가 - 멈춘다"; tail -20 "runs/f4_pilot2_eval_${lab}.log"; exit 1; }
  else note "건너뜀 ${lab} 구간 평가"; fi
  aout="reports/f4_safety_audit_${lab}_val${VAL}.json"
  if [ ! -f "$aout" ]; then
    note "관절 감사 ${lab} (검증 시드 ${VAL})"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_safety_audit.py \
      --label "${lab}_val${VAL}" --checkpoint "$ck" --num_envs 64 --seed "$VAL" \
      > "runs/f4_pilot2_audit_${lab}.log" 2>&1 || {
        note "실패 ${lab} 관절 감사 - 멈춘다"; tail -20 "runs/f4_pilot2_audit_${lab}.log"; exit 1; }
  else note "건너뜀 ${lab} 관절 감사"; fi
done
note "실행 전 관문 검증 측정 끝"
