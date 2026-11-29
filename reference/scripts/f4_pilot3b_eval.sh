#!/usr/bin/env bash
# 셀 ②·③ 평가 (D419 §3). **학습 없음** - 기존 체크포인트를 평가만 한다.
# 조건과 결과 경로는 reports/f4/f4_pilot3b_registration.json에서 읽는다.
set -euo pipefail
cd "$(dirname "$0")/.."
ISAAC="$HOME/miniforge3/envs/isaac_env/bin/python"
REG="reports/f4/f4_pilot3b_registration.json"
[ -f "$REG" ] || { echo "등록 파일이 없다: $REG"; exit 1; }
read -r VAL ENVS CENVS VY <<< "$(env -u PYTHONPATH .venv/bin/python -c "
import json; d=json.load(open('$REG'))['scope']
print(d['validation_seed'], d['segment_envs'], d['chain_envs'], d['max_vy_m_s'])")"
CK0=$(env -u PYTHONPATH .venv/bin/python -c "import json;print(json.load(open('$REG'))['scope']['checkpoints']['R0'])")
CK1=$(env -u PYTHONPATH .venv/bin/python -c "import json;print(json.load(open('$REG'))['scope']['checkpoints']['R1'])")
TJ0=$(env -u PYTHONPATH .venv/bin/python -c "import json;print(json.load(open('$REG'))['scope']['train_json']['R0'])")
TJ1=$(env -u PYTHONPATH .venv/bin/python -c "import json;print(json.load(open('$REG'))['scope']['train_json']['R1'])")
STATE="runs/f4_pilot3b_eval_state.log"
note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

note "셀 ②·③ 평가 시작 (검증 시드 ${VAL} · 구간 ${ENVS}환경 · 사슬 ${CENVS}환경 · 자르기 ON · 학습 없음)"

# 셀 ② - R0 가중치 + 자르기 ON
out="reports/f4_stand_dodge_R0clip_val${VAL}.json"
if [ ! -f "$out" ]; then
  note "셀 ② 구간 평가 (R0 가중치 + 자르기 ON · ${ENVS}환경)"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_stand_dodge_eval.py \
    --label "R0clip_val${VAL}" --checkpoint "$CK0" --max_vy "$VY" --seed "$VAL" \
    --num_envs "$ENVS" --stages settle,stand30,dodge,reversal \
    --hand_clip on --train_json "$TJ0" \
    > "runs/f4_pilot3b_cell2_segment.log" 2>&1 || {
      note "실패 셀 ② 구간 평가 - 멈춘다"; tail -20 runs/f4_pilot3b_cell2_segment.log; exit 1; }
else note "건너뜀 셀 ② 구간 평가"; fi

out="reports/f4_clip_audit_R0clip_s${VAL}.json"
if [ ! -f "$out" ]; then
  note "셀 ② 제어 사슬 감사 (${CENVS}환경 · 두 동작점)"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_clip_audit.py \
    --label "R0clip" --checkpoint "$CK0" --seed "$VAL" --num_envs "$CENVS" \
    --hand_clip on \
    > "runs/f4_pilot3b_cell2_chain.log" 2>&1 || {
      note "실패 셀 ② 사슬 감사 - 멈춘다"; tail -20 runs/f4_pilot3b_cell2_chain.log; exit 1; }
else note "건너뜀 셀 ② 사슬 감사"; fi

# 셀 ③ - R1 가중치 + 자르기 ON
out="reports/f4_stand_dodge_R1clip_val${VAL}.json"
if [ ! -f "$out" ]; then
  note "셀 ③ 구간 평가 (R1 가중치 + 자르기 ON · ${ENVS}환경)"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_stand_dodge_eval.py \
    --label "R1clip_val${VAL}" --checkpoint "$CK1" --max_vy "$VY" --seed "$VAL" \
    --num_envs "$ENVS" --stages settle,stand30,dodge,reversal \
    --hand_clip on --train_json "$TJ1" \
    > "runs/f4_pilot3b_cell3_segment.log" 2>&1 || {
      note "실패 셀 ③ 구간 평가 - 멈춘다"; tail -20 runs/f4_pilot3b_cell3_segment.log; exit 1; }
else note "건너뜀 셀 ③ 구간 평가"; fi

note "셀 ②·③ 평가 끝 - 비교로 넘어간다 (scripts/f4_pilot3b_compare.py)"
