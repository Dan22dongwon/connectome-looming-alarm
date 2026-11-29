#!/usr/bin/env bash
# D326 ② + D327 (ㄱ)~(ㄹ)를 **순서대로 대기 걸어** 돌린다.
# 앞 단계가 실패하면 **뒤를 시작하지 않는다**. 각 단계는 자기 산출물이 이미 있으면
# 건너뛰므로 중간에 멈춰도 다시 걸 수 있다.
#
#   setsid nohup bash scripts/d327_chain.sh >> runs/d327/chain.log 2>&1 &
set -u
cd .
CHAIN="runs/d327/chain.log"
STATE="runs/d327/state.log"
mkdir -p runs/d327/logs

step () {
  local label="$1" script="$2"
  echo "=== $(date -Is) 시작: $label ($script)" | tee -a "$CHAIN"
  if bash "$script" >> "$CHAIN" 2>&1; then
    echo "=== $(date -Is) 끝: $label" | tee -a "$CHAIN"
    return 0
  fi
  echo "=== $(date -Is) **실패**: $label - 뒤 단계를 시작하지 않는다" | tee -a "$CHAIN"
  echo "$(date -Is) 체인 멈춤 ($label 실패)" | tee -a "$STATE"
  exit 1
}

echo "=== $(date -Is) 체인 시작 (D326 ② → D327 ㄱ·ㄴ·ㄷ·ㄹ)" | tee -a "$CHAIN"
step "D326 ② 실험 B ⑦ 재계산"        scripts/d326_expB_ttc.sh
step "D327 (ㄱ) 판독 7개 보정"         scripts/d327_calibrate.sh
step "D327 (ㄴ) 주 판독 8칸"           scripts/d327_main.sh
# 보조 판독의 계획 시작 번호는 **주 판독이 끝난 뒤** 만든다 - 칸이 같은 네 개뿐이다
echo "=== $(date -Is) 보조 판독 계획 번호 표" | tee -a "$CHAIN"
env -u PYTHONPATH .venv/bin/python scripts/d327_plan_start.py --reading sec \
    >> "$CHAIN" 2>&1 || {
      echo "=== $(date -Is) **실패**: 보조 계획 번호 표" | tee -a "$CHAIN"; exit 1; }
step "D327 (ㄷ) 로봇 적합 해독기"      scripts/d327_robotfit.sh
step "D327 (ㄹ) 보조 판독 4칸"         scripts/d327_secondary.sh
echo "=== $(date -Is) 체인 전부 끝" | tee -a "$CHAIN"
echo "$(date -Is) 체인 전부 끝" | tee -a "$STATE"
