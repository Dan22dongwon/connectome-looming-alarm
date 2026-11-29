#!/usr/bin/env bash
# 대기 체인 (사용자 지시): C1(D375) → C2(D376) → D378. 한 단계가 끝나야 다음이 돈다.
set -u
cd .
STATE="runs/c_chain/state.log"
mkdir -p runs/c_chain
step () {
  local label="$1" script="$2"
  echo "=== $(date -Is) 시작: $label" | tee -a "$STATE"
  bash "$script" >> "$STATE" 2>&1 || {
    echo "=== $(date -Is) 실패: $label - 체인을 멈춘다" | tee -a "$STATE"; exit 1; }
  echo "=== $(date -Is) 끝: $label" | tee -a "$STATE"
}
echo "=== $(date -Is) 체인 시작 (C1 → C2 → D378)" | tee -a "$STATE"
step "C1 바닥선·천장선 (D375)" scripts/c1_chain.sh
step "C2 보정 (D376)"          scripts/c2_calibrate.sh
step "C2 폐루프 (D376)"        scripts/c2_main.sh
step "D378 헛경보 맞춤"        scripts/d378_chain.sh
echo "=== $(date -Is) 체인 전부 끝" | tee -a "$STATE"
