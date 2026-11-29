#!/usr/bin/env bash
# D388 대기 체인: 보정 → 폐루프 8칸. 한 단계가 끝나야 다음이 돈다.
set -u
cd .
STATE="runs/d388/state.log"
mkdir -p runs/d388
echo "=== $(date -Is) D388 체인 시작 (보정 → 폐루프)" | tee -a "$STATE"
bash scripts/d388_calibrate.sh >> "$STATE" 2>&1 || {
  echo "=== $(date -Is) 실패: 보정" | tee -a "$STATE"; exit 1; }
bash scripts/d388_main.sh >> "$STATE" 2>&1 || {
  echo "=== $(date -Is) 실패: 폐루프" | tee -a "$STATE"; exit 1; }
echo "=== $(date -Is) D388 체인 전부 끝" | tee -a "$STATE"
