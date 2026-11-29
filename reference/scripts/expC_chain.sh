#!/usr/bin/env bash
# 주 판독이 **끝나면** 보조 판독을 잇는다. 주 판독이 실패하면 잇지 않는다.
set -u
cd .
MAIN="runs/expC_main/state.log"
CHAIN="runs/expC_chain.log"
echo "$(date -Is) 체인 대기 시작" | tee -a "$CHAIN"
until grep -q "실험 C 주 판독 끝\|실패" "$MAIN" 2>/dev/null; do sleep 60; done
if grep -q "실패" "$MAIN"; then
  echo "$(date -Is) 주 판독 실패 - 보조 판독을 시작하지 않는다" | tee -a "$CHAIN"; exit 1
fi
echo "$(date -Is) 주 판독 끝 확인 → 보조 판독 시작" | tee -a "$CHAIN"
bash scripts/expC_secondary.sh >> runs/expC_secondary_driver.log 2>&1
echo "$(date -Is) 보조 판독 실행기 종료 (코드 $?)" | tee -a "$CHAIN"
