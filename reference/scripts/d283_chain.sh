#!/usr/bin/env bash
# 2차 재촬영이 끝나면 곧바로 D283(1차 재촬영)을 이어 돌린다 - GPU를 비워 두지 않는다.
set -u
cd .
until grep -q "다섯 거리 끝\|실패" runs/d281_recap/state.log; do sleep 60; done
if grep -q "실패" runs/d281_recap/state.log; then
  echo "$(date -Is) 2차 재촬영이 실패로 끝났다 - D283을 시작하지 않는다" \
      | tee -a runs/d283_first/state.log
  exit 1
fi
exec bash scripts/d283_first_recapture.sh
