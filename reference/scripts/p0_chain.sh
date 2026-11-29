#!/usr/bin/env bash
# P0 대기 체인 (2026-11-16 심사 지시): P0-2가 **끝난 뒤** P0-4를 돈다.
# 한 단계가 실패하면 멈춘다. GPU가 한 장이므로 폐루프는 절대 겹쳐 돌리지 않는다.
set -u
cd .
STATE="runs/p0_chain.log"
echo "=== $(date -Is) P0 체인 시작" | tee -a "$STATE"

# 1) P0-2가 아직 돌고 있으면 끝날 때까지 기다린다 (8칸 결과 파일로 판단한다)
while pgrep -f "scripts/p0_2_main.sh" > /dev/null; do sleep 60; done
missing=0
for tag in d4p4_off0p15 d5p4_off0p15 d6p4_off0p15 d7p4_off0p15 \
           d4p4_off0p00 d5p4_off0p00 d6p4_off0p00 d7p4_off0p00; do
  [ -f "reports/f3_p0_2_camera_side_${tag}.json" ] || missing=$((missing+1))
done
if [ "$missing" -ne 0 ]; then
  echo "=== $(date -Is) 멈춘다: P0-2의 칸 ${missing}개가 비었다" | tee -a "$STATE"; exit 1
fi
echo "=== $(date -Is) P0-2 8칸 확인 - P0-4로 넘어간다" | tee -a "$STATE"

# 2) P0-4 보정 (CPU) → 폐루프 (GPU)
bash scripts/p0_4_calibrate.sh >> "$STATE" 2>&1 || {
  echo "=== $(date -Is) 실패: P0-4 보정" | tee -a "$STATE"; exit 1; }
bash scripts/p0_4_main.sh >> "$STATE" 2>&1 || {
  echo "=== $(date -Is) 실패: P0-4 폐루프" | tee -a "$STATE"; exit 1; }
echo "=== $(date -Is) P0 체인 전부 끝" | tee -a "$STATE"
