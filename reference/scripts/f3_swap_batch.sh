#!/usr/bin/env bash
# (c)2 신호 바꿔치기 3회 + 배선 비교 녹화 2회 (D216 · D219).
#
# GPU는 **겹치지 않게** 하나씩 돈다. 녹화는 D187(영상이 한 편도 안 남은 전례)을
# 막기 위해 **쓰기 점검을 먼저** 하고, 실패하면 폐루프를 돌리지 않고 멈춘다.
#
# 팔 (D216이 실행 전 커밋):
#   A  경보 = 섞기 GF(s3) · 방향 = 정답 쪽
#   B  경보 = 진짜 GF     · 방향 = 무작위 (에피소드당 1회, 시드 고정)
#   C  경보 = 정답(발사 시각) · 방향 = 진짜 GF 판독
set -u

cd . || exit 1
ISAAC=<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python
TIMING=reports/f3_alarm_timing_coincide.json
READOUTS=reports/f3_gf_readouts_coincide.json
SEED=20271101
RUNS=runs/f3_swap
VIDEO=reports/video/f3_wiring
STATE="$RUNS/state.log"
mkdir -p "$RUNS/logs" "$VIDEO" reports/f3_swap

say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

say "(c)2 바꿔치기 3회 + 녹화 2회 착수 (D216·D219). 32환경 × 32칸 · 시드 $SEED"

# ---------------------------------------------------------------- #
# 0. 쓰기 점검 - isaac 쪽 cv2·imageio로 영상이 **실제로 남는지** 먼저 본다 (D187)
# ---------------------------------------------------------------- #
say "쓰기 점검 (D187 함정)"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH PYTHONPATH=. "$ISAAC" - <<'PY' > "$RUNS/logs/write_check.log" 2>&1
import sys
from pathlib import Path

import numpy as np

from scripts import f3_record as rc

out = Path("reports/video/f3_wiring/_write_check.mp4")
frames = []
for step in range(6):
    head = np.full((60, 160), 40 + step * 20, dtype=np.uint8)
    frames.append(rc.compose(head, {
        "detector": "write_check", "step": step, "latched": step > 2,
        "score": 0.5 + step / 20, "direction": -1.0, "action": 0.2,
        "bearing_deg": -12.0, "has_ball": True,
        "cell_left": 0.1 * step, "cell_right": 0.9 - 0.1 * step}, crop_rows=55))
got = rc.write_video(frames, out, fps=10.0)
size = out.stat().st_size if out.exists() else 0
print(got, "크기", size)
if not got.get("written") or size <= 0:
    print("쓰기 점검 실패 - 영상이 남지 않는다")
    sys.exit(3)
out.unlink()
print("쓰기 점검 통과")
PY
if [ $? -ne 0 ]; then
  say "멈춤 - 쓰기 점검 실패 ($RUNS/logs/write_check.log). 폐루프를 돌리지 않는다"
  exit 3
fi
tail -2 "$RUNS/logs/write_check.log" | tee -a "$STATE"

# ---------------------------------------------------------------- #
# 1. (c)2 바꿔치기 팔 셋 (D216)
# ---------------------------------------------------------------- #
run_arm() {
  local arm="$1" detector="$2"
  local out="reports/f3_swap/f3_swap_${arm}.json"
  local rec="reports/f3_swap/records_${arm}.json"
  if [ -f "$out" ]; then say "건너뜀 $arm (이미 있다: $out)"; return 0; fi
  say "착수 팔 $arm (안쪽 판독 $detector)"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$detector" --num_envs 32 --episodes 32 --seed "$SEED" \
      --surrogate off --timing "$TIMING" --readout-report "$READOUTS" \
      --swap-arm "$arm" --out "$out" --dump-closed-loop "$rec" \
      > "$RUNS/logs/arm_${arm}.log" 2>&1
  local code=$?
  if [ $code -ne 0 ] || [ ! -f "$out" ]; then
    say "실패 팔 $arm (코드 $code · $RUNS/logs/arm_${arm}.log)"
    return 1
  fi
  grep -E "폐루프 규칙 회피|바꿔치기" "$RUNS/logs/arm_${arm}.log" | tail -2 | tee -a "$STATE"
  say "완료 팔 $arm"
}

run_arm A circuit_shuffled_gf_s3 || exit 1
run_arm B circuit_gf             || exit 1
run_arm C circuit_gf             || exit 1

# ---------------------------------------------------------------- #
# 2. 녹화 - 같은 공 조건(같은 시드)으로 진짜 GF와 섞기 GF(s3) (D219)
# ---------------------------------------------------------------- #
run_record() {
  local detector="$1"
  local out="reports/f3_swap/f3_record_${detector}.json"
  if [ -f "$out" ]; then say "건너뜀 녹화 $detector"; return 0; fi
  say "착수 녹화 $detector (같은 시드 $SEED → 같은 공이 같은 순서로 온다)"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$detector" --num_envs 32 --episodes 32 --seed "$SEED" \
      --surrogate off --timing "$TIMING" --readout-report "$READOUTS" \
      --record on --record-envs 4 --record-dir "$VIDEO" --out "$out" \
      --dump-closed-loop "reports/f3_swap/records_record_${detector}.json" \
      > "$RUNS/logs/record_${detector}.log" 2>&1
  local code=$?
  if [ $code -ne 0 ] || [ ! -f "$out" ]; then
    say "실패 녹화 $detector (코드 $code · $RUNS/logs/record_${detector}.log)"
    return 1
  fi
  local n
  n=$(ls "$VIDEO"/*.mp4 2>/dev/null | wc -l)
  say "완료 녹화 $detector - 지금까지 영상 $n편"
  if [ "$n" -eq 0 ]; then
    say "멈춤 - 영상이 0편이다 (D187과 같은 자리). 다음 녹화를 돌리지 않는다"
    return 1
  fi
}

run_record circuit_gf            || exit 1
run_record circuit_shuffled_gf_s3 || exit 1

say "배치 끝 - 팔 3 · 녹화 2 · 영상 $(ls "$VIDEO"/*.mp4 2>/dev/null | wc -l)편"
