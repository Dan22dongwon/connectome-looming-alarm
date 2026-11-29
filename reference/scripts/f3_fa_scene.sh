#!/usr/bin/env bash
# 헛경보 장면만 담는 짧은 패스 (D179의 장면 3, 2026-10-22 고침 뒤).
#
# 왜 따로 돌리나 `[확실]`: 3차 관문 실행의 **측정은 유효하고 다시 돌릴 이유가 없다**.
# 빠진 것은 예시 영상 한 종류이고, D179는 영상을 "예시이며 통계가 아니다"로 적는다.
# 그래서 관문 51분을 또 돌리지 않고, 헛경보가 가장 잦은 ②만 녹화 환경을 늘려 담는다.
#
# ⑥·④는 3차 실행에서 헛경보가 **0건**이라 담을 장면이 없다 - 그것이 측정 결과다.
# 이 패스의 숫자는 **쓰지 않는다**(표는 3차 실행 것이다). 출력은 전부 별 파일이다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
say() { echo "=== $(date -u +%H:%M:%S) $*"; }

say "② DN 패턴, 녹화 환경 8개로 헛경보 장면 담기 (약 12분 예상)"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
    --detectors circuit_pattern \
    --num_envs 32 --episodes 16 --seed 20271101 \
    --timing reports/f3_alarm_timing_coincide.json \
    --surrogate off \
    --record on --record-envs 8 \
    --record-dir reports/video/f3_false_alarm \
    --dump-closed-loop reports/f3_closed_loop_records_fa_scene.json \
    --out reports/f3_rule_gate_fa_scene.json \
    > reports/f3_fa_scene.log 2>&1
say "   exit=$?"
say "담긴 헛경보 장면:"
ls -la reports/video/f3_false_alarm/*false_alarm*.mp4 2>/dev/null || say "   (없음)"
say "전체 편수: $(ls reports/video/f3_false_alarm/*.mp4 2>/dev/null | wc -l)"
