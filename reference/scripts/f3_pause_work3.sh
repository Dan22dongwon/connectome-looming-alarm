#!/usr/bin/env bash
# 일시정지 작업 1번 (사용자 승인 순서, 37절) — **D160 관문 재실행 + 녹화(D179)를
# 한 실행에서**. 새로 심은 측정(D174: 에피소드 단위 헛경보율·쪽 뒤집힘·참/헛 경보별
# 회피율·공 없는 이동량)은 폐루프 기록으로 떨어지고, 그 기록에서 표를 만든다.
#
# 설정은 D160 실행과 **같다**(32환경 · episodes 16 · 시드 20271101 · 임계값은
# 재촬영 캡처 보정값 · 대리 신호 on). 다른 것은 `--record on` 하나다.
#
# 앞선 D160 결과(`reports/f3_rule_gate.json`, 33절 표의 출처)는 **덮지 않는다**
# (규칙 4) - 재실행은 `_record` 접미사로 따로 쓴다.
#
#   setsid nohup bash scripts/f3_pause_work3.sh >> reports/f3_pause_work3.log 2>&1 &
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
GATE="reports/f3_rule_gate_record.json"
RECORDS="reports/f3_closed_loop_records.json"

say() { echo "=== $(date -u +%H:%M:%S) $*"; }

say "1. D160 관문 재실행 + 녹화 (GPU, 약 70~75분 예상)"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
    --detectors circuit_pattern,circuit_gf,circuit_shuffled,engineered,ttc_integrator \
    --num_envs 32 --episodes 16 --seed 20271101 \
    --timing reports/f3_alarm_timing_coincide.json \
    --surrogate on --surrogate-variants full \
    --record on --record-envs 4 \
    --dump-closed-loop "$RECORDS" \
    --out "$GATE" \
    > reports/f3_rule_gate_record.log 2>&1
code=$?
say "   관문+녹화 exit=$code"
if [ "$code" -ne 0 ]; then
  say "관문이 실패했다. 표는 만들지 않는다 (빈 표를 만들면 분모가 사라진다, 규칙 5)"
  exit "$code"
fi

say "2. 헛경보 대 폐루프 회피율 표 (새로 돌리는 것 없음, 기록을 다시 읽는다)"
$PY scripts/f3_fa_table.py --gate "$GATE" --records "$RECORDS" \
    --out reports/f3_fa_table.json > reports/f3_fa_table.log 2>&1
say "   표 exit=$?"

say "3. 녹화된 장면 목록"
ls -la reports/video/f3/ 2>/dev/null | tail -40 || say "   (영상 폴더가 없다)"

say "끝. 다음은 순서 2번 (대리 표 재구성 + (나) 재측정)"
