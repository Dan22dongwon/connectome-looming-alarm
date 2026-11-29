#!/usr/bin/env bash
# 일시정지 작업 **2번** (사용자 승인 순서, 37절) — ②③④⑦의 대리 표를 **폐루프
# 기록으로 재구성**하고 기준 (나)를 다시 잰다 (D173 재측정).
#
# 무엇이 달라지나 `[확실]`: 지금까지 대리 표는 **캡처 클립**(`f3_clip_records.json`)에서
# 만들었다. 이번에는 3차 관문 실행이 남긴 **폐루프 기록**에서 만든다 - 같은 꼴이지만
# (1) 조용한 에피소드가 줄로 남아 **분모가 보존**되고(규칙 5) (2) **로봇의 반응이
# 포함**된다. 표가 성립하는지는 CPU로 미리 확인했다(공 분모 575~587, 무공 579~628,
# 헛경보율이 측정값과 일치).
#
# 폐루프는 **다시 돌리지 않는다**: `--closed-loop off --previous`로 3차 실행의 줄을
# 그대로 쓴다(48분 아낀다, D174). 앞선 줄이 없으면 스크립트가 아니라 관문이 멈춘다(규칙 5).
# ⑥은 사용자 순서의 목록(②③④⑦)에 없다 - 이미 (나)를 통과했다.
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
PREV="reports/f3_rule_gate_record.json"
OUT="reports/f3_rule_gate_rebuilt.json"
say() { echo "=== $(date -u +%H:%M:%S) $*"; }

say "2. 대리 표 재구성 + (나) 재측정 — ②③④⑦ (약 40분 예상)"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
    --detectors circuit_pattern,circuit_shuffled,engineered,ttc_integrator \
    --num_envs 32 --episodes 16 --seed 20271101 \
    --timing reports/f3_alarm_timing_coincide.json \
    --closed-loop off --previous "$PREV" \
    --clip-records reports/f3_closed_loop_records.json \
    --surrogate on --surrogate-variants full \
    --out "$OUT" \
    > reports/f3_rule_gate_rebuilt.log 2>&1
code=$?
say "   재구성 exit=$code"
[ "$code" -ne 0 ] && exit "$code"

say "3. 재구성 전/후 비교"
$PY - <<'PYEOF'
import json
new = {r["detector"]: r for r in json.load(open("reports/f3_rule_gate_rebuilt.json"))["rows"]
       if str(r.get("signal","")).startswith("충실도")}
old = {r["detector"]: r for r in json.load(open("reports/f3_rule_gate_record.json"))["rows"]
       if str(r.get("signal","")).startswith("충실도")}
name = {"circuit_pattern":"② DN 패턴","circuit_shuffled":"③ 섞은 회로",
        "engineered":"④ 공학식","ttc_integrator":"⑦ 단순 적분"}
print(f"{'입력':12s} {'폐루프':>7s} {'대리(클립)':>10s} {'대리(폐루프)':>12s} {'간격 전':>7s} {'간격 후':>7s} {'(나)':>5s}")
print("-"*70)
for k, label in name.items():
    o, n = old.get(k), new.get(k)
    if not n:
        print(f"{label:12s} (재구성 줄이 없다 - 세지 않고 적는다)"); continue
    go = abs(o["surrogate"] - o["closed_loop"]) if o else float("nan")
    gn = abs(n["surrogate"] - n["closed_loop"])
    print(f"{label:12s} {n['closed_loop']:7.4f} "
          f"{(o['surrogate'] if o else float('nan')):10.4f} {n['surrogate']:12.4f} "
          f"{go:7.3f} {gn:7.3f} {'통과' if n['overlap'] else '미달':>5s}")
PYEOF
say "끝. 다음은 순서 3번 (재판정 배치)"
