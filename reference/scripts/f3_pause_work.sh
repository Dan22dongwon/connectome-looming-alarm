#!/usr/bin/env bash
# 일시정지 동안 할 일 1~5·8 (D165 목록, 사용자 승인 2026-10-22).
#
# 배치가 **스스로 멈출 때까지 기다린 뒤** 순서대로 돌린다. GPU를 쓰는 일은 하나뿐이고
# (재촬영 84초) 나머지는 CPU다. 6·7번(D160 관문)은 **일부러 넣지 않았다** - 폐루프
# 코드를 처음 실제로 돌리는 일이라 사람이 보는 앞에서 돌리는 게 맞다.
#
#   setsid nohup bash scripts/f3_pause_work.sh >> reports/f3_pause_work.log 2>&1 &
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
CAP="data/derived/f3_capture_coincide"
STATE="runs/f3_main/state.json"

say() { echo "=== $(date -u +%H:%M:%S) $*"; }

say "배치가 멈출 때까지 기다린다 (state.json의 paused)"
while :; do
  if [ -f "$STATE" ] && $PY -c "
import json,sys
print('yes' if (json.load(open('$STATE')).get('paused') or None) else 'no')
" | grep -q yes; then break; fi
  sleep 60
done
say "배치가 멈췄다. 일시정지 작업을 시작한다"
$PY scripts/f3_main_batch.py --status || true

say "1. D121 재촬영 (일치 결합, GPU 약 84초) -> $CAP"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_capture.py \
    --speed 10 --num_envs 16 --episodes 4 --out-dir "$CAP" --coupling coincide \
    > reports/f3_capture_coincide.log 2>&1
say "   재촬영 exit=$?"

say "2. 재촬영 캡처로 감지기 성질 다시 (CPU)"
$PY scripts/f3_detect.py --speeds 10 --capture-dir "$CAP" \
    --out reports/f3_detect_coincide.json > reports/f3_detect_coincide.log 2>&1
say "   f3_detect exit=$?"
$PY scripts/f3_decoder_apply.py --speeds 10 --capture-dir "$CAP" \
    --out reports/f3_decoder_applied_coincide.json \
    > reports/f3_decoder_applied_coincide.log 2>&1
say "   f3_decoder_apply exit=$?"

say "3. ⑦ 경보 해독기 적합 (dev, 다른 감지기와 같은 절차)"
$PY scripts/f3_fit_alarm.py --detectors ttc_integrator \
    --out reports/f3_alarm_decoders_ttc.json > reports/f3_fit_alarm_ttc.log 2>&1
say "   ⑦ 적합 exit=$?"
$PY - <<'PYEOF' >> reports/f3_fit_alarm_ttc.log 2>&1
# 적합한 ⑦ 해독기를 기존 묶음에 **합친다** (다른 입력의 값은 건드리지 않는다)
import json
from pathlib import Path
base = Path("reports/f3_alarm_decoders.json")
extra = Path("reports/f3_alarm_decoders_ttc.json")
if base.is_file() and extra.is_file():
    a = json.loads(base.read_text(encoding="utf-8"))
    b = json.loads(extra.read_text(encoding="utf-8"))
    a["models"].update(b.get("models", {}))
    a.setdefault("merged", []).append({"from": str(extra), "keys": list(b.get("models", {}))})
    base.write_text(json.dumps(a, indent=1, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")
    print("merged:", list(b.get("models", {})))
PYEOF

say "4·5·8. 재촬영 캡처에서 자료 × 판독 다시 + 클립별 기록(인과·클립 최댓값 병기)"
$PY scripts/f3_alarm_timing.py --datasets capture --capture-dir "$CAP" \
    --dump-clips reports/f3_clip_records.json \
    --out reports/f3_alarm_timing_coincide.json \
    > reports/f3_alarm_timing_coincide.log 2>&1
say "   자료 × 판독 exit=$?"
$PY scripts/f3_dimension_probe.py --capture-dir "$CAP" \
    --out reports/f3_dimension_probe.json > reports/f3_dimension_probe.log 2>&1
say "   차원 탐색 exit=$?"

say "결과를 results/로 모은다"
$PY scripts/collect_results.py --apply > reports/f3_pause_collect.log 2>&1
say "끝. 남은 것: 6·7번 D160 관문 (사람이 보는 앞에서 돌린다)"
