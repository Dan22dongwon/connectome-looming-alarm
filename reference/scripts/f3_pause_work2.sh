#!/usr/bin/env bash
# 일시정지 작업 2~5·8 — **재촬영한 일치 결합 캡처**(D121·D170)에서 다시 잰다.
# 1번(재촬영)과 3번(⑦ 해독기 적합)은 이미 끝났다.
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
CAP="data/derived/f3_capture_coincide"
say() { echo "=== $(date -u +%H:%M:%S) $*"; }

say "3b. ⑦ 해독기를 묶음에 합친다"
$PY - <<'PYEOF'
import json
from pathlib import Path
base = Path("reports/f3_alarm_decoders.json")
extra = Path("reports/f3_alarm_decoders_ttc.json")
a = json.loads(base.read_text(encoding="utf-8"))
b = json.loads(extra.read_text(encoding="utf-8"))
a["models"].update(b.get("models", {}))
a.setdefault("merged", []).append({"from": str(extra), "keys": list(b.get("models", {})),
                                   "note": "D163: ⑦도 다른 감지기와 같은 절차로 dev에서 적합했다"})
base.write_text(json.dumps(a, indent=1, ensure_ascii=False, default=str) + "\n",
                encoding="utf-8")
print("합친 키:", list(b.get("models", {})))
PYEOF
say "   합치기 exit=$?"

say "2. 재촬영 캡처로 감지기 성질·방향 해독기 적용 다시 (CPU)"
$PY scripts/f3_detect.py --speeds 10 --capture-dir "$CAP" \
    --out reports/f3_detect_coincide.json > reports/f3_detect_coincide.log 2>&1
say "   f3_detect exit=$?"
$PY scripts/f3_decoder_apply.py --speeds 10 --capture-dir "$CAP" \
    --out reports/f3_decoder_applied_coincide.json \
    > reports/f3_decoder_applied_coincide.log 2>&1
say "   f3_decoder_apply exit=$?"

say "4·5·8. 자료 × 판독(캡처) + 클립별 기록(인과·클립 최댓값 병기)"
$PY scripts/f3_alarm_timing.py --datasets capture --capture-dir "$CAP" \
    --dump-clips reports/f3_clip_records.json \
    --out reports/f3_alarm_timing_coincide.json \
    > reports/f3_alarm_timing_coincide.log 2>&1
say "   자료 × 판독 exit=$?"

say "4b. [탐색] 해독기 차원과 전이 손실"
$PY scripts/f3_dimension_probe.py --capture-dir "$CAP" \
    --out reports/f3_dimension_probe.json > reports/f3_dimension_probe.log 2>&1
say "   차원 탐색 exit=$?"

say "결과를 results/로 모은다"
$PY scripts/collect_results.py --apply > reports/f3_pause_collect.log 2>&1
say "끝. 남은 것: 6·7번 D160 관문 (사람이 보는 앞에서)"
