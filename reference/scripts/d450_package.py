"""D450 - 확인 실험 결과를 results/로 묶는다 (분석 결과 + 실행 기록의 출처 · 관문 · 시간, 원시 줄 제외)."""
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    run = json.loads((ROOT / "reports/d450/confirm_main.json").read_text())
    ana = json.loads((ROOT / "reports/d450/confirm_analysis.json").read_text())
    c = subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], cwd=ROOT).decode().strip()
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    keep = {k: run.get(k) for k in ("registered", "seed", "provenance", "blocks_order", "primary", "secondary", "exploratory",
                                    "gate", "reset_check", "park_profile", "timings_s", "stopped_for_budget", "r0clip_runtime",
                                    "flight_s", "hold", "pose1_gate_problems_total")}
    keep["block_wall_s"] = [{"name": b["name"], "wall_s": b["wall_s"]} for b in run["blocks"]]
    out = {"_provenance": {"source": "reports/d450/confirm_main.json · confirm_analysis.json · data/derived/d450_main/*.npz",
                           "script": "scripts/f4_d450_confirm.py · d450_analysis.py · d450_package.py", "run_id": "d450_main",
                           "generating_commit_inferred": run["provenance"]["head"][:8], "collected_at_commit": c, "collected_at": now},
           "registered": "D450 (docs/d450_prereg.md, cb110d41)", "run": keep, "analysis": ana}
    p = ROOT / "results/f4/f4_d450_confirm.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    b = p.read_bytes()
    m = ROOT / "results/MANIFEST.csv"
    t = m.read_text()
    if "f4_d450_confirm.json" not in t:
        m.write_text(t + f"results/f4/f4_d450_confirm.json,f4,reports/d450/confirm_*.json,scripts/f4_d450_confirm.py · d450_analysis.py,d450_main,"
                         f"{run['provenance']['head'][:8]},{c},{now},{hashlib.sha256(b).hexdigest()[:12]},{len(b)},,D450 GF 대 TTC 256쌍 확인 실험 (사전등록 cb110d41)\n")
    print(len(b))


if __name__ == "__main__":
    main()
