"""D448 g3 - TTC 무공 경보가 영상 검출 없이 났는지: 저장 크롭(작업자 입력 그대로)을 같은 경로로 재생해 검출 여부를 본다.
검출은 영상만의 결정적 함수라 Poisson 흐름이 달라도 같다."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scripts.d446_ttc_audit import NEW, run   # noqa: E402

summ = json.loads((ROOT / "reports/d448/diag_summary.json").read_text())
diag = json.loads((ROOT / "reports/d448/diag_main.json").read_text())
b = [b for b in diag["blocks"] if b["name"] == "gf_TTC_d321_0.15"][0]
out = {"null_alarms": [], "null_episodes_detected_any": 0, "null_n": 0}
for r in b["episodes"]:
    crops = np.load(ROOT / r["file"].replace(".npz", "_crops.npz"))["crops"][1:]
    res = run(crops, NEW, seed=20261206)
    for e, hb in enumerate(r["episode_records"]["has_ball"]):
        if hb:
            continue
        out["null_n"] += 1
        det = np.flatnonzero(res["detected"][:, e])
        out["null_episodes_detected_any"] += int(len(det) > 0)
        for x in summ["arms"]["TTC_d321"]["null_alarms"]:
            if x["ep"] == r["ep"] and x["env"] == e:
                k = int(round(x["t_s"] / 0.02)) - 1
                out["null_alarms"].append({**x, "detected_frames_before_alarm": int((det <= k).sum()),
                                           "crop_max_frame_diff": int(np.abs(np.diff(crops[:k + 2, e].astype(int), axis=0)).max())})
out["g3_replay_no_detection"] = all(x["detected_frames_before_alarm"] == 0 for x in out["null_alarms"])
(ROOT / "reports/d448/null_replay.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
summ["gates"]["g3_replay_no_detection"] = out["g3_replay_no_detection"]
summ["gates"]["all_pass"] = all(v is True for k, v in summ["gates"].items() if k.startswith("g"))
(ROOT / "reports/d448/diag_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
print(json.dumps(out, ensure_ascii=False)); print(summ["gates"])
