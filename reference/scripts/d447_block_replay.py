"""D447 - TTC 블록(무공 헛경보 3건 포함) CPU 재생: 저장 크롭 → 같은 작업자 경로 → 경보·발화 수·검출 여부."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scripts.d446_ttc_audit import NEW, run   # noqa: E402

out = {}
for ep in (0, 1):
    base = ROOT / f"data/derived/d447_main/gf_TTC_d321_0.15_ep{ep}"
    crops = np.load(f"{base}_crops.npz")["crops"]
    z = np.load(f"{base}.npz")
    r = run(crops, NEW, seed=20261203)
    cl = z["alarm"] > 0.5
    rows = []
    for e in range(crops.shape[1]):
        fc = int(np.argmax(cl[:, e])) if cl[:, e].any() else None
        fr = int(np.argmax(r["lat"][:, e])) if r["lat"][:, e].any() else None
        det = np.flatnonzero(r["detected"][:, e])
        rows.append({"env": e, "closed_loop_first_step": fc, "replay_first_frame": fr,
                     "replay_detected_before_alarm": (bool(len(det) and fr is not None and det[0] <= fr)),
                     "first_detected_frame": int(det[0]) if len(det) else None,
                     "max_count": float(r["count"][:, e].max())})
    out[f"ep{ep}"] = rows
(ROOT / "reports/d447/block_replay.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
