"""D447 - TTC 리셋 관문 경보 1건의 CPU 재생: 폐루프에서 작업자에 들어간 크롭 그대로 (씨 20261203, n_envs 32)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scripts.d446_ttc_audit import NEW, run, summ   # noqa: E402

crops = np.load(ROOT / "data/derived/d447_main/resetcheck_TTC_d321_ep0_crops.npz")["crops"]
z = np.load(ROOT / "data/derived/d447_main/resetcheck_TTC_d321_ep0.npz")
out = {"crops_shape": list(crops.shape), "max_abs_frame_diff": float(np.abs(np.diff(crops.astype(int), axis=0)).max()),
       "closed_loop_alarm_envs": np.flatnonzero(z["alarm"].max(0) > 0.5).tolist()}
for seed in (20261203, 20261204, 20261205):
    r = run(crops, NEW, seed=seed)
    out[f"replay_seed{seed}"] = dict(summ(r), alarm_envs=np.flatnonzero(r["lat"].any(0)).tolist(),
                                    max_count=float(r["count"].max()))
(ROOT / "reports/d447/reset_replay.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
