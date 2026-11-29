"""D449 B - '동일 입력 · 동일 설정' 정확 재현 시험: D447/D448 폐루프 TTC 블록의 저장 크롭을 작업자와 같은
에피소드 번호(작업자의 전역 리셋 계수)로 재생해, 환경 · 시각까지 폐루프 경보와 일치하는지 본다."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scripts.d446_ttc_audit import NEW   # noqa: E402


def run_ep(clips, seed, episode):
    from scripts.f3_detector_worker import _FakeEnv, build_signal
    from src.encoder import features as fe
    T, n = clips.shape[:2]
    setup = {"detector": "ttc_integrator", "n_envs": n, "rows": fe.CLOSED_LOOP_ROWS, "cols": 160, "fps": 50.0,
             "seed": seed, "timing": str(ROOT / NEW), "alarm_decoders": str(ROOT / "reports/f3_alarm_decoders.json"),
             "decoders": str(ROOT / "reports/f3_decoders.json"), "pilot_config": str(ROOT / "configs/F3_connectome.yaml")}
    sig, holder, _ = build_signal(setup)
    if episode is not None:
        sig.reset_envs(list(range(n)), episode=episode)
    env = _FakeEnv(n)
    lat = np.zeros((T, n), bool)
    for t in range(T):
        holder["frames"] = np.ascontiguousarray(clips[t])
        a, _ = sig(env, 0)
        lat[t] = np.asarray([float(x) for x in a]) > 0.5
    return lat


def compare(label, seed, order):
    """order = [(파일 접두, 에피소드 후보...)]: 작업자 수명 동안 이 팔이 본 블록 순서."""
    out = []
    for stem, cands in order:
        crops = np.load(ROOT / f"{stem}_crops.npz")["crops"]
        z = np.load(ROOT / f"{stem}.npz")
        cl = z["alarm"] > 0.5
        for ep in cands:
            lat = run_ep(crops, seed, ep)
            # 크롭 0번 = 리셋 관측 → 재생 프레임 t+1 = 루프 t
            rep = lat[1:cl.shape[0] + 1]
            fc = [int(np.argmax(cl[:, e])) if cl[:, e].any() else None for e in range(cl.shape[1])]
            fr = [int(np.argmax(rep[:, e])) if rep[:, e].any() else None for e in range(cl.shape[1])]
            agree = sum(a == b for a, b in zip(fc, fr))
            out.append({"run": label, "stem": stem, "episode_arg": ep, "envs_first_alarm_identical": agree,
                        "n_envs": len(fc), "mismatch": [(e, a, b) for e, (a, b) in enumerate(zip(fc, fr)) if a != b][:8]})
            print(out[-1], flush=True)
    return out


res = []
res += compare("D447", 20261203, [("data/derived/d447_main/resetcheck_TTC_d321_ep0", (None, 0, 1)),
                                  ("data/derived/d447_main/gf_TTC_d321_0.15_ep0", (1, 2)),
                                  ("data/derived/d447_main/gf_TTC_d321_0.15_ep1", (2, 3))])
res += compare("D448", 20261206, [("data/derived/d448_main/resetcheck_TTC_d321_ep0", (0,)),
                                  ("data/derived/d448_main/gf_TTC_d321_0.15_ep0", (1,)),
                                  ("data/derived/d448_main/gf_TTC_d321_0.15_ep1", (2,))])
(ROOT / "reports/d449/exact_replay.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
