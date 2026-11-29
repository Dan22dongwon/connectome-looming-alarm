"""D448 A - D447 경보 기록의 시간 일치성 감사 (CPU, 원시 기록 읽기만).

리셋 관문(resetcheck_TTC_d321, 1 s)과 비교 블록(gf_TTC_d321_0.15 ep0·ep1, 6 s)이 같은 실행 집합인지,
사례마다 환경 · 에피소드 · 리셋 기준 시각 · 실행 전체 시각 · 입력 크롭 · TTC 점수(→ 창 발화 수)를 기록한다.
점수 → 발화 수는 해독기 사상이 단조라 역으로 읽힌다(c = 0,1,2,3 → 0.1648, 0.2614, 0.3883, 0.5324).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_d446_plan as tp   # noqa: E402

DT = 0.02
D = ROOT / "data/derived/d447_main"
MODEL = json.loads((ROOT / "reports/f3_alarm_decoders.json").read_text())["models"]["ttc_integrator"]
SC = {c: tp.ttc_score(c, MODEL) for c in range(12)}


def score_to_count(s):
    if s <= 0:
        return None                                    # 기록 없음 (0으로 채운 자리)
    c = min(SC, key=lambda c: abs(SC[c] - s))
    return c if abs(SC[c] - s) < 1e-4 else None


def main():
    diag = json.loads((ROOT / "reports/d447/diag_main.json").read_text())
    # 실행 순서와 누적 스텝 (run_episode 호출 순서 그대로)
    order = []
    for b in diag["blocks"]:
        for r in b["episodes"]:
            T = np.load(ROOT / r["file"])["alarm"].shape[0]
            order.append((b["name"], r["ep"], r["file"], T))
    # 리셋 관문은 blocks에 없다 - 파일로 넣는다 (관문 블록 뒤, 비교 블록 앞에 G0 → TTC 순서로 실행)
    gate_end = [i for i, o in enumerate(order) if o[0].startswith("gate_")][-1]
    for arm in ("TTC_d321", "G0"):                      # 실행 순서 G0 → TTC (workers 사전 순서) - 앞에 끼우므로 역순
        f = f"data/derived/d447_main/resetcheck_{arm}_ep0.npz"
        order.insert(gate_end + 1, (f"resetcheck_{arm}", 0, f, np.load(ROOT / f)["alarm"].shape[0]))
    t0 = 0
    runs = []
    for name, ep, f, T in order:
        runs.append({"block": name, "ep": ep, "file": f, "steps": T, "run_step_start": t0})
        t0 += T
    reset_replay = json.loads((ROOT / "reports/d447/reset_replay.json").read_text())
    cases = []
    for run in runs:
        if "TTC" not in run["block"]:
            continue
        z = np.load(ROOT / run["file"])
        a = z["alarm"] > 0.5
        rec = None
        for b in diag["blocks"]:
            if b["name"] == run["block"]:
                rec = b["episodes"][run["ep"]]["episode_records"]
        for e in np.flatnonzero(a.any(0)):
            k = int(np.argmax(a[:, e]))
            has_ball = bool(rec["has_ball"][e]) if rec else False
            if has_ball:
                continue                                  # 공 에피소드는 헛경보 감사 대상이 아니다
            s = z["score"][:, e]
            recorded = bool((s > 0).any())
            crop_file = run["file"].replace(".npz", "_crops.npz")
            crops = np.load(ROOT / crop_file)["crops"]
            # 크롭 0번은 리셋 직후 관측(루프 시작 전) - 루프 인덱스 k의 경보는 크롭 k+1까지 본 결과다
            win = crops[max(0, k - 3):k + 2, e].astype(int)
            cases.append({
                "block": run["block"], "ep": run["ep"], "env": int(e), "loop_index_k": k,
                "t_since_reset_s": round((k + 1) * DT, 3),
                "t_run_s": round((run["run_step_start"] + k + 1) * DT, 3),
                "crop_file": crop_file, "crop_index_seen": k + 1,
                "crop_max_frame_diff_last5": int(np.abs(np.diff(win, axis=0)).max()) if len(win) > 1 else None,
                "crop_mean_gray": round(float(crops[k + 1, e].mean()), 2),
                "ttc_score_recorded": recorded,
                "ttc_score_at_alarm": round(float(s[k]), 6) if recorded else None,
                "ttc_counts_k-3..k": [score_to_count(float(x)) for x in s[max(0, k - 3):k + 1]] if recorded else None,
                "replay_seed20261203": (reset_replay["replay_seed20261203"] if run["block"].startswith("resetcheck") else None),
            })
    out = {"runs_in_order": runs, "cases": cases, "score_map": SC,
           "same_set": "아니다 - 리셋 관문(1 s, 명령 0)과 비교 블록(6 s)은 다른 run_episode 호출이다",
           "offset_note": ("리셋 관문 경보: 루프 인덱스 k = 38 → 리셋 뒤 (k+1)·dt = 0.78 s. 재생 0.80 s는 크롭 0번(리셋 관측)을 "
                           "한 프레임으로 셌기 때문이다(크롭 인덱스 39 = 루프 38). 같은 사건이다."),
           "recording_gap": "리셋 관문은 use_gf=False라 TTC 점수가 기록되지 않았다(f4_d447_ttc_diag.py: `if use_gf and signal is not None`). 점수는 CPU 재생(같은 씨, 완전 재현)으로 채운다."}
    (ROOT / "reports/d448/time_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for c in cases:
        print({k: v for k, v in c.items() if k not in ("replay_seed20261203", "crop_file")})
    print(out["same_set"])


if __name__ == "__main__":
    main()
