"""D439 E1 판독 (CPU) - RTX 영상에서 지평선·공을 읽고, 보정각을 사전등록 규칙으로 고르고, 경보 시간 여유를 다시 계산한다.

    env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/f4_e1_report.py --label main

입력: reports/d439/e1_raw_<label>.json · data/derived/e1_d439_<label>/{stand_gray,stand_block_end,ball_rounds}.npz
      reports/f3_closed_loop_records{,_v1c}.json (기록된 GF 경보, 이전 제어기·보정 - 시간 회계 점검용)
출력: reports/d439/e1_summary_<label>.json · reports/d439/images_<label>/*.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f4_e1_image as im           # noqa: E402
import f4_gf_control as gc         # noqa: E402
import f4_r0clip_profile as rp     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
#: 사전등록 (D439) `[확실]`
TOL_ROWS, SPREAD_ROWS = 2.0, 4.0
LEAD_PAPER_S = {"⑥ circuit_gf (논문 [N568])": 0.44, "⑧ camera_side (논문 [N569])": 0.22}


def q(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max())}


def horizon_part(raw, gray, frame_index, K):
    fy, cy, cx = K[1][1], K[1][2], K[0][2]
    far = 60.0                    # [확실] CameraCfg clipping_range 먼 면 (configs/F4_gf_r0clip.yaml)
    sch = raw["setup"]["e1_schedule"]
    block_steps = int(round(sch["block_s"] / 0.02))
    use = int(round(sch["use_last_s"] / 0.02))
    frames = {f["i"]: f for f in raw["frames"]}
    n = len(gray[0])
    per = {}            # 후보 → 환경 → 값 목록
    series = []
    fails = {}
    valid_pose = []
    for t, i in enumerate(frame_index):
        f = frames[int(i)]
        c = f["c"]
        rows = []
        for e in range(n):
            fit = im.horizon_fit(gray[t][e], cx=cx)
            h = f["cam_height_m"][e]
            ep = f["elev_pose_deg"][e]
            if fit is None:
                rows.append(None)
                continue
            e_img = rp.axis_elevation_from_edge(fit["row_at_cx"], h, fy=fy, cy=cy, far_m=far)
            pred_edge = rp.edge_row_from_elevation(ep, h, fy=fy, cy=cy, far_m=far)
            rows.append({"edge_row": fit["row_at_cx"], "e_img": e_img, "e_pose": ep,
                         "true_row": rp.horizon_row(e_img, fy=fy, cy=cy),
                         "edge_minus_pose_pred": fit["row_at_cx"] - pred_edge,
                         "roll_img": fit["roll_deg"], "roll_pose": f["roll_pose_deg"][e],
                         "resid": fit["resid_rms"]})
        ok = [r for r in rows if r]
        series.append({"t_s": f["t_s"], "phase": f["phase"], "c": c,
                       "true_row_median": float(np.median([r["true_row"] for r in ok])) if ok else None,
                       "e_axis_uncorrected_median": (float(np.median([r["e_img"] - c for r in ok])) if ok else None),
                       "fails": n - len(ok)})
        if f["phase"] == "stand" and f["s"] >= block_steps - use:
            key = f"{c:+.1f}"
            fails[key] = fails.get(key, 0) + (n - len(ok))
            for e, r in enumerate(rows):
                per.setdefault(key, {}).setdefault(e, []).append(r)
            valid_pose.extend(ok)
    table, env_med = {}, {}
    for key, envs in per.items():
        tr, cstar, dpose, roll_i, roll_p, edge = [], [], [], [], [], []
        missing_env = 0
        for e, rs in envs.items():
            good = [r for r in rs if r]
            if not good:
                missing_env += 1
                continue
            tr.append(float(np.median([r["true_row"] for r in good])))
            cstar.append(float(np.median([float(key) - r["e_img"] for r in good])))
            dpose.append(float(np.median([r["edge_minus_pose_pred"] for r in good])))
            roll_i.append(float(np.median([r["roll_img"] for r in good])))
            roll_p.append(float(np.median([r["roll_pose"] for r in good])))
            edge.append(float(np.median([r["edge_row"] for r in good])))
        env_med[key] = tr
        table[key] = {"true_horizon_row": q(tr), "edge_row": q(edge),
                      "measured_level_correction_deg": q(cstar),
                      "edge_minus_pose_prediction_rows": q(dpose),
                      "roll_img_deg": q(roll_i), "roll_pose_deg": q(roll_p),
                      "frames_failed": fails.get(key, 0), "envs_without_fit": missing_env, "envs": len(envs)}
    pick = im.pick_correction({k: v["true_horizon_row"] for k, v in table.items()}, cy=cy,
                              tol_rows=TOL_ROWS, spread_rows=SPREAD_ROWS)
    pooled_cstar = q([x for v in table.values() for x in ([v["measured_level_correction_deg"]["median"]]
                                                          if v["measured_level_correction_deg"] else [])])
    # 후보와 보정 후 광축의 기울기 (1이면 보정이 그대로 광축을 든다)
    cs = sorted(table, key=float)
    xs = [float(c) for c in cs]
    ys = [(table[c]["true_horizon_row"]["median"] if table[c]["true_horizon_row"] else np.nan) for c in cs]
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 and np.all(np.isfinite(ys)) else None
    return {"intrinsics": {"fx": K[0][0], "fy": fy, "cx": cx, "cy": cy}, "far_clip_m": far,
            "by_candidate": table, "pick": pick, "measured_level_correction_pooled": pooled_cstar,
            "rows_per_deg_slope": slope, "series": series}


def ball_part(raw, K):
    sch = raw["setup"]["e1_schedule"]
    launch_off = int(round(sch["launch_at_s"] / 0.02))
    fsteps = int(sch["flight_steps"])
    flight = float(sch["flight_s"])
    cx, cy = K[0][2], K[1][2]
    w, h = 160, 120
    rounds = {}
    for f in raw["frames"]:
        if f["phase"] != "ball":
            continue
        j = f["s"] - launch_off
        if j < 0 or j >= fsteps:
            continue
        rounds.setdefault((f["k"], f["c"]), []).append((j, f))
    plans = {int(k): v for k, v in raw["plans"].items()}
    by_c = {}
    for (k, c), fr in sorted(rounds.items()):
        fr.sort(key=lambda x: x[0])
        n = len(fr[0][1]["ball_img"])
        for e in range(n):
            seq = [(j, f["ball_img"][e], f["ball_proj"][e]) for j, f in fr]
            rem = [flight - (j + 1) * 0.02 for j, _, _ in seq]
            det = [s["pixels"] > 0 for _, s, _ in seq]
            in_gf = [s["in_gf_pixels"] > 0 for _, s, _ in seq]
            cen_gf = [bool(s["centroid_in_gf"]) for _, s, _ in seq]
            first_det = im.first_index(det)
            first_gf = im.first_index(in_gf)
            last_gf = im.last_index(in_gf)
            err = []
            for (_, s, p), d in zip(seq, det):
                inside = 3 <= p[0] <= w - 4 and 3 <= p[1] <= h - 4 and p[2] > 0
                if d and inside:
                    err.append(math.hypot(s["u"] - p[0], s["v"] - p[1]))
            s0, p0 = seq[0][1], seq[0][2]
            row = {"k": k, "env": e, "bearing_deg": plans[k][e]["bearing_deg"],
                   "aim_dy_m": plans[k][e]["aim_dy_m"],
                   "t0_row_img": s0["v"], "t0_row_proj": p0[1], "t0_col_img": s0["u"], "t0_col_proj": p0[0],
                   "first_detect_remaining_s": None if first_det is None else rem[first_det],
                   "gf_entry_remaining_s": None if first_gf is None else rem[first_gf],
                   "gf_exit_remaining_s": None if last_gf is None else rem[last_gf],
                   "gf_frames_any": int(sum(in_gf)), "gf_frames_centroid": int(sum(cen_gf)),
                   "frames": len(seq), "detect_frames": int(sum(det)),
                   "proj_err_px_median": float(np.median(err)) if err else None,
                   "gray_contrast_t0": s0.get("gray_contrast"),
                   "t0_in_gf": bool(s0["in_gf_pixels"] > 0)}
            by_c.setdefault(f"{c:+.1f}", []).append(row)
    summary = {}
    for c, rows in by_c.items():
        nb = len(rows)
        summary[c] = {
            "episodes": nb,
            "t0_row_img": q([r["t0_row_img"] for r in rows]),
            "t0_row_proj": q([r["t0_row_proj"] for r in rows]),
            "t0_in_gf_share": sum(r["t0_in_gf"] for r in rows) / nb,
            "ever_in_gf_share": sum(r["gf_entry_remaining_s"] is not None for r in rows) / nb,
            "gf_entry_remaining_s": q([r["gf_entry_remaining_s"] for r in rows]),
            "gf_exit_remaining_s": q([r["gf_exit_remaining_s"] for r in rows]),
            "gf_frames_centroid_share": float(np.sum([r["gf_frames_centroid"] for r in rows])
                                              / np.sum([r["frames"] for r in rows])),
            "first_detect_remaining_s": q([r["first_detect_remaining_s"] for r in rows]),
            "never_detected": sum(r["first_detect_remaining_s"] is None for r in rows),
            "proj_err_px_median": q([r["proj_err_px_median"] for r in rows]),
            "gray_contrast_t0": q([r["gray_contrast_t0"] for r in rows]),
            "by_bearing": {f"{b:+.1f}": {
                "n": sum(1 for r in rows if r["bearing_deg"] == b),
                "t0_row_img_median": (q([r["t0_row_img"] for r in rows if r["bearing_deg"] == b]) or {}).get("median"),
                "t0_col_img_median": (q([r["t0_col_img"] for r in rows if r["bearing_deg"] == b]) or {}).get("median"),
                "gf_exit_remaining_s_median": (q([r["gf_exit_remaining_s"] for r in rows
                                                  if r["bearing_deg"] == b]) or {}).get("median")}
                for b in sorted({r["bearing_deg"] for r in rows})},
        }
    return summary, by_c


def timing_part(ball_summary):
    """경보 시간 여유 - D438 회계의 중복을 고친 값과 나란히 (D439 ⑦)."""
    clear = gc.CLEAR_0P22_S
    out = {"accounting": {
        "remaining_s_definition": ("[확실] f3_closed_loop.py:773 lead = (launch_step + flight − step)/fps, step = 경보를 "
                                   "계산한 프레임의 에피소드 스텝(f3_env.py:543에서 +1 뒤 :634에서 신호 계산). 그 신호를 본 "
                                   "명령은 다음 물리 구간(step·dt부터)에 작동하므로 remaining_s는 **명령이 작동하기 시작하는 "
                                   "순간부터 충돌까지**다 → L4의 한 스텝(0.02 s)을 따로 빼면 중복이다"),
        "lead_0p22_0p44": ("[확실] 0.22·0.44 s는 논문의 **경보 선행** 중앙값(⑧ [N569] · ⑥ [N568])이다 - 지연이 아니다. "
                           "D438은 이것을 기록된 선행(remaining_s)에서 **한 번 더** 뺐다 → 중복"),
        "clear_definition": "[확실] D430 P: 명령 계단 시각 → 0.22 m 통과 (중앙값 좌 0.365 · 우 0.37125 s)"}}
    rows = []
    for name in ("f3_closed_loop_records.json", "f3_closed_loop_records_v1c.json"):
        recs = json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))["rows"]
        for det in ("circuit_gf",):
            rs = [r for r in recs if r["detector"] == det]
            ball = [r for r in rs if r.get("has_ball")]
            rem = [float(r["remaining_s"]) for r in ball if r.get("alarmed") and r.get("remaining_s") is not None]
            for side, cl in clear.items():
                d438_0 = sum(gc.margin_s(v, 0.0, cl) >= 0 for v in rem)
                d438_22 = sum(gc.margin_s(v, 0.22, cl) >= 0 for v in rem)
                fixed = sum(gc.margin_s(v, 0.0, cl, l4_delay_s=0.0) >= 0 for v in rem)
                rows.append({"records": name, "detector": det, "side": side, "ball_episodes": len(ball),
                             "lead_median_s": float(np.median(rem)) if rem else None,
                             "D438_extra0": d438_0 / len(ball), "D438_extra0p22": d438_22 / len(ball),
                             "D439_corrected": fixed / len(ball),
                             "margin_median_s_corrected": float(np.median(rem)) - cl if rem else None})
    out["recorded_closed_loop"] = rows
    out["paper_leads"] = {k: {"left_margin_s": v - clear["left"], "right_margin_s": v - clear["right"]}
                          for k, v in LEAD_PAPER_S.items()}
    out["e1_visibility_bound"] = {
        c: {"gf_entry_remaining_median_s": (s["gf_entry_remaining_s"] or {}).get("median"),
            "gf_exit_remaining_median_s": (s["gf_exit_remaining_s"] or {}).get("median"),
            "first_detect_remaining_median_s": (s["first_detect_remaining_s"] or {}).get("median"),
            "note": "[확실] 공이 GF 영역(상단 55행)에 처음 보이는 순간의 남은 시간 = 이 카메라 기하에서 GF 경보 선행의 **상한**"}
        for c, s in ball_summary.items()}
    return out


def images(raw, label, horizon, K, chosen):
    from PIL import Image, ImageDraw

    fdir = ROOT / raw["frames_dir"]
    od = ROOT / "reports" / "d439" / f"images_{label}"
    od.mkdir(parents=True, exist_ok=True)
    stand = np.load(fdir / "stand_block_end.npz")
    order = raw["order"]
    S = 4
    tiles = []
    for k in range(len(order) // 2):           # 정방향 블록
        img = Image.fromarray(stand[f"k{k}"][0]).resize((160 * S, 120 * S), Image.NEAREST)
        d = ImageDraw.Draw(img)
        g = im.gray(stand[f"k{k}"][0])
        fit = im.horizon_fit(g, cx=K[0][2])
        d.line([(0, 55 * S), (160 * S, 55 * S)], fill=(0, 200, 0), width=2)
        d.line([(0, (K[1][2] + 0.5) * S), (160 * S, (K[1][2] + 0.5) * S)], fill=(0, 90, 255), width=1)
        if fit:
            y = (fit["row_at_cx"] + 0.5) * S
            d.line([(0, y), (160 * S, y)], fill=(255, 0, 0), width=1)
        d.text((6, 6), f"c={order[k]:+.1f} deg  env0  edge={fit['row_at_cx']:.1f}" if fit else f"c={order[k]:+.1f}",
               fill=(0, 0, 0))
        tiles.append(img)
    W = sum(t.width for t in tiles)
    panel = Image.new("RGB", (W, tiles[0].height), "white")
    x = 0
    for t in tiles:
        panel.paste(t, (x, 0))
        x += t.width
    panel.save(od / "standing_by_candidate.png")
    ball = np.load(fdir / "ball_rounds.npz")
    sch = raw["setup"]["e1_schedule"]
    launch_off = int(round(sch["launch_at_s"] / 0.02))
    flight = float(sch["flight_s"])
    for k, c in enumerate(order[:len(order) // 2]):
        if chosen is not None and f"{c:+.1f}" != chosen and k != 0:
            continue
        arr = ball[f"k{k}"]                       # (프레임, 환경, H, W, 3)
        rows_img = []
        for e in range(min(4, arr.shape[1])):
            cells = []
            for j in (0, 5, 10, 15, 20, 25, 28):
                fr = Image.fromarray(arr[launch_off + j, e]).resize((160 * 2, 120 * 2), Image.NEAREST)
                dd = ImageDraw.Draw(fr)
                dd.line([(0, 55 * 2), (320, 55 * 2)], fill=(0, 200, 0), width=1)
                dd.text((4, 4), f"rem {flight - (j + 1) * 0.02:.2f}s", fill=(0, 0, 0))
                cells.append(fr)
            rows_img.append(cells)
        P = Image.new("RGB", (320 * 7, 240 * len(rows_img)), "white")
        for r, cells in enumerate(rows_img):
            for cc, fr in enumerate(cells):
                P.paste(fr, (cc * 320, r * 240))
        P.save(od / f"ball_sequence_c{c:+.1f}.png")
    return str(od.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="main")
    a = ap.parse_args()
    raw = json.loads((ROOT / "reports/d439" / f"e1_raw_{a.label}.json").read_text(encoding="utf-8"))
    K = raw["intrinsics_K"]
    sg = np.load(ROOT / raw["frames_dir"] / "stand_gray.npz")
    hz = horizon_part(raw, sg["gray"], sg["frame_index"], K)
    bs, _ = ball_part(raw, K)
    tm = timing_part(bs)
    imgdir = images(raw, a.label, hz, K, hz["pick"]["chosen"])
    out = {"registered": "D439", "label": a.label, "horizon": hz, "ball": bs, "timing": tm,
           "images_dir": imgdir, "gpu_timings_s": raw["timings_s"], "runtime_s": raw["runtime_s"]}
    p = ROOT / "reports/d439" / f"e1_summary_{a.label}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"pick": hz["pick"], "pooled": hz["measured_level_correction_pooled"],
                      "slope_rows_per_deg": hz["rows_per_deg_slope"]}, ensure_ascii=False, indent=1))
    for c, v in hz["by_candidate"].items():
        print(c, "참지평선", {k: round(x, 2) for k, x in v["true_horizon_row"].items() if k != "n"} if v["true_horizon_row"] else None,
              "c*", round(v["measured_level_correction_deg"]["median"], 3) if v["measured_level_correction_deg"] else None,
              "edge−pose", round(v["edge_minus_pose_prediction_rows"]["median"], 3) if v["edge_minus_pose_prediction_rows"] else None,
              "fail", v["frames_failed"])
    for c, v in bs.items():
        print(c, "t0행 img", round(v["t0_row_img"]["median"], 1) if v["t0_row_img"] else None,
              "proj", round(v["t0_row_proj"]["median"], 1), "t0 GF", round(v["t0_in_gf_share"], 3),
              "GF 진입 rem", v["gf_entry_remaining_s"] and round(v["gf_entry_remaining_s"]["median"], 3),
              "GF 이탈 rem", v["gf_exit_remaining_s"] and round(v["gf_exit_remaining_s"]["median"], 3),
              "미검출", v["never_detected"], "투영오차", v["proj_err_px_median"] and round(v["proj_err_px_median"]["median"], 2))
    for r in tm["recorded_closed_loop"]:
        print(r)


if __name__ == "__main__":
    main()
