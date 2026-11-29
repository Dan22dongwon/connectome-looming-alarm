"""D440 요약 - ①~⑤ CPU 분석을 결과 파일 하나로 모은다 (입력: reports/d440/*.json · reports/d439/* · 기록 묶음).

    env -u PYTHONPATH .venv/bin/python scripts/d440_summary.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_gf_control as gc   # noqa: E402


def load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def main():
    rep = load("reports/d440/gf_replay_e1.json")
    kin = load("reports/d440/replay_kinematic.json")
    hit = load("reports/d440/hit_geometry.json")
    hitc = load("reports/d440/hit_geometry_center.json")
    e1 = load("reports/d439/e1_summary_main.json")
    rec = {}
    for name in ("f3_closed_loop_records.json", "f3_closed_loop_records_v1c.json"):
        rows = [r for r in load("reports/" + name)["rows"] if r["detector"] == "circuit_gf"]
        ball = [r for r in rows if r.get("has_ball")]
        al = [r for r in ball if r.get("alarmed")]
        rem = [float(r["remaining_s"]) for r in al if r.get("remaining_s") is not None]
        rec[name] = {"ball_episodes": len(ball), "alarmed": len(al), "remaining_recorded": len(rem),
                     "by_required_lead_s": {f"{t:.3f}": {"numerator": sum(v >= t for v in rem),
                                                        "denominator": len(ball),
                                                        "share": sum(v >= t for v in rem) / len(ball)}
                                            for t in (0.365, 0.37125, 0.38, 0.40, 0.44, 0.46, 0.52)}}
    need = [{k: c[k] for k in ("bearing_deg", "aim_dy_m", "mode", "dodge", "lead_needed_s",
                               "lateral_at_arrival_for_needed_m")} for c in hit["cases"] + hitc["cases"]]
    out = {
        "registered": "D440 (CPU 분석 · GPU 0 · 폐루프 0)",
        "q1_three_times": {
            "geometric_level_correction_deg": -2.58, "config_deg": -2.6,
            "gf_region_entry": {c: {"t0_in_gf_share": e1["ball"][c]["t0_in_gf_share"],
                                    "gf_entry_remaining_s": e1["ball"][c]["gf_entry_remaining_s"],
                                    "centroid_in_gf_frame_share": e1["ball"][c]["gf_frames_centroid_share"]}
                                for c in e1["ball"]},
            "gf_alarm_replay": {c: {k: v[k] for k in ("clips", "alarm_in_time", "alarm_rate_ci95",
                                                      "pre_launch_alarms", "alarm_remaining_s",
                                                      "alarm_after_gf_entry_s", "direction_correct",
                                                      "direction_judged", "lead_ge_clear_left")}
                                for c, v in rep["by_candidate"].items()},
            "null_blocks": rep["null_blocks"], "replay_calibration": rep.get("calibration"),
            "data_limits": rep["data_limits"]},
        "q2_d439_numbers": {
            "0.50_and_0.86": ("[확실] **비율**(단위 없음)이다: 분자 = 공 에피소드 중 경보가 있고 remaining_s − 0.365 ≥ 0, "
                              "분모 = **공이 있는 모든 에피소드**(경보 없음 포함). 0.50 = 281/561 (f3_closed_loop_records.json), "
                              "0.86 = 991/1157 (_v1c). 우 0.37125 s도 같은 분자(기록이 0.02 s 격자라)"),
            "+0.015_+0.055": "[확실] 초 단위: 경보 있는 에피소드의 remaining_s 중앙값(0.38 / 0.42 s) − 0.365 s",
            "records": rec},
        "q3_hit_geometry": {"model": hit["model"], "limits": hit["limits"],
                            "standing_offset_sweep": [{k: s[k] for k in ("bearing", "dy", "hit")}
                                                      for s in hit["standing_offset_sweep"]],
                            "lead_needed": need,
                            "replay_kinematic": {c: {k: v[k] for k in ("clips", "kinematic_avoid", "rate")}
                                                 for c, v in kin["by_candidate"].items()}},
        "q4_l3": {"fk_d439": "단순 규칙 대 전체 FK: |b| ≥ 5° 쪽 불일치 0, 오차 최대 3.0° (D439)",
                  "synthetic_band": {"azimuth_plus_torso_wrong": [393, 7056], "max_abs_bearing_deg": 2.4,
                                     "side_only_head_frame_wrong": [2376, 7056], "side_only_max_abs_bearing_deg": 4.9,
                                     "grid": "허리 −6~6° · 머리 피치 −10~9.7° · 롤 ±3° · 거리 1~6 m · |b| < 5°"},
                  "frontal_band_share_of_ball_episodes": 5.0 / 30.8,
                  "tests": "tests/test_d440_geometry.py"},
    }
    p = ROOT / "results/f4/f4_gf_timing_audit_d440.json"
    commit = subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], cwd=ROOT).decode().strip()
    body = json.dumps(out, ensure_ascii=False, indent=1, default=float).encode()
    out = {"_provenance": {"source": "reports/d440/{gf_replay_e1,replay_kinematic,hit_geometry,hit_geometry_center}.json",
                           "script": "scripts/d440_gf_replay.py · scripts/d440_hit_geometry.py · scripts/d440_summary.py",
                           "run_id": "d440_cpu", "generating_commit_inferred": commit,
                           "collected_at_commit": commit,
                           "collected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                           "source_sha256": hashlib.sha256(body).hexdigest(),
                           "note": "[확실] CPU만. 원본 reports/d440/(git 제외)"}, **out}
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(p, p.stat().st_size)
    for n, r in rec.items():
        print(n, {t: round(v["share"], 3) for t, v in r["by_required_lead_s"].items()})


if __name__ == "__main__":
    main()
