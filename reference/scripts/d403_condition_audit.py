"""실제 실행 조건 감사 + 6 m 교차 기하 비교 (D403 · 새 GPU 실행 없음).

왜 있는가 `[확실]`: D400에서 원고가 2차 폐루프를 제어기 v5로 적고 있었는데 실행 기록의
체크포인트 sha256은 v1이었다. 정정문을 **손으로 센 숫자**로 쓰면 같은 결함이 다시
들어온다. 이 스크립트는 두 가지를 **기존 파일에서만** 만든다.

**(ㄱ) 조건 감사** — `reports/`의 모든 실행 보고서를 훑어 설정에 적힌 두 체크포인트
해시(`controller_hashes`) 중 어느 것이 들어 있는지 세고, 실험 묶음별로 모은다. 이름이
표에 없는 파일은 **버리지 않고** `unclassified`에 남긴다(규칙 5).

**(ㄴ) 6 m 교차 기하 비교 (사후 분석)** — 같은 거리 6.0 m · 같은 공 속도 10 m/s · 같은
시드 20271101 · 같은 환경 32 · 같은 그래프 해시에서 찍힌 두 캡처가 있다:
`f3_capture_v1c`(v1 기하 · 제자리걸음 · 보정 +8.2°)와 `f3_capture_v5c_d6p0`(v5 기하 ·
정지 · 보정 −3.4°). 두 `f3_detect` 보고서의 작동점 줄을 맞대어 경보율·선행·방향
정확도·헛경보를 비교한다.

**단정하지 않는 것** `[확실]`: 이 비교는 **카메라 피치와 몸의 움직임이 함께 달라지고**
표본 수(90 대 192)와 각 캡처에서 따로 고른 작동점까지 다르다. 따라서 **둘 중 어느 것이
얼마나 기여했는지 가르지 않는다**. 사후 분석으로만 적는다.

    python scripts/d403_condition_audit.py            # 파일만 쓴다
    python scripts/d403_condition_audit.py --apply    # 보고서 표 블록까지 갈아 넣는다
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT_JSON = PROJECT_ROOT / "reports" / "p0" / "condition_audit.json"
OUT_MD = PROJECT_ROOT / "reports" / "p0" / "condition_audit.md"

#: 실험 묶음 — (묶음 이름, 파일 이름 정규식, 사람이 읽는 설명).
#: 순서가 곧 우선순위다. **먼저 맞는 줄**이 그 파일의 묶음이다.
GROUPS = [
    ("first_study_train", r"^f3_(train|resume|loop|loopc|stage2)",
     "1차 - 상위층 학습 폐루프와 그 재개·대리"),
    ("second_study_closed_loop", r"^f3_(rule_gate|rule_baseline|gate|rejudge|record|main)",
     "2차 - 사람 규칙 폐루프 (판정 팔과 그 기준선)"),
    ("second_study_wiring_controls", r"^f3_d(327|376|378|388)",
     "2차 - 배선 대조(전역·반구 섞기)와 D388 결함 재실행"),
    ("video_render", r"^f3_d(336|341)_video", "녹화 - 그림·영상 렌더"),
    ("p0_2_camera_side", r"^f3_p0_2", "P0-2 - 좌우 전용 경보 팔"),
    ("p0_3_paired", r"^f3_p0_3", "P0-3 - 짝 재분석 실행"),
    ("p0_4_gfio", r"^f3_p0_4", "P0-4 - GF 입력 교차 다섯 실현"),
    ("p0_5_cross", r"^f3_p0_5", "P0-5 - 경보 x 방향 2 x 2 신규 두 팔"),
    ("exp_a_oracle_limit", r"^f3_expA", "실험 A - 정답 경보 아래 몸 한계"),
    ("exp_c_latency", r"^f3_expC", "실험 C - 지연·구동기 계열"),
    ("c1_floor_ceiling", r"^f3_c1", "바닥·천장 세 팔 (감지기 없음, D375)"),
    ("lap_paired", r"^f3_lap", "짝 지연 측정"),
    ("detector_stage", r"^f3_(detect|spec|sweep|sweepmse|disc|shape|swap|ent|lead)",
     "탐지 단계 - 캡처에서 적합·쓸기"),
    ("controller_eval", r"^f1_", "제어기 자체 평가 (설계상 두 제어기를 함께 잰다)"),
    ("run_record", r"^record\.json$", "runs/<run_id>/record.json"),
]

#: 6 m 교차 비교에 쓰는 두 보고서. 같은 거리·속도·시드·그래프에서 찍혔다.
CROSS = {
    "v1": {"report": "reports/f3_detect_v1c.json",
           "capture": "data/derived/f3_capture_v1c",
           "label": "v1 기하 (제자리걸음 · 카메라 보정 +8.2°)"},
    "v5": {"report": "reports/f3_detect_v5c_d6p0.json",
           "capture": "data/derived/f3_capture_v5c_d6p0",
           "label": "v5 기하 (정지 · 카메라 보정 −3.4°)"},
}
CROSS_KEYS = ("engineered", "circuit_gf", "circuit_pattern", "circuit_shuffled",
              "ttc_integrator")


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def controller_hashes() -> dict:
    """설정에 등록된 제어기별 체크포인트 sha256 (손으로 적지 않는다)."""
    from src import manifest as mf

    config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
    detail = ((config.get("extensions") or {}).get("control_detail") or {})
    out = {}
    for controller, digest in (detail.get("controller_hashes") or {}).items():
        text = str(digest)
        out[controller] = text[len("sha256:"):] if text.startswith("sha256:") else text
    return out


def group_of(name: str) -> str:
    for key, pattern, _desc in GROUPS:
        if re.match(pattern, name):
            return key
    return "unclassified"


def audit(hashes: dict) -> dict:
    """보고서 파일마다 **어느 체크포인트 해시가 글자로 들어 있는지** 센다."""
    per_group: dict[str, dict] = {}
    files = [f for f in sorted(PROJECT_ROOT.joinpath("reports").rglob("*.json"))
             if f != OUT_JSON]
    files += sorted(PROJECT_ROOT.joinpath("runs").rglob("record.json"))
    n_scanned = 0
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        n_scanned += 1
        found = sorted(c for c, d in hashes.items() if d in text)
        if not found:
            continue
        key = group_of(path.name)
        slot = per_group.setdefault(key, {"n_files": 0, "controllers": {},
                                          "examples": {}})
        slot["n_files"] += 1
        tag = "+".join(found)
        slot["controllers"][tag] = slot["controllers"].get(tag, 0) + 1
        slot["examples"].setdefault(tag, str(path.relative_to(PROJECT_ROOT)))
        #: 해시가 **어느 칸**에 적혀 있는지 함께 남긴다 - 설정 표에 적힌 것과
        #: 실행이 읽은 것을 뒤섞지 않기 위해서다 (규칙 2)
        for digest in hashes.values():
            if digest in text:
                where = re.findall(r'"([a-z_0-9]+)"\s*:\s*"(?:sha256:)?'
                                   + digest[:16], text)
                for field in where or ["(칸 이름을 찾지 못했다)"]:
                    slot.setdefault("fields", {})
                    slot["fields"][field] = slot["fields"].get(field, 0) + 1
    for key, slot in per_group.items():
        tags = slot["controllers"]
        #: 묶음의 제어기는 **단일할 때만** 단일로 적는다. 섞여 있으면 섞였다고 적는다.
        slot["single_controller"] = (sorted(tags)[0] if len(tags) == 1 else None)
    return {"n_files_scanned": n_scanned,
            "n_files_with_a_known_hash": sum(s["n_files"] for s in per_group.values()),
            "groups": per_group,
            "group_descriptions": {k: d for k, _p, d in GROUPS}}


def cross_geometry() -> dict:
    """6 m 두 캡처의 작동점 줄을 맞댄다 (사후 분석)."""
    out: dict = {"captures": {}, "per_detector": {}, "shared": {}, "caveats": []}
    rows: dict[str, dict] = {}
    for controller, spec in CROSS.items():
        payload = _load(PROJECT_ROOT / spec["report"])
        if payload is None:
            out["captures"][controller] = None
            continue
        manifest = _load(PROJECT_ROOT / spec["capture"] / "manifest_10ms.json") or {}
        setup = manifest.get("setup") or {}
        out["captures"][controller] = {
            "label": spec["label"],
            "report": spec["report"],
            "capture_dir": payload.get("capture_dir"),
            "distance_m": manifest.get("distance_m"),
            "speed_m_s": manifest.get("speed_m_s"),
            "seed": setup.get("seed"),
            "num_envs": setup.get("num_envs"),
            "n_clips": manifest.get("n_clips"),
            "checkpoint": (setup.get("checkpoint") or None),
            "graph_hash": payload.get("graph_hash"),
            "needed_s": payload.get("needed_s"),
            "fa_ceiling": payload.get("fa_ceiling"),
        }
        rows[controller] = {r["detector"]: r for r in (payload.get("rows") or [])}
    for key in ("distance_m", "speed_m_s", "seed", "num_envs", "graph_hash",
                "needed_s", "fa_ceiling"):
        vals = {c: (out["captures"].get(c) or {}).get(key) for c in CROSS}
        out["shared"][key] = {"same": len(set(vals.values())) == 1, "values": vals}
    for detector in CROSS_KEYS:
        slot: dict = {}
        for controller in CROSS:
            row = rows.get(controller, {}).get(detector)
            if row is None:
                slot[controller] = None
                continue
            fa = row.get("false_alarm_by_movement") or {}
            n_fa = sum(v.get("n", 0) for v in fa.values())
            k_fa = sum(v.get("fa", 0) for v in fa.values())
            slot[controller] = {
                "threshold": row.get("threshold"),
                "min_frames": row.get("min_frames"),
                "n_ball": row.get("n_ball"),
                "alarm_rate": row.get("alarm_rate"),
                "lead_median_s": (row.get("remaining_s") or {}).get("median"),
                "fraction_remaining_ge_0p43": row.get("fraction_remaining_ge_0p43"),
                "direction_accuracy_bearing":
                    (row.get("direction_by_bearing") or {}).get("accuracy"),
                "direction_judged_bearing":
                    (row.get("direction_by_bearing") or {}).get("judged"),
                "direction_accuracy_hit_side":
                    (row.get("direction_by_hit_side") or {}).get("accuracy"),
                "false_alarm_n": n_fa,
                "false_alarm_k": k_fa,
                "false_alarm_rate": (None if not n_fa else round(k_fa / n_fa, 6)),
                "angular_size_at_alarm_deg_median":
                    (row.get("lateness") or {}).get("angular_size_at_alarm_deg_median"),
                "frames_after_first_detection_median":
                    (row.get("lateness") or {}).get("frames_after_first_detection_median"),
            }
        both = slot.get("v1") and slot.get("v5")
        diff = {}
        if both:
            #: 임계가 두 캡처에서 **같을 때만** 임계 동일로 적는다.
            diff["same_threshold"] = (slot["v1"]["threshold"] == slot["v5"]["threshold"]
                                      and slot["v1"]["min_frames"] == slot["v5"]["min_frames"])
            for field in ("alarm_rate", "lead_median_s",
                          "fraction_remaining_ge_0p43",
                          "direction_accuracy_bearing",
                          "direction_accuracy_hit_side", "false_alarm_rate"):
                a, b = slot["v1"].get(field), slot["v5"].get(field)
                diff[f"delta_{field}"] = (None if a is None or b is None
                                          else round(float(b) - float(a), 6))
        slot["v5_minus_v1"] = diff or None
        out["per_detector"][detector] = slot
    out["caveats"] = [
        "[확실] 카메라 피치 보정(+8.2° 대 −3.4°)과 몸의 움직임(제자리걸음 대 정지)이 "
        "**함께** 달라진다 - 각각의 기여를 가르지 않는다",
        "[확실] 표본 수가 다르다 (공 있는 클립 90 대 192) - 구간을 내지 않았다",
        "[확실] 작동점은 각 캡처에서 **따로** 고른 것이다. 임계가 같은 감지기만 "
        "`same_threshold: true`로 적는다",
        "[확실] 이 비교는 **사후 분석**이고 어느 가설의 판정에도 쓰지 않는다",
    ]
    return out


def build() -> dict:
    hashes = controller_hashes()
    return {
        "stage": "d403_condition_audit",
        "registered": "D403 (사용자 지시 2026-11-18) - 새 GPU 실행 없음",
        "controller_hashes": hashes,
        "audit": audit(hashes),
        "cross_geometry_6m_post_hoc": cross_geometry(),
        "note": ("[확실] 기존 보고서·캡처 파일만 읽는다. 어떤 결과 파일도 고치지 않고 "
                 "새 시뮬레이션을 돌리지 않는다"),
    }


def render(payload: dict) -> str:
    audit_block = payload["audit"]
    desc = audit_block["group_descriptions"]
    lines = ["# d403_condition_audit — 실제 실행 조건과 6 m 교차 기하 (D403)", "",
             f"- 생성: `scripts/d403_condition_audit.py` · **새 GPU 실행 없음**",
             f"- 훑은 보고서 파일 {audit_block['n_files_scanned']}개 중 "
             f"등록된 체크포인트 해시가 들어 있는 것 "
             f"{audit_block['n_files_with_a_known_hash']}개", "",
             "## 1. 묶음마다 실제로 쓴 체크포인트", "",
             "| 묶음 | 설명 | 파일 수 | 해시로 확인된 제어기 | 해시가 적힌 칸 |",
             "|---|---|---|---|---|"]
    for key in sorted(audit_block["groups"]):
        slot = audit_block["groups"][key]
        tags = " · ".join(f"**{t}** {n}개" for t, n in sorted(slot["controllers"].items()))
        fields = " · ".join(f"`{f}`" for f in sorted(slot.get("fields") or {}))
        lines.append(f"| `{key}` | {desc.get(key, '—')} | {slot['n_files']} | {tags} "
                     f"| {fields or '—'} |")
    cross = payload["cross_geometry_6m_post_hoc"]
    caps = cross["captures"]
    lines += ["", "## 2. 6 m 같은 자리에서 두 기하 — 사후 분석", ""]
    for controller, spec in caps.items():
        if spec is None:
            lines.append(f"- **{controller}**: 보고서를 읽을 수 없다")
            continue
        lines.append(f"- **{controller}** — {spec['label']} · `{spec['capture_dir']}` · "
                     f"{spec['distance_m']} m · {spec['speed_m_s']} m/s · "
                     f"시드 {spec['seed']} · 환경 {spec['num_envs']} · "
                     f"클립 {spec['n_clips']}")
    same = [k for k, v in cross["shared"].items() if v["same"]]
    lines += ["", f"같은 것 `[확실: 실측]`: {' · '.join(same)}", "",
              "| 감지기 | 임계 같음 | 경보율 v1→v5 | 선행 중앙 v1→v5 | "
              "방향 정확도(방위) v1→v5 | 방향 정확도(피격측) v1→v5 | 헛경보 v1→v5 |",
              "|---|---|---|---|---|---|---|"]
    for detector in CROSS_KEYS:
        slot = cross["per_detector"].get(detector) or {}
        a, b, d = slot.get("v1"), slot.get("v5"), slot.get("v5_minus_v1") or {}
        if not (a and b):
            lines.append(f"| `{detector}` | — | 읽을 수 없다 | | | | |")
            continue
        lines.append(
            f"| `{detector}` | {'예' if d.get('same_threshold') else '**아니다**'} "
            f"| {a['alarm_rate']} → {b['alarm_rate']} "
            f"| {a['lead_median_s']} → {b['lead_median_s']} s "
            f"| {a['direction_accuracy_bearing']} → {b['direction_accuracy_bearing']} "
            f"(**{d.get('delta_direction_accuracy_bearing'):+.4f}**) "
            f"| {a['direction_accuracy_hit_side']} → {b['direction_accuracy_hit_side']} "
            f"(**{d.get('delta_direction_accuracy_hit_side'):+.4f}**) "
            f"| {a['false_alarm_k']}/{a['false_alarm_n']} → "
            f"{b['false_alarm_k']}/{b['false_alarm_n']} |")
    lines += [""] + [f"- {c}" for c in cross["caveats"]] + [""]
    return "\n".join(lines) + "\n"


DOC = PROJECT_ROOT / "revision" / "d403_condition_correction.md"
BEGIN = "<!-- GENERATED:condition_audit -->"
END = "<!-- /GENERATED:condition_audit -->"


def apply_to_doc(body: str) -> bool:
    if not DOC.is_file():
        print(f"문서가 없다: {DOC.relative_to(PROJECT_ROOT)}")
        return False
    text = DOC.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        print(f"표식이 없다: {BEGIN} … {END}")
        return False
    head, rest = text.split(BEGIN, 1)
    _old, tail = rest.split(END, 1)
    DOC.write_text(head + BEGIN + "\n" + body + END + tail, encoding="utf-8")
    print(f"→ {DOC.relative_to(PROJECT_ROOT)} 의 표 블록을 갈아 넣었다")
    return True


def main(argv=None) -> int:
    apply = "--apply" in (argv if argv is not None else sys.argv[1:])
    payload = build()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    body = render(payload)
    OUT_MD.write_text(body, encoding="utf-8")
    print(f"→ {OUT_JSON.relative_to(PROJECT_ROOT)}")
    print(f"→ {OUT_MD.relative_to(PROJECT_ROOT)}")
    if apply:
        return 0 if apply_to_doc(body) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
