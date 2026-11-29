"""감지기·판독별 **설정 표**를 기록에서 모은다 (D387 · 새 측정 없음).

왜 있는가 `[확실]`: 임계값 · 확정 프레임 · 판독 차원 · 캡처 실현 헛경보 · 섞기별 바뀐
간선 수가 **원고에 없고** 실행 로그와 결과 파일에 흩어져 있었다. 독자가 \"이 실험군이
어떻게 생겼나\"를 한 표에서 볼 수 있게 **읽기만 해서** 모은다 — 다시 계산하지 않는다.

출처 `[확실]`: 다섯 감지기는 실험 C 칸 보고(`reports/f3_expC_main_*.json`의
`rows[].signal_report`) · 열 섞기 판독은 보정 보고(`f3_gf_readouts_v5c.json` ·
`f3_gf_readouts_d376.json`의 `capture`) · 캡처 실현 헛경보는 `f3_expC_table_main.json`
(감지기)과 같은 보정 보고(섞기) · 섞기별 바뀐 간선 수는 `f3_hemi_check.json`.
③(시드 101 실현)의 바뀐 간선 수는 **어느 기록에도 없어 `null`로 둔다**(규칙 5·6).

    python scripts/d387_detector_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
RESULTS = PROJECT_ROOT / "results"
OUT = REPORTS / "f3_d387_detector_table.json"
#: 다섯 감지기의 설정을 읽을 칸 (어느 칸이든 같다 - 합동 임계이기 때문이다)
CELL = "d5p4_off0p15"
DETECTORS = ("oracle_lead", "constant_alarm", "constant_silent",
             "circuit_pattern", "circuit_shuffled", "engineered",
             "circuit_gf", "ttc_integrator")
LABEL = {
    "oracle_lead": "① 정답 경보", "constant_alarm": "⑤a 항상 경보",
    "constant_silent": "⑤b 항상 침묵", "circuit_pattern": "② DN 31세포 패턴",
    "circuit_shuffled": "③ 섞은 31세포", "engineered": "④ 공학식",
    "circuit_gf": "⑥ GF 단독", "ttc_integrator": "⑦ 단순 TTC 적분",
}
#: 판독 차원 (세포 수). 감지기 없는 셋은 판독이 없다
READOUT_DIM = {"circuit_pattern": 31, "circuit_shuffled": 31, "circuit_gf": 2,
               "engineered": None, "ttc_integrator": None,
               "oracle_lead": None, "constant_alarm": None, "constant_silent": None}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def detector_rows() -> tuple[dict, list[str]]:
    missing: list[str] = []
    cell = load(REPORTS / f"f3_expC_main_{CELL}.json")
    table = load(RESULTS / "f3_v2" / "f3_expC_table_main.json")
    reports = {r["detector"]: (r.get("signal_report") or {})
               for r in (cell or {}).get("rows", [])}
    fa = {}
    for row in (table or {}).get("rows", []):
        fa.setdefault(row["detector"], row.get("capture_fa"))
    out = {}
    for name in DETECTORS:
        sr = reports.get(name) or {}
        if name in ("oracle_lead", "constant_alarm", "constant_silent"):
            out[name] = {
                "label": LABEL[name], "threshold": None, "min_frames": None,
                "capture_false_alarm": None, "readout_dim": None,
                "has_circuit": False,
                "note": "감지기가 없다 - 임계·해독기·보정이 없다 (D375)",
            }
            continue
        if not sr:
            missing.append(f"{name}: 실험 C 칸 보고에 signal_report 없음")
            continue
        circuit = sr.get("circuit") or {}
        out[name] = {
            "label": LABEL[name], "threshold": sr.get("threshold"),
            "min_frames": sr.get("min_frames"),
            "capture_false_alarm": fa.get(name),
            "readout_dim": READOUT_DIM[name],
            "has_circuit": bool(circuit),
            "window_ms": sr.get("window_ms"),
            "direction_feature": sr.get("direction_feature"),
            "n_neurons_32env": circuit.get("n_neurons"),
            "n_edges_32env": circuit.get("n_edges"),
        }
    return out, missing


def shuffle_rows() -> tuple[dict, list[str]]:
    missing: list[str] = []
    out: dict = {}
    changed = {}
    check = load(RESULTS / "f3_spec" / "f3_hemi_check.json") or {}
    for arm in check.get("hemisphere_preserving", []):
        changed[f"circuit_hemi_gf_s{arm['seed']}"] = {
            "edges_changed": arm.get("edges_changed"),
            "n_in_scope": arm.get("n_in_scope"),
            "weights_permuted": arm.get("weights_permuted"),
            "ipsilateral_after": arm.get("ipsilateral_fraction_after")}
    for arm in check.get("hemisphere_ignoring_legacy", []):
        changed[f"circuit_shuffled_gf_s{arm['seed']}"] = {
            "edges_changed": arm.get("edges_changed"),
            "n_in_scope": arm.get("max_possible_rewirings"),
            "weights_permuted": arm.get("weights_permuted"),
            "ipsilateral_after": arm.get("ipsilateral_fraction_after")}
    for source in ("f3_gf_readouts_v5c.json", "f3_gf_readouts_d376.json"):
        payload = load(RESULTS / "f3_v2" / source)
        if payload is None:
            missing.append(f"{source} 없음")
            continue
        for name, row in payload["readouts"].items():
            capture = row.get("capture") or {}
            spec = row.get("spec") or {}
            out[name] = {
                "threshold": capture.get("threshold"),
                "min_frames": capture.get("min_frames"),
                "capture_false_alarm": capture.get("false_alarm_rate"),
                "readout_dim": spec.get("n_cells"),
                "shuffle_seed": spec.get("shuffle_seed"),
                "source": source,
                **(changed.get(name) or {}),
            }
    return out, missing


def build() -> dict:
    detectors, miss_a = detector_rows()
    shuffles, miss_b = shuffle_rows()
    return {
        "stage": "f3_d387_detector_table", "registered": "D387",
        "cell_read_from": CELL,
        "threshold_rule": ("[확실] 무공 클립 헛경보율 <= 0.10이 되는 **가장 낮은 임계** "
                           "+ 확정 프레임. 네 거리에 **합동 임계 하나**를 쓴다 "
                           "(D275 · D286) - 그래서 칸을 아무 데서나 읽어도 같다"),
        "detectors": detectors, "shuffle_readouts": shuffles,
        "third_input_edges_changed": None,
        "third_input_note": ("[모름] ③은 설정 시드 101 실현이고 바뀐 간선 수가 어느 "
                             "기록에도 없다 - 0으로 메우지 않는다 (규칙 5 · 6)"),
        "integrator_note": ("[확실] ⑦은 GF의 **입력 간선 예산을 그대로 베낀 복제 표**로 "
                            "같은 Brian2 기계에서 돈다 (D163) - 연결체 배선을 쓰지 "
                            "않는다. 뉴런·간선 수는 32환경 복제분이다"),
        "constant_alarm_direction": ("[확실] ⑤a는 방향 벡터를 (1.0, 0.0)으로 주므로 쪽 "
                                     "칸이 0이고, 사람 규칙이 sign(0) := +1로 읽어 "
                                     "**매 에피소드 같은 쪽**으로 비킨다 "
                                     "(scripts/f3_env.py · scripts/f3_imitate.py)"),
        "missing": miss_a + miss_b,
        "note": "[확실] 기록에서 **읽기만** 했다 - 새 측정도 재계산도 없다",
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="감지기·판독 설정 표 (D387)")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    report = build()
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"[D387] 감지기 {len(report['detectors'])} · 섞기 판독 "
          f"{len(report['shuffle_readouts'])} · 없는 것 {len(report['missing'])}")
    for name, row in report["detectors"].items():
        print(f"  {row['label']}: 임계 {row['threshold']} · 확정 {row['min_frames']} · "
              f"FA {row['capture_false_alarm']} · 차원 {row['readout_dim']}")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
