"""E0 영상 벤치마크(경로 B) 실행과 채점.

경로 B = 영상에서 추정한 특징으로 회로를 구동한 결과(연구설계 3장). 경로 A
(정답 특징 주입)와 섞어 보고하지 않는다.

이 모듈만 OracleTruth를 읽는다(CLAUDE.md 규칙 3). 순서를 코드로 강제한다:
먼저 `pipeline.run_clip`으로 탐지를 끝내고, 그 결과가 나온 **뒤에** 정답을
연다. 탐지기에는 정답이 어떤 형태로도 전달되지 않는다.

기술문서 9장 metrics.csv의 필드 중 E0에서 정의되는 것은 false_alarm,
lead_time, runtime이다. fall·impulse·recovery는 물리 실험(E1 이상)에서만
정의되므로 not_applicable로 남긴다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src import manifest as mf
from src.circuit.pipeline import ClipResult, run_clip
from src.encoder.features import CameraIntrinsics
from src.stimuli import generate as gen

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APPROACH_STIMULI = ("looming", "rotation_with_approach")
PILOT_CONFIG = PROJECT_ROOT / "configs" / "E0_connectome_pilot.yaml"
DEFAULT_GRAPH_DIR = PROJECT_ROOT / "data" / "derived" / "v0.2.0"


def pilot_settings(path: Path | str = PILOT_CONFIG) -> dict[str, Any]:
    """E0 설정에서 인코더·입력 규칙·판독 설정을 읽는다 (기술문서 4장: 설정에 기록).

    TBD 게이트를 그대로 통과해야 하므로 `manifest.load_config`를 쓴다.
    """
    config = mf.load_config(path)
    ext = config.get("extensions", {}) or {}
    connectome = config.get("connectome") or {}
    # 어느 그래프 버전을 쓰는지는 설정이 정한다 (D114: E0는 v0.2.0, F-3은 v0.3.0).
    ids_file = str(connectome.get("neuron_ids_file") or "")
    graph_dir = (PROJECT_ROOT / ids_file).parent if ids_file else DEFAULT_GRAPH_DIR
    return {
        "config": config,
        "encoder": dict(ext.get("encoder_settings") or {}),
        "mapping": dict(ext.get("input_mapping") or {}),
        "readout": dict(ext.get("readout") or {}),
        "dt_ms": float((config.get("neural") or {}).get("dt_ms", 0.1)),
        "seed": int(config.get("seed", 0)),
        "input_mapping_version": (config.get("neural") or {}).get("input_mapping_version"),
        "graph_dir": graph_dir,
        "graph_version": graph_dir.name,
        "graph_hash": connectome.get("graph_hash"),
        "experiment": config.get("experiment"),
    }


def assert_graph_hash(graph_dir: Path | str, expected: str | None) -> str:
    """설정이 적은 `connectome.graph_hash`와 실제 파일 해시가 같은지 본다.

    다르면 **멈춘다**: 그래프가 바뀐 채로 돌면 보고된 숫자가 어느 그래프의
    것인지 알 수 없다 (CLAUDE.md 규칙 4).
    """
    from src.connectome import extract as ex

    graph_dir = Path(graph_dir)
    actual = ex.graph_hash(graph_dir / "neurons.parquet", graph_dir / "edges.parquet")
    if expected and str(expected) != actual:
        # 같은 뜻의 오류를 두 군데서 던지지 않도록 manifest의 예외를 쓴다 (D132).
        raise mf.GraphHashError(
            f"graph_hash 불일치: 설정은 {expected}, {graph_dir}의 파일은 {actual}. "
            "그래프를 다시 추출했다면 설정의 해시를 갱신해야 한다"
        )
    return actual


def load_frames(clips_dir: Path, split: str, clip_id: str) -> np.ndarray:
    path = clips_dir / split / f"{clip_id}.npz"
    with np.load(path) as z:
        return z["frames"]


def load_oracle(oracle_dir: Path, split: str, clip_id: str) -> dict[str, Any]:
    """정답. 탐지가 끝난 뒤에만 부른다."""
    path = oracle_dir / split / f"{clip_id}.oracle.json"
    return json.loads(path.read_text(encoding="utf-8"))


def score_clip(result: ClipResult, oracle: Mapping[str, Any], stimulus: str) -> dict[str, Any]:
    """탐지 결과 한 건을 정답과 맞춘다. 실패·결측은 0으로 바꾸지 않는다."""
    is_approach = stimulus in APPROACH_STIMULI
    collision = oracle.get("collision_time_s")
    trigger = result.trigger_time_s

    lead_time = None
    if is_approach and collision is not None and trigger is not None:
        lead_time = float(collision) - float(trigger)   # 양수 = 접촉 전에 경보

    return {
        "clip_id": result.clip_id,
        "stimulus": stimulus,
        "is_approach": is_approach,
        "collision_time_s": collision,
        "stop_time_s": oracle.get("stop_time_s"),
        "trigger_time_s": trigger,
        "triggered": trigger is not None,
        "lead_time_s": lead_time,
        "false_alarm": (not is_approach) and (trigger is not None),
        "miss": is_approach and (trigger is None),
        "late_trigger": bool(lead_time is not None and lead_time < 0),
        "fall": mf.NOT_APPLICABLE,          # E0는 물리 실험이 아니다
        "impulse": mf.NOT_APPLICABLE,
        "recovery": mf.NOT_APPLICABLE,
    }


def run_split(
    split: str = "dev",
    *,
    config_path: Path | str = PROJECT_ROOT / "configs" / "E0_stimuli.yaml",
    derived_dir: Path | str = PROJECT_ROOT / "data" / "derived" / "v0.2.0",
    clips_dir: Path | str | None = None,
    oracle_dir: Path | str | None = None,
    limit: int | None = None,
    seed: int | None = None,
    dt_ms: float = 0.1,
    encoder_settings: Mapping[str, Any] | None = None,
    mapping_settings: Mapping[str, Any] | None = None,
    readout_settings: Mapping[str, Any] | None = None,
    allow_test: bool = False,
    progress: bool = False,
) -> dict[str, Any]:
    """한 분할 전체를 경로 B로 돌리고 채점표를 만든다."""
    if split == "test" and not allow_test:
        raise PermissionError(
            "test 분할은 설정 동결 전까지 열지 않는다 (CLAUDE.md 규칙 11). "
            "열어야 하면 allow_test=True를 명시적으로 넘긴다"
        )
    config = gen.load_config(config_path)
    pilot = pilot_settings()
    encoder_settings = dict(pilot["encoder"]) | dict(encoder_settings or {})
    mapping_settings = dict(pilot["mapping"]) | dict(mapping_settings or {})
    readout_settings = dict(pilot["readout"]) | dict(readout_settings or {})
    camera = CameraIntrinsics.from_config(config["camera"])
    derived = Path(derived_dir)
    neurons = pd.read_parquet(derived / "neurons.parquet")
    edges = pd.read_parquet(derived / "edges.parquet")

    clips_dir = Path(clips_dir or (PROJECT_ROOT / config["output"]["clips_dir"]))
    oracle_dir = Path(oracle_dir or (PROJECT_ROOT / config["output"]["oracle_dir"]))
    record = json.loads((clips_dir / "split_manifest.json").read_text(encoding="utf-8"))
    stimulus_of = {c.clip_id: c.stimulus for c in gen.plan_clips(config)}

    clip_ids = [cid for cid, assigned in record["clip_split"].items() if assigned == split]
    clip_ids.sort()
    if limit is not None:
        clip_ids = clip_ids[:limit]

    seed_value = int(seed if seed is not None else pilot["seed"])
    rows: list[dict[str, Any]] = []
    for n, clip_id in enumerate(clip_ids, start=1):
        frames = load_frames(clips_dir, split, clip_id)
        started = time.monotonic_ns()
        result = run_clip(
            frames, neurons, edges, camera,
            clip_id=clip_id, seed=seed_value, dt_ms=dt_ms,
            encoder_settings=encoder_settings,
            mapping_settings=mapping_settings,
            readout_settings=readout_settings,
        )
        runtime_ms = (time.monotonic_ns() - started) / 1e6
        # --- 여기부터 정답을 연다. 위의 탐지에는 쓰이지 않았다 ---
        oracle = load_oracle(oracle_dir, split, clip_id)
        row = {**result.detector_row(), **score_clip(result, oracle, stimulus_of[clip_id])}
        row["runtime_ms"] = runtime_ms
        rows.append(row)
        if progress and n % 25 == 0:
            print(f"[e0] {n}/{len(clip_ids)}", flush=True)

    table = pd.DataFrame(rows)
    summary = summarize(table, split, seed_value, dt_ms)
    summary["input_mapping_version"] = pilot["input_mapping_version"]
    summary["settings"] = {"encoder": encoder_settings, "input_mapping": mapping_settings,
                           "readout": readout_settings}
    return {"split": split, "table": table, "summary": summary}


def summarize(table: pd.DataFrame, split: str, seed: int, dt_ms: float) -> dict[str, Any]:
    """분모를 명시한 요약. 결측은 개수로 남긴다 (규칙 5)."""
    approach = table[table["is_approach"]]
    other = table[~table["is_approach"]]
    with_collision = approach[approach["collision_time_s"].notna()]
    leads = with_collision["lead_time_s"].dropna()
    return {
        "split": split,
        "seed": seed,
        "dt_ms": dt_ms,
        "n_clips": int(len(table)),
        "n_approach": int(len(approach)),
        "n_non_approach": int(len(other)),
        "n_approach_with_collision": int(len(with_collision)),
        "n_triggered": int(table["triggered"].sum()),
        "n_hit": int(approach["triggered"].sum()),
        "n_miss": int(approach["miss"].sum()),
        "n_false_alarm": int(other["false_alarm"].sum()),
        "hit_rate": float(approach["triggered"].mean()) if len(approach) else float("nan"),
        "false_alarm_rate": float(other["false_alarm"].mean()) if len(other) else float("nan"),
        "n_lead_time_defined": int(len(leads)),
        "n_lead_time_missing": int(len(with_collision) - len(leads)),
        "lead_time_s": {
            "median": float(leads.median()) if len(leads) else None,
            "p25": float(leads.quantile(0.25)) if len(leads) else None,
            "p75": float(leads.quantile(0.75)) if len(leads) else None,
            "min": float(leads.min()) if len(leads) else None,
            "max": float(leads.max()) if len(leads) else None,
            "n_negative": int((leads < 0).sum()),
        },
        "detected_fraction_median": float(table["detected_fraction"].median()),
        "runtime_ms": {
            "median": float(table["runtime_ms"].median()),
            "total_s": float(table["runtime_ms"].sum() / 1000.0),
        },
        "note": "[확실] 경로 B(영상 추정 특징). 경로 A 진단 결과와 섞지 않는다.",
    }


def write_results(result: Mapping[str, Any], out_dir: Path | str) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split = result["split"]
    table_path = out / f"e0_pathB_{split}.csv"
    summary_path = out / f"e0_pathB_{split}_summary.json"
    result["table"].to_csv(table_path, index=False)
    summary_path.write_text(json.dumps(result["summary"], indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    return {"table": table_path, "summary": summary_path}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E0 경로 B 실행 (영상 -> 회로 -> 경보)")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--allow-test", action="store_true",
                        help="test 분할을 여는 경우에만. 설정 동결 뒤에 쓴다")
    args = parser.parse_args(argv)

    result = run_split(args.split, limit=args.limit, dt_ms=args.dt_ms,
                       allow_test=args.allow_test, progress=True)
    paths = write_results(result, args.out_dir)
    summary = result["summary"]
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    for key, path in paths.items():
        print(f"[e0] {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
