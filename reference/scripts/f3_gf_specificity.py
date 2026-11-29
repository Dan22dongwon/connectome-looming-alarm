""""GF가 특별한가" — 1단계: 판독마다 해독기를 **dev에서 적합**하고 로봇 캡처에서
**경보 임계값을 보정**한다 (D200, 학습 없음).

왜 이 스크립트가 따로 있는가 `[확실]`: 질문은 "⑥의 우위가 **GF라서**인가, **좁은
판독**이라서인가"다. 그러려면 다른 하강 뉴런 유형의 2세포 판독을 ⑥과 **같은 절차**로
만들어야 한다. 같은 절차를 보장하는 방법은 **같은 함수**를 쓰는 것이다 - 특징은
`f3_fit_alarm.per_frame_features`·`f3_detect.per_cell_window_max`, 적합은
`src/eval/decoder.py`, 보정은 `f3_alarm_timing.reading_row`를 그대로 쓴다. 이 파일이
새로 하는 일은 **회로를 한 번만 돌려 판독마다 열을 고르는 것**뿐이다.

판독 목록 (`scripts/f3_readouts.py`):

- Q1 특이성 : `circuit_dn_<유형>` — 좌·우 쌍이 있는 유형마다 그 **2세포만**
- Q2 배선   : `circuit_shuffled_gf` — 섞은 회로의 **DNp01 자리** 2세포
- Q3 차원   : `circuit_pattern_hemi2` — DN 전부를 **좌·우 반구 합 2차원**으로
- 짝 기준   : `circuit_gf` — ⑥을 **같은 코드로** 다시 적합해 둔다(값이 같아야 한다)

한쪽에만 세포가 있는 유형은 제외하고 **사유를 목록에 남긴다**. 발화가 없어 적합할 수
없는 판독도 **0으로 메우지 않고** 그 사유와 함께 남긴다 (규칙 5·6).

**test 분할은 열지 않는다** (규칙 11).

    python scripts/f3_gf_specificity.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAPTURE_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"
WINDOW_MS = 80.0
#: 방향 해독기에서 빼는 정면 띠 (D112, `f3_fit_decoder`와 같은 값)
FRONTAL_DEG = 5.0


def features_from_matrix(matrix, ids, readout):
    """한 번 돈 회로의 **세포별 창 발화 수 표**에서 그 판독의 특징을 고른다.

    값은 `per_frame_features(spikes, readout.ids, ...)`와 같다 - 세포마다 독립이므로
    열을 고르는 것과 따로 계산하는 것이 같다(시험으로 고정). 반구 합은 좌·우 순서다.
    """
    import numpy as np

    array = np.asarray(matrix, dtype=float)
    index = {str(nid): i for i, nid in enumerate(ids)}
    missing = [nid for nid in readout.ids if nid not in index]
    if missing:
        raise SystemExit(f"{readout.name}: 표에 없는 세포 {missing[:3]}")
    sub = array[:, [index[nid] for nid in readout.ids]]
    from scripts import f3_readouts as ro

    return ro.reduce_counts(sub, readout).tolist()


def can_fit(X, y) -> tuple[bool, str | None]:
    """적합할 수 있나. 못 하면 **사유**를 돌려준다 (0으로 메우지 않는다, 규칙 5)."""
    import numpy as np

    if len(set(float(v) for v in y)) < 2:
        return False, "라벨이 한 종류다 - 적합할 수 없다"
    array = np.asarray(X, dtype=float)
    if array.size == 0:
        return False, "특징이 비었다 - 적합할 수 없다"
    if np.allclose(array.std(axis=0), 0.0):
        return False, ("특징이 모두 상수다 (창 안 발화가 없거나 늘 같다) - "
                       "이 유형은 판독할 수 없다")
    return True, None


def fit_one(X, y, groups, *, seed: int, folds: int) -> dict:
    """등록된 적합·교차검증 절차 그대로 (D92·D117). 감지기마다 **같은 형태**다."""
    from src.eval import decoder as dec

    model = dec.fit_logistic(X, y, seed=seed)
    model["fit_accuracy"] = dec.accuracy(model, X, y)
    model["n_samples"] = len(y)
    cv = dec.group_cv_report(X, y, groups, k=folds, seed=seed)
    tested = [groups[i] for i in cv["tested_indices"]]
    cv["ci95"] = list(dec.cluster_bootstrap_ci(cv["correct_flags"], tested, seed=seed))
    cv.pop("tested_indices")
    cv.pop("correct_flags")
    model["cross_validation"] = cv
    model["n_groups"] = len(set(groups))
    return model


def capture_row(series_by_clip, ball_ids, null_ids, arrivals, ceilings, *, fps: float,
                detector: str, ceiling: float | None = None) -> dict:
    """캡처에서 경보 임계값을 보정한다 — **등록된 규칙 그대로**.

    `ceiling`을 주면 **그 헛경보 천장**에서 보정한다 (D310·D327): 2차 주 판독이
    FA <= 0.10이므로 2차 배선 비교의 판독도 같은 작동점이어야 한다. 기본값은
    등록 천장(`FA_CEILING` = 0.20)이라 **1차 표의 숫자는 바뀌지 않는다**.
    """
    from scripts.f3_alarm_timing import FA_CEILING, reading_row
    from scripts.f3_detect import min_frames_for

    wanted = float(FA_CEILING if ceiling is None else ceiling)
    row = reading_row(series_by_clip, ball_ids, null_ids, arrivals, ceilings, fps=fps,
                      min_frames=min_frames_for(detector),
                      ceiling=None if ceiling is None else wanted)
    row["fa_ceiling"] = wanted
    row["rule"] = (f"무공 클립 헛경보율 <= {wanted:.2f}이 되는 가장 낮은 임계값 + "
                   f"확정 프레임 {row['min_frames']} (등록된 다섯 감지기와 같다)")
    return row


def direction_accuracy(model, features_by_clip, bearing_by_clip) -> dict:
    """캡처 방향 정답률. 라벨은 `bearing_deg < 0` → 1 (D119). 정면 띠는 뺀다(D112)."""
    import numpy as np

    from src.eval import decoder as dec

    if model is None:
        return {"judged": 0, "correct": 0, "accuracy": None,
                "note": "방향 해독기가 없다 - 비워 둔다 (0으로 메우지 않는다)"}
    keys, truths = [], []
    for cid, bearing in bearing_by_clip.items():
        if cid not in features_by_clip or abs(float(bearing)) < FRONTAL_DEG:
            continue
        keys.append(features_by_clip[cid])
        truths.append(1.0 if float(bearing) < 0 else 0.0)
    if not keys:
        return {"judged": 0, "correct": 0, "accuracy": None,
                "note": "정면 띠를 빼면 남는 클립이 없다"}
    predicted = dec.predict(model, keys)
    flags = [float(p) == t for p, t in zip(predicted, truths)]
    return {"judged": len(truths), "correct": int(sum(flags)),
            "accuracy": round(float(np.mean(flags)), 4),
            "frontal_excluded_deg": FRONTAL_DEG}


def merge_into(payload: dict, existing_path) -> dict:
    """앞선 적합 결과에 **새 판독만 더한다** (D201의 Q2 실현 추가).

    왜 필요한가 `[확실]`: 이 글은 보고서를 **통째로** 쓴다. 새 판독 5개만 돌려
    그대로 쓰면 앞서 적합한 17개가 **사라진다** - 그 17개의 해독기·임계값으로
    폐루프 14회를 이미 돌았다(4.7시간). 그래서 있는 줄은 **그대로 두고** 새 줄만
    더하고, 겹치는 이름은 **덮지 않고 멈춘다**(모르고 다시 적합하는 것을 막는다).
    """
    from pathlib import Path as _Path

    path = _Path(existing_path)
    if not path.is_file():
        return payload
    before = json.loads(path.read_text(encoding="utf-8"))
    kept = dict(before.get("readouts") or {})
    clash = sorted(set(kept) & set(payload["readouts"]))
    if clash:
        raise SystemExit(f"이미 있는 판독을 덮으려 한다: {clash}\n"
                         f"  다시 적합하려면 그 줄을 먼저 지운다 - 폐루프가 이 "
                         f"해독기·임계값으로 이미 돌았다")
    merged = dict(before)
    merged["readouts"] = {**kept, **payload["readouts"]}
    merged["appended"] = {"at": payload.get("finished_at") or payload.get("note"),
                          "added": sorted(payload["readouts"]),
                          "registered": "D201",
                          "kept": len(kept)}
    for key in ("settings", "shuffle_reports"):
        if key in payload:
            merged.setdefault(f"{key}_appended", payload[key])
    return merged


def add_arguments(parser) -> None:
    """CLI 옵션. `main`과 시험이 **같은 함수**를 쓴다."""
    parser.add_argument("--max_clips", type=int, default=432,
                        help="경보 해독기 적합에 쓰는 dev 클립 수 (f3_fit_alarm과 같다)")
    parser.add_argument("--max_clips_direction", type=int, default=200,
                        help="방향 해독기 적합에 쓰는 라벨 클립 수 (f3_fit_decoder와 같다)")
    parser.add_argument("--window_ms", type=float, default=WINDOW_MS)
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--capture-dir", dest="capture_dir", default=str(CAPTURE_DIR))
    parser.add_argument("--max_capture_clips", type=int, default=None,
                        help="연습 실행용 상한. 기본값(없음)이 **등록된 보정 집합**이다")
    parser.add_argument("--append", action="store_true",
                        help="보고서를 통째로 쓰지 말고 **새 판독만 더한다** "
                             "(D201: 앞서 적합한 줄과 그것으로 돈 폐루프를 "
                             "지키려면 이 길로 간다)")
    parser.add_argument("--readouts", default=None,
                        help="판독 이름 목록 (기본값은 circuit_gf + D200의 Q1·Q2·Q3 전부)")
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    parser.add_argument("--out",
                        default=str(PROJECT_ROOT / "reports" / "f3_gf_readouts.json"))
    parser.add_argument("--main-fa-ceiling", dest="main_fa_ceiling", type=float,
                        default=None,
                        help="캡처 보정의 헛경보 천장. 기본값(없음)은 **등록 천장** "
                             "0.20이고, 2차 주 판독에 맞추려면 0.10을 준다 (D292·D327)")


#: 이미 보관된 보정 보고가 있는 곳 (여기 있는 판독과 임계가 겹치면 멈춘다)
ARCHIVED_CALIBRATIONS = PROJECT_ROOT / "results" / "f3_v2"


def check_calibration_distinct(payload, *, archived_dir=None, out_path=None) -> list[str]:
    """**다른 귀무 모형이 같은 임계를 쓰면** 문제로 돌려준다 (D391에서 당한 결함).

    왜 있는가 `[확실]`: 새 섞기 집단을 더할 때 **보정 쪽 갈래를 빠뜨리면** 보정이
    기본 섞기로 조용히 떨어져 **폐루프와 다른 그래프**에서 임계를 맞춘다. 그때 유일한
    단서가 "새 판독의 임계가 기존 판독과 **글자까지 같다**"였다. 그 단서를 검사로
    바꿔 **보정 단계에서 멈춘다**.

    규칙 `[확실]`: `graph_key`가 **다른** 두 판독이 같은 `capture.threshold`를 가지면
    문제다 — 보고 **안에서**도, 이미 보관된 보고와 **사이에서**도 본다. 같은 열쇠끼리는
    같아도 된다(같은 그래프이므로 당연하다).
    """
    problems: list[str] = []
    here = {}
    for name, row in (payload.get("readouts") or {}).items():
        capture = row.get("capture") or {}
        spec = row.get("spec") or {}
        if capture.get("threshold") is None:
            continue
        here[name] = (round(float(capture["threshold"]), 9), spec.get("graph_key"))
    names = sorted(here)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if here[a][0] == here[b][0] and here[a][1] != here[b][1]:
                problems.append(
                    f"{a}({here[a][1]})와 {b}({here[b][1]})의 임계가 같다 "
                    f"({here[a][0]}) - 다른 귀무 모형이 같은 그래프로 보정됐다")
    folder = Path(archived_dir or ARCHIVED_CALIBRATIONS)
    out_name = Path(out_path).name if out_path else None
    if folder.is_dir():
        for path in sorted(folder.glob("f3_gf_readouts*.json")):
            if out_name and path.name == out_name:
                continue
            try:
                other = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for name, row in (other.get("readouts") or {}).items():
                capture = row.get("capture") or {}
                spec = row.get("spec") or {}
                if capture.get("threshold") is None:
                    continue
                value = round(float(capture["threshold"]), 9)
                key = spec.get("graph_key")
                for mine, (thr, gk) in here.items():
                    if thr == value and gk != key:
                        problems.append(
                            f"{mine}({gk})의 임계가 {path.name}의 {name}({key})와 "
                            f"같다 ({thr}) - 다른 귀무 모형이 같은 그래프로 보정됐다")
    return problems


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="GF 특이성 1단계: 적합·보정 (D200)")
    add_arguments(parser)
    args = parser.parse_args(argv)

    from src.connectome import shuffle as shuf
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval import decoder as dec
    from src.eval.compare import encode_all, load_context
    from scripts import f3_readouts as ro
    from scripts.f3_detect import circuit_spike_series
    from scripts.f3_fit_alarm import frame_labels, per_frame_features
    from scripts.f3_fit_decoder import clip_azimuth_deg

    ctx = load_context("dev", pilot_config=args.pilot_config)      # dev만 (규칙 11)
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)        # 인코더 v3 (D109)
    listing = ro.paired_dn_types(ctx.neurons)
    names = ([n for n in args.readouts.split(",") if n] if args.readouts
             else ["circuit_gf"] + ro.specificity_names(ctx.neurons))
    specs = {name: ro.spec(name, ctx.neurons) for name in names}
    dn_ids = [row["neuron_id"] for row in ro.output_rows(ctx.neurons)]
    #: 판독이 쓰는 **간선 표**를 열쇠마다 한 번만 만든다. `shuffled`는 설정의
    #: `pilot.seed`(③과 같은 실현)이고 `shuffled:<시드>`는 그 시드의 실현이다(D201).
    needed = sorted({spec.graph_key for spec in specs.values()})
    graphs, shuffle_reports = {"intact": ctx.edges}, {}
    for key in needed:
        if key == "intact":
            continue
        seed = (int(ctx.pilot["seed"]) if key == "shuffled"
                else int(key.split(":", 1)[1]))
        if key.startswith("hemi:"):
            # (e) **반구 보존 섞기** (D218): 동측 비율과 전 세포 출력 합을 지킨다.
            graphs[key], hemi = shuf.shuffle_edges_within_hemisphere(
                ctx.edges, seed=seed, scope_pre_types=("LC4", "LPLC2"))
            shuffle_reports[key] = {
                "seed": seed, "kind": "반구 보존 (D218)",
                "edges_changed_fraction": hemi.edges_changed_fraction,
                "ipsilateral_fraction_after": hemi.ipsilateral_fraction_after,
                "pre_out_sum_preserved": hemi.pre_out_sum_preserved,
                "post_in_sum_deviation": hemi.post_in_sum_deviation}
            continue
        if key.startswith("gfio:"):
            # (g) **입력량 보존 좌우 교차 섞기** (D396 · P0-4). 이 갈래가 없으면
            # 보정이 기본값(전역 섞기)으로 떨어져 **폐루프와 다른 그래프**로
            # 임계를 맞추게 된다 (D391에서 실제로 그랬다).
            from src.connectome import shuffle_gfio as sgf

            gf_ids = sorted({str(i) for name, spec in specs.items()
                             if spec.graph_key == key for i in spec.ids})
            graphs[key], gfio_report = sgf.swap_gf_inputs_across_hemisphere(
                ctx.edges, gf_ids, seed)
            shuffle_reports[key] = {
                "seed": seed, "kind": "입력량 보존 좌우 교차 (D396)",
                "edges_changed_fraction": gfio_report.edges_changed_fraction,
                "gf_edges_changed_fraction": gfio_report.gf_edges_changed_fraction,
                "gf_in_sum_preserved": gfio_report.gf_in_sum_preserved,
                "gf_ipsilateral_fraction_after":
                    gfio_report.gf_ipsilateral_fraction_after}
            continue
        if key.startswith("keepw:"):
            # (f) **가중치 보존 전역 섞기** (D388): 같은 이중 간선 교환이지만 가중치를
            # 전역 순열하지 **않는다**. 이 갈래가 없으면 보정이 기본값(순열)으로 떨어져
            # **폐루프와 다른 그래프**로 임계를 맞추게 된다 (D391에서 실제로 그랬다).
            graphs[key], report = shuf.shuffle_edges(ctx.edges, seed=seed,
                                                     permute_weights=False)
            shuffle_reports[key] = {
                "seed": seed, "kind": "전역 · 가중치 보존 (D388)",
                "edges_changed_fraction": report.edges_changed_fraction,
                "weights_permuted": report.weights_permuted}
            continue
        graphs[key], report = shuf.shuffle_edges(ctx.edges, seed=seed)
        shuffle_reports[key] = {"seed": seed, "kind": "전역 (기존)",
                                "edges_changed_fraction":
                                    report.edges_changed_fraction}
    print(f"그래프 {ctx.graph_version}: DN {len(dn_ids)}세포 · 짝 있는 유형 "
          f"{len(listing['included'])} · 제외 {len(listing['excluded'])}", flush=True)
    print(f"판독 {len(specs)}개 · 돌릴 그래프 {needed}", flush=True)
    for key, info in sorted(shuffle_reports.items()):
        print(f"  섞은 회로 {key} (시드 {info['seed']}) 간선 변경 "
              f"{info['edges_changed_fraction']:.3f}", flush=True)
    for row in listing["excluded"]:
        print(f"  제외 {row['cell_type']}: {row['reason']}", flush=True)

    started = time.monotonic()
    fps = float(ctx.camera.fps)
    reports = encode_all(ctx)
    clip_ids = list(ctx.clip_ids)[:args.max_clips]
    #: 방향 적합용 클립 — `f3_fit_decoder`와 **같은 고르기**다(순서대로 앞에서 N편)
    labelled = [(cid, clip_azimuth_deg(ctx.oracle[cid])) for cid in ctx.clip_ids]
    labelled = [(cid, az) for cid, az in labelled
                if np.isfinite(az) and abs(az) >= FRONTAL_DEG][:args.max_clips_direction]
    direction_label = {cid: (1.0 if az > 0 else 0.0) for cid, az in labelled}
    n_approach = sum(1 for cid in clip_ids
                     if ctx.oracle[cid].get("collision_time_s") is not None)
    print(f"dev 클립 {len(clip_ids)}편 (접근 {n_approach}편) · 방향 적합 "
          f"{len(labelled)}편 · {fps:.0f} fps", flush=True)

    bank = {name: {"X": [], "y": [], "groups": [], "dX": [], "dy": [], "dgroups": []}
            for name in specs}
    for graph in needed:
        edges = graphs[graph]
        here = [name for name, spec in specs.items() if spec.graph_key == graph]
        for index, cid in enumerate(clip_ids):
            report = reports[cid]
            spikes = circuit_spike_series(ctx, report, edges, cid, dn_ids, fps)
            matrix = per_frame_features(spikes, dn_ids, report.n_frames, fps,
                                        args.window_ms)
            labels = frame_labels(ctx.oracle[cid], report.n_frames, fps)
            for name in here:
                rows = features_from_matrix(matrix, dn_ids, specs[name])
                slot = bank[name]
                slot["X"].extend(rows)
                slot["y"].extend(labels)
                slot["groups"].extend([ctx.group_of[cid]] * len(rows))
                if cid in direction_label:
                    slot["dX"].append([float(v) for v in
                                       np.max(np.asarray(rows, dtype=float), axis=0)])
                    slot["dy"].append(direction_label[cid])
                    slot["dgroups"].append(ctx.group_of[cid])
            if (index + 1) % 100 == 0:
                print(f"  [{graph}] dev {index + 1}/{len(clip_ids)}편 "
                      f"({(time.monotonic() - started) / 60:.1f}분)", flush=True)

    models: dict[str, dict] = {}
    for name, spec in specs.items():
        slot = bank[name]
        ok, reason = can_fit(slot["X"], slot["y"])
        alarm = (fit_one(slot["X"], slot["y"], slot["groups"], seed=args.seed,
                         folds=args.folds) if ok else None)
        direction, dreason = None, None
        dok, dreason = can_fit(slot["dX"], slot["dy"])
        if dok:
            direction = fit_one(slot["dX"], slot["dy"], slot["dgroups"],
                                seed=args.seed, folds=args.folds)
        models[name] = {"spec": spec.as_dict(), "alarm": alarm, "direction": direction,
                        "alarm_status": reason or "적합",
                        "direction_status": dreason or "적합"}
        if alarm is None:
            print(f"  {name}: 경보 해독기 적합 불가 - {reason}", flush=True)
            continue
        cv = alarm["cross_validation"]
        print(f"  {name}: 입력 {alarm['n_features']}차원 | 적합 "
              f"{alarm['fit_accuracy']:.3f} | 교차검증 {cv['accuracy']:.3f} "
              f"{cv['ci95']} | 방향 교차검증 "
              + (f"{direction['cross_validation']['accuracy']:.3f}" if direction
                 else f"없음 ({dreason})"), flush=True)

    # ---- 캡처: 같은 규칙으로 임계값 보정 ----
    manifest = json.loads((Path(args.capture_dir) /
                           f"manifest_{args.speed:.0f}ms.json").read_text(encoding="utf-8"))
    cap_fps = float(manifest["fps"])
    camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0,
                              cx=79.5, cy=59.5, fps=cap_fps)
    clips = (manifest["clips"][:args.max_capture_clips] if args.max_capture_clips
             else manifest["clips"])
    by_id = {c["clip_id"]: c for c in clips}
    ball_ids = [c["clip_id"] for c in clips if c["has_ball"]]
    null_ids = [c["clip_id"] for c in clips if not c["has_ball"]]
    arrivals = {cid: float(by_id[cid]["pre_steps"] + by_id[cid]["flight_steps"])
                for cid in ball_ids}
    ceilings = {cid: float(by_id[cid]["flight_steps"]) / cap_fps for cid in ball_ids}
    bearings = {cid: float(by_id[cid]["bearing_deg"]) for cid in ball_ids}
    print(f"캡처 {args.speed:.0f} m/s {len(clips)}편 (공 {len(ball_ids)} / 무공 "
          f"{len(null_ids)}) · {cap_fps:.0f} fps", flush=True)
    probability = {name: {} for name in specs}
    dir_features = {name: {} for name in specs}
    cap_frames = {}
    for graph in needed:
        edges = graphs[graph]
        here = [name for name, spec in specs.items() if spec.graph_key == graph]
        for index, clip in enumerate(clips):
            cid = clip["clip_id"]
            if cid not in cap_frames:
                cap_frames[cid] = fe.encode_frames(
                    fe.crop_for_closed_loop(np.load(PROJECT_ROOT / clip["path"])),
                    camera=camera, settings=settings)
            report = cap_frames[cid]
            spikes = circuit_spike_series(ctx, report, edges, cid, dn_ids, cap_fps)
            matrix = per_frame_features(spikes, dn_ids, report.n_frames, cap_fps,
                                        args.window_ms)
            for name in here:
                rows = features_from_matrix(matrix, dn_ids, specs[name])
                if models[name]["alarm"] is not None:
                    probability[name][cid] = [
                        float(p) for p in dec.predict_proba(models[name]["alarm"], rows)]
                dir_features[name][cid] = [
                    float(v) for v in np.max(np.asarray(rows, dtype=float), axis=0)]
            if (index + 1) % 50 == 0:
                print(f"  [{graph}] 캡처 {index + 1}/{len(clips)}편 "
                      f"({(time.monotonic() - started) / 60:.1f}분)", flush=True)

    for name in specs:
        if models[name]["alarm"] is None:
            models[name]["capture"] = None
            models[name]["capture_direction"] = None
            continue
        row = capture_row(probability[name], ball_ids, null_ids, arrivals, ceilings,
                          fps=cap_fps, detector=name,
                          ceiling=args.main_fa_ceiling)
        models[name]["capture"] = row
        models[name]["capture_direction"] = direction_accuracy(
            models[name]["direction"], dir_features[name], bearings)
        print(f"  {name} 캡처: 임계 {row['threshold']} · 경보율 {row['alarm_rate']} · "
              f"선행 중앙 {row['lead_s']['median']} s · >=0.43 s "
              f"{row['lead_s']['fraction_ge_needed']} · 헛경보 "
              f"{row['false_alarm_rate']} · 방향 "
              f"{models[name]['capture_direction']['accuracy']}", flush=True)

    payload = {
        "stage": "f3_gf_specificity", "registered": "D200", "split": "dev",
        "form": "logistic", "readouts": models, "type_listing": listing,
        "window_ms": args.window_ms, "frontal_excluded_deg": FRONTAL_DEG,
        "n_dev_clips": len(clip_ids), "n_dev_approach_clips": n_approach,
        "n_direction_clips": len(labelled),
        "n_capture_ball": len(ball_ids), "n_capture_null": len(null_ids),
        "capture_dir": str(args.capture_dir), "capture_speed_m_s": args.speed,
        "seed": int(args.seed), "folds": int(args.folds),
        "graph_version": ctx.graph_version, "graph_hash": ctx.pilot["graph_hash"],
        "pilot_config": str(args.pilot_config),
        "shuffle_reports": shuffle_reports,
        "runtime_s": time.monotonic() - started,
        "note": "[확실] 학습 없음. 판독마다 **같은 형태·같은 절차**로 dev에서 적합하고 "
                "로봇 캡처에서 같은 규칙으로 임계값을 보정했다. 회로는 그래프마다 한 "
                "번만 돌리고 판독은 그 표에서 열을 골랐다(값은 따로 계산한 것과 같다). "
                "적합할 수 없는 판독은 0으로 메우지 않고 사유와 함께 남겼다. test "
                "분할은 열지 않았다",
    }
    if args.append:
        payload = merge_into(payload, args.out)
        print(f"  앞선 판독 {payload['appended']['kept']}개를 그대로 두고 "
              f"{len(payload['appended']['added'])}개를 더했다", flush=True)
    distinct = check_calibration_distinct(payload, out_path=args.out)
    if distinct:
        print(f"[specificity] 보정 구별 검사 실패 {len(distinct)}건 - 쓰지 않는다:",
              flush=True)
        for problem in distinct:
            print("  -", problem, flush=True)
        raise SystemExit(
            "다른 귀무 모형이 같은 임계로 보정됐다 (D391). 새 섞기 집단을 더했다면 "
            "**보정 쪽 갈래**도 넣었는지 보라 - 폐루프만 고치면 임계가 기본 섞기에서 "
            "나온다")
    print(f"[specificity] 보정 구별 검사 통과 (판독 {len(payload.get('readouts') or {})}개)",
          flush=True)
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"[specificity] -> {args.out}  ({payload['runtime_s'] / 60:.1f}분)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
