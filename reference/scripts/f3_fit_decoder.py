"""사전 등록한 해독기를 **dev에서** 감지기별로 따로 적합한다 (D92·D117).

- 형태: 로지스틱 회귀 (`src/eval/decoder.py`), 감지기마다 **같은 형태·같은 절차**
- 입력:
  - `circuit_pattern`  : 출력 뉴런(DN) **세포별** 창 발화 수 (비교 ②)
  - `circuit_gf`       : GF(DNp01) 좌·우 2차원 (비교 ⑥, D115)
  - `circuit_shuffled` : 섞은 회로의 같은 차원 (비교 ③, 이 그래프에서 다시 섞는다)
  - `engineered`       : 검출 덩어리의 방위 (비교 ④)
- 라벨: dev 클립의 **방위 부호**(오라클). 정면 띠(|방위| < 5°)는 제외한다 (D112)
- **적합 정확도와 군집 교차검증 정확도를 함께** 적는다 (D117). 고차원 입력에서
  적합 정확도만 보면 과대적합이 보이지 않는다.
- 구간은 **군집 부트스트랩**(군집 = 자극 그룹)으로 교차검증 맞춤 여부에 붙인다.
- **test 분할은 열지 않는다** (규칙 11)

경보 판독은 여기서 적합하지 않는다 - 단계 2의 경보 시점 측정은 보정된 임계 판독을
쓴다(`scripts/f3_detect.py`). 경보 해독기는 대리 신호 학습 단계에서 붙인다.

    python scripts/f3_fit_decoder.py --max_clips 200
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FRONTAL_DEG = 5.0


def clip_azimuth_deg(oracle_record) -> float:
    """클립의 대표 방위 (|방위|가 가장 큰 프레임의 값, 도)."""
    import numpy as np

    poses = oracle_record["object_pose"]
    values = np.degrees([p["azimuth_rad"] for p in poses])
    return float(values[int(np.argmax(np.abs(values)))])


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="해독기 적합 (dev)")
    parser.add_argument("--max_clips", type=int, default=200)
    parser.add_argument("--window_ms", type=float, default=80.0)
    parser.add_argument("--detectors",
                        default="circuit_pattern,circuit_gf,circuit_shuffled,engineered")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"),
                        help="연결체 그래프를 정하는 파일럿 설정 (D114)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_decoders.json"))
    args = parser.parse_args(argv)

    from src.connectome import shuffle as shuf
    from src.eval import decoder as dec
    from src.eval.compare import encode_all, load_context
    from scripts.f3_detect import circuit_spike_series, per_cell_window_max

    ctx = load_context("dev", pilot_config=args.pilot_config)      # dev만 (규칙 11)
    print(f"그래프 {ctx.graph_version}: 뉴런 {len(ctx.neurons)} · 간선 {len(ctx.edges)}",
          flush=True)
    reports = encode_all(ctx)
    dn_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["role"] == "output",
                                              "neuron_id"]]
    gf_ids = [str(x) for x in ctx.neurons.loc[
        (ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"),
        "neuron_id"]]
    if not dn_ids or not gf_ids:
        raise SystemExit("그래프에 출력 뉴런(role=output)이나 DNp01이 없다")
    edges_shuffled, shuffle_report = shuf.shuffle_edges(ctx.edges,
                                                        seed=int(ctx.pilot["seed"]))
    print(f"DN {len(dn_ids)}세포 (GF {len(gf_ids)}) | 섞은 회로 간선 변경 "
          f"{shuffle_report.edges_changed_fraction:.3f}", flush=True)

    labelled = []
    for cid in ctx.clip_ids:
        az = clip_azimuth_deg(ctx.oracle[cid])
        if abs(az) >= FRONTAL_DEG:
            labelled.append((cid, 1.0 if az > 0 else 0.0))
    labelled = labelled[:args.max_clips]
    print(f"적합용 dev 클립 {len(labelled)}편 (|방위| >= {FRONTAL_DEG}°, "
          f"왼쪽 {sum(1 for _, y in labelled if y == 1)}편)", flush=True)

    #: 세포별 특징 이름 (해독기 입력 차원을 사람이 읽을 수 있게 남긴다)
    def names_for(ids):
        meta = ctx.neurons.set_index(ctx.neurons["neuron_id"].astype(str))
        return [f"{meta['cell_type'].get(i, '?')}_{meta['side'].get(i, '?')}_{i[-4:]}"
                for i in ids]

    models, started = {}, time.monotonic()
    for detector in [d for d in args.detectors.split(",") if d]:
        X, y, groups = [], [], []
        ids = gf_ids if detector == "circuit_gf" else dn_ids
        for cid, label in labelled:
            report = reports[cid]
            if detector == "engineered":
                az = [f.azimuth_rad for f in report.features if f.detected]
                if not az:
                    continue
                X.append([float(np.degrees(np.nanmean(az)))])
            else:
                edges = edges_shuffled if detector == "circuit_shuffled" else ctx.edges
                spikes = circuit_spike_series(ctx, report, edges, cid, ids,
                                              ctx.camera.fps)
                X.append(per_cell_window_max(spikes, ids, report.n_frames,
                                             ctx.camera.fps, args.window_ms))
            y.append(label)
            groups.append(ctx.group_of[cid])
        if len(set(y)) < 2:
            print(f"  {detector}: 라벨이 한 종류다 - 건너뛴다", flush=True)
            continue
        model = dec.fit_logistic(X, y, seed=args.seed)
        model["detector"] = detector
        model["fit_accuracy"] = dec.accuracy(model, X, y)
        model["feature_names"] = (["azimuth_deg"] if detector == "engineered"
                                  else names_for(ids))
        # D117: 같은 형태·같은 절차로 군집 교차검증
        cv = dec.group_cv_report(X, y, groups, k=args.folds, seed=args.seed)
        tested_groups = [groups[i] for i in cv["tested_indices"]]
        cv["ci95"] = list(dec.cluster_bootstrap_ci(cv["correct_flags"], tested_groups,
                                                   seed=args.seed))
        cv.pop("tested_indices")
        cv.pop("correct_flags")
        model["cross_validation"] = cv
        model["n_groups"] = len(set(groups))
        models[detector] = model
        print(f"  {detector}: 입력 {model['n_features']}차원 | 적합 정확도 "
              f"{model['fit_accuracy']:.3f} | 교차검증 {cv['accuracy']:.3f} "
              f"{cv['ci95']} (그룹 {model['n_groups']}, n={model['n_samples']})",
              flush=True)

    payload = {"stage": "f3_fit_decoder", "split": "dev", "form": "logistic",
               "frontal_excluded_deg": FRONTAL_DEG, "window_ms": args.window_ms,
               "n_labelled_clips": len(labelled), "models": models,
               "graph_version": ctx.graph_version,
               "graph_hash": ctx.pilot["graph_hash"],
               "pilot_config": str(args.pilot_config),
               "n_output_neurons": len(dn_ids), "n_gf_neurons": len(gf_ids),
               "shuffle_report": shuffle_report.as_dict(),
               "runtime_s": time.monotonic() - started,
               "note": "D92·D117: 형태·학습 데이터(dev)·절차를 감지기마다 같게 두고 "
                       "따로 적합한다. 적합 정확도와 군집 교차검증을 함께 적는다. "
                       "test 분할은 열지 않았다"}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"[decoder] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
