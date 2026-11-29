"""폐루프 신호 경로 — 카메라 → 인코더 → 감지기 → 해독기 → 경보·방향 (D160·D154 조건 4).

이 모듈이 있는 이유 `[확실]`: 학습은 **대리 신호**로 돌리고(D90·D164) 폐루프 평가와
감지기 학습 전 관문(D160)은 **실제 감지기**로 돌린다. 둘의 차이가 결과의 일부이므로
폐루프 쪽도 측정과 **같은 판독**을 써야 한다.

같게 맞춘 것:

- 인코더는 `src/encoder/streaming.py` (= `encode_frames`와 같은 값, 시험으로 고정).
- 회로는 `src/circuit/online.py` (= 한 번에 돌린 결과와 같은 값, 시험으로 고정).
- 경보는 **주 판독**(dev 적합 해독기, D162)의 확률에 **캡처에서 보정한 임계값**과
  **같은 확정 프레임 수**(D126)를 적용한다. 임계값은 `reports/f3_alarm_timing.json`의
  캡처 행에서 읽는다 — **여기서 다시 보정하지 않는다**.
- 방향은 사전 등록한 방향 해독기(D92·D117)다. ⑦은 ④와 같은 덩어리 방위 판독(D163).

사전 등록이 비워 둔 칸 둘, **D166으로 보고**한다 `[확실]`:

1. 오프라인 방향 판독의 특징은 "클립 전체에서 세포별 창 발화 수의 **최댓값**"인데
   그것은 경보 뒤 프레임까지 쓰므로 **인과적이지 않다**. 폐루프에서는 지금까지의
   최댓값만 쓸 수 있다(**인과 누적 최댓값**).
2. 방향 해독기는 **쪽(side)만** 내놓는다(로지스틱 이진 분류). 그래서 방향 신호를
   `(0, ±1)` 단위 벡터로 준다 — "쪽은 알고 각도는 모른다". ①(정답)만 참 방위의
   `(cos, sin)`을 받는다(상한의 특권이고 그 자체가 비교의 일부다).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: ⑦ 후보의 입력 반포화 상수 (E0 선택값, D163)
TTC_INTEGRATOR_HALF_SATURATION = 64.0
#: ④ 공학식(`lplc2_functional`)의 alpha - `scripts/f3_detect.py: engineered_signal`과 같다
ENGINEERED_ALPHA = 0.5
CIRCUIT_DETECTORS = ("circuit_pattern", "circuit_gf", "circuit_shuffled")
DETECTORS = CIRCUIT_DETECTORS + ("engineered", "ttc_integrator")
#: ⑧ **좌우 전용 기준선** (P0-2, 2026-11-16 심사 지시). 커넥톰도 ④의 η 함수도
#: 쓰지 않는다 - 경보는 덩어리의 **각크기** 하나, 방향은 ④와 **같은** 덩어리 방위다.
#: 묻는 것: "배선의 이득이 '좌우 어느 쪽이냐' 하나로 설명되는가".
#: 이름이 `DETECTORS`에 없으므로 보정·해독기는 **판독 보고서**(`--readout-report`)
#: 에서 온다 - 등록된 다섯의 출처는 그대로다. 회로는 세우지 않는다.
NO_CIRCUIT_READOUTS = ("camera_side",)


def head_camera_cfg(policy_dt: float, *, width: int = 160, height: int = 120):
    """머리 카메라 설정 (`scripts/f3_capture.py`와 **같은 값**, D96)."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/HeadCam", update_period=float(policy_dt),
        width=int(width), height=int(height), data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=15.0, horizontal_aperture=20.0,
                                         clipping_range=(0.05, 60.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0),
                                   convention="world"))


def third_person_camera_cfg(policy_dt: float, *, width: int = 240, height: int = 180):
    """3인칭 카메라 (녹화용, D179). **머리 카메라와 다른 센서**이고 감지기는 보지 않는다.

    왜 시야를 넓히는가 `[확실]`: 로봇과 공이 한 화면에 들어와야 "무엇을 피했나"가
    보인다. 초점 12 mm · 조리개 20 mm면 가로 시야가 약 79°다.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/ThirdCam", update_period=float(policy_dt),
        width=int(width), height=int(height), data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.0,
                                         clipping_range=(0.05, 60.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0),
                                   convention="world"))


#: D200 판독(Q1·Q2·Q3)의 해독기·경보 보정값 (`scripts/f3_gf_specificity.py`가 쓴다)
SPECIFICITY_REPORT = PROJECT_ROOT / "reports" / "f3_gf_readouts.json"


def readout_calibration(detector: str, *, report_path=None) -> dict:
    """D200 판독의 경보 임계값을 **그대로** 읽는다 (여기서 보정하지 않는다).

    등록된 다섯 감지기와 **같은 규칙**으로 보정한 값이다 - 로봇 캡처에서 헛경보율
    <= 0.20이 되는 가장 낮은 임계값, 확정 프레임 수는 `min_frames_for`. 없는 판독을
    0이나 기본값으로 메우지 않고 **멈춘다**(규칙 5).
    """
    path = Path(report_path or SPECIFICITY_REPORT)
    if not path.is_file():
        raise SystemExit(f"D200 판독 보고서가 없다: {path} "
                         f"(scripts/f3_gf_specificity.py를 먼저 돌린다)")
    readouts = json.loads(path.read_text(encoding="utf-8"))["readouts"]
    row = readouts.get(detector)
    if row is None:
        raise SystemExit(f"{detector}의 줄이 없다: {path}")
    capture = row.get("capture") or {}
    if capture.get("threshold") is None:
        raise SystemExit(f"{detector}의 캡처 보정 임계값이 없다: {path}")
    #: 판독 이름을 보고서가 적어 두면 그대로 쓴다 - ⑧(P0-2)은 해독기가 아니라
    #: **각크기 원값의 보정 임계**로 돈다. 적지 않은 보고서는 예전대로 해독기다.
    return {"threshold": float(capture["threshold"]),
            "reading": str(capture.get("reading") or "해독기 확률"),
            "false_alarm_rate": capture.get("false_alarm_rate"),
            "registered": "D200", "source": str(path)}


#: 등록된 보정 (D206). 기본값으로 **조용히 집어오지 않는다** - 부르는 쪽이 고른다.
REGISTERED_TIMING = PROJECT_ROOT / "reports" / "f3_alarm_timing_coincide.json"
PRE_RESHOOT_TIMING = PROJECT_ROOT / "reports" / "f3_alarm_timing.json"


def alarm_threshold(detector: str, *, timing_path=None, dataset: str = "capture",
                    readout_report=None, allow_reading_fallback: bool = False) -> dict:
    """측정에서 쓴 경보 임계값을 **그대로** 읽는다 (여기서 보정하지 않는다).

    `timing_path`는 **반드시 받아야 한다** (D206의 가드): 예전에는 없으면
    `reports/f3_alarm_timing.json`으로 떨어졌는데 그것이 **재촬영 전** 보정이라,
    주 폐루프 25회가 과제 결합(`coincide`)과 어긋난 임계값으로 돌았다. 어느 보정을
    쓰는지는 결과를 바꾸므로 **부르는 쪽이 적게** 한다.

    `allow_reading_fallback`도 기본이 꺼짐이다: 주 판독은 해독기다(D162). 해독기
    줄이 없을 때 조용히 `보정 임계`로 떨어지면 그 감지기만 **다른 판독**으로
    재어진다 - 실제로 ⑦이 그렇게 1e-06으로 돌았다(D206).
    """
    if detector not in DETECTORS:
        # D200 판독은 다른 보고서에 있다. 등록된 다섯의 출처는 **바뀌지 않는다**.
        return readout_calibration(detector, report_path=readout_report)
    if timing_path is None:
        raise SystemExit(
            f"{detector}: 경보 보정 파일을 적지 않았다 - 실행을 **거부한다** "
            f"(D206). `--timing`으로 고른다: 등록된 보정은 "
            f"{REGISTERED_TIMING.name}(주 과제 결합 coincide · D121 재촬영본)이고, "
            f"{PRE_RESHOOT_TIMING.name}은 **재촬영 전** 보정이다 - 그것으로 잰 "
            f"결과는 '재촬영 전 보정 하의 결과'로만 쓴다")
    path = Path(timing_path)
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    # 주 판독은 해독기다(D162). 임계 판독으로 떨어지는 것은 **부르는 쪽이 켤 때만**
    # 되고, 그때도 **어느 판독인지 돌려준다** (조용히 섞이면 비교가 깨진다).
    readings = ("해독기 확률", "보정 임계") if allow_reading_fallback else ("해독기 확률",)
    for wanted in readings:
        for row in rows:
            if (row["dataset"] == dataset and row["detector"] == detector
                    and row["reading"] == wanted):
                return {"threshold": float(row["threshold"]), "reading": wanted,
                        "false_alarm_rate": row.get("false_alarm_rate"),
                        "source": str(path)}
    has_any = any(row["dataset"] == dataset and row["detector"] == detector
                  for row in rows)
    if has_any and not allow_reading_fallback:
        raise SystemExit(
            f"{detector}: {path.name}에 **해독기 확률** 줄이 없다 - 임계 판독으로 "
            f"조용히 떨어지지 않는다 (D162·D206). 등록된 보정"
            f"({REGISTERED_TIMING.name})에는 다섯 감지기 전부의 해독기 줄이 있다")
    raise SystemExit(f"{detector}의 {dataset} 행이 없다: {path}")


def one_frame_report(feature, camera):
    """특징 하나를 담은 `EncoderReport` - 클립 단위 함수를 프레임에 쓰려고."""
    from src.encoder import features as fe

    return fe.EncoderReport(clip_id="online", camera=camera, features=[feature],
                            settings={})


def integrator_tables(context):
    """⑦ 후보의 복제용 뉴런·간선 표 (GF 입력 간선 예산을 그대로 베낀다, D163)."""
    import pandas as pd

    from src.baselines import ttc_integrator as ti

    neurons = context.neurons
    gf_ids = [str(x) for x in neurons.loc[
        (neurons["role"] == "output") & (neurons["cell_type"] == "DNp01"), "neuron_id"]]
    gf_in_edges = context.edges[context.edges["post_id"].astype(str).isin(gf_ids)]
    input_ids, graph = ti.synthetic_graph(gf_in_edges)
    rows = [{"neuron_id": ti.OUTPUT_ID, "cell_type": ti.NAME, "side": "not_applicable",
             "role": "output"}]
    rows += [{"neuron_id": nid, "cell_type": ti.NAME, "side": "not_applicable",
              "role": "input"} for nid in input_ids]
    return pd.DataFrame(rows), graph


def _plan_index(env, index: int) -> int:
    """환경이 지금 에피소드에 쓴 짝 계획 번호 (D314). 없으면 -1."""
    plans = getattr(env, "current_plan", None)
    if plans is None:
        return -1
    try:
        return int(plans[int(index)])
    except (IndexError, TypeError, ValueError):
        return -1


class ClosedLoopSignal:
    """정책 스텝마다 프레임을 받아 `(경보, 방향)`을 내놓는다 (`signal_fn` 규약).

    `frames_fn()`은 (n_envs, 행, 열) 회색 프레임을 돌려주는 함수다 — 환경에서 읽어 오는
    부분을 떼어 두어 **Isaac 없이도 시험**할 수 있다.
    """

    def __init__(self, detector: str, frames_fn: Callable[[], Any], *, n_envs: int,
                 camera, context=None, alarm_model=None, direction_model=None,
                 threshold: float | None = None, min_frames: int | None = None,
                 window_ms: float = 80.0, settings: Mapping[str, Any] | None = None,
                 seed: int = 20271101, warmup_steps: int = 1) -> None:
        import numpy as np

        from scripts.f3_detect import min_frames_for
        from src.encoder import features as fe
        from src.encoder.streaming import StreamingEncoder

        from scripts import f3_readouts as ro

        # 등록된 다섯은 그대로. 그 밖의 이름은 **D200 판독표**로 푼다 - 모르는 이름은
        # 거기서 멈춘다(추측하지 않는다, 규칙 2).
        self.readout = None
        if detector not in DETECTORS and detector not in NO_CIRCUIT_READOUTS:
            if context is None:
                raise SystemExit(f"{detector}: D200 판독에는 그래프 맥락(context)이 "
                                 f"필요하다")
            self.readout = ro.spec(detector, context.neurons)
        cfg = dict(fe.DEFAULT_SETTINGS)
        cfg.update(fe.CLOSED_LOOP_SETTINGS)          # 인코더 v3 (D109)
        cfg.update(settings or {})
        self.detector = str(detector)
        self.frames_fn = frames_fn
        self.n_envs = int(n_envs)
        self.camera = camera
        self.settings = cfg
        self.window_ms = float(window_ms)
        self.seed = int(seed)
        self.context = context
        self.alarm_model = alarm_model
        self.direction_model = direction_model
        self.min_frames = int(min_frames if min_frames is not None
                              else min_frames_for(detector))
        self.threshold = float(threshold if threshold is not None
                               else alarm_threshold(detector)["threshold"])
        self.encoders = [StreamingEncoder(camera, cfg) for _ in range(self.n_envs)]
        self.circuit = None
        self.input_rows: list[dict] = []
        if (self.detector in CIRCUIT_DETECTORS or self.detector == "ttc_integrator"
                or self.readout is not None):
            self._build_circuit()
        # 되돌림 뒤 첫 프레임은 **카메라가 새 자리에서 아직 렌더하지 않은** 프레임일
        # 수 있다(센서는 자기 주기로 돈다). 그 프레임은 인코더에 넣되 **경보는 걸지
        # 않는다** - 그러지 않으면 되돌림마다 헛경보가 한 번씩 생긴다.
        self.warmup_steps = int(warmup_steps)
        self._since_reset = np.zeros(self.n_envs, dtype=int)
        self._run = np.zeros(self.n_envs, dtype=int)
        self._on = np.zeros(self.n_envs, dtype=bool)
        self._side = np.zeros(self.n_envs)
        width = (self.readout.n_features if self.readout is not None
                 else (len(self.circuit.output_ids) if self.circuit is not None else 1))
        self._feature_max = np.zeros((self.n_envs, width))
        #: ④·⑦의 방향 특징(검출된 프레임 방위의 누적 평균). **에피소드마다 비운다** -
        #: 예전에는 첫 호출에서 만들고 비우지 않아 앞 에피소드의 방위가 섞였다 (D315).
        self._azimuth_sum = np.zeros(self.n_envs)
        self._azimuth_n = np.zeros(self.n_envs)
        self.counters = {"steps": 0, "alarms": 0}

    # ------------------------------------------------------------ #
    def _build_circuit(self) -> None:
        from brian2 import ms

        from src.circuit.online import build_online
        from src.connectome import shuffle as shuf

        ctx = self.context
        if ctx is None:
            raise SystemExit("회로·적분기 입력에는 그래프 맥락(context)이 필요하다")
        monitor_ids = None
        if self.detector == "ttc_integrator":
            neurons, edges = integrator_tables(ctx)
        else:
            neurons, edges = ctx.neurons, ctx.edges
            if self.detector == "circuit_shuffled":
                edges, _ = shuf.shuffle_edges(ctx.edges, seed=int(ctx.pilot["seed"]))
            if self.detector == "circuit_gf":
                # ⑥은 **같은 망의 다른 판독**이다: 망·입력은 그대로 두고 GF만 읽는다
                monitor_ids = [str(x) for x in neurons.loc[
                    (neurons["role"] == "output")
                    & (neurons["cell_type"] == "DNp01"), "neuron_id"]]
            if self.readout is not None:
                # D200 판독도 **같은 망의 다른 판독**이다(Q2만 간선을 섞는다).
                if self.readout.graph == "hemi_shuffled":
                    # (e) **반구 보존 섞기** (D218): 같은 (전 반구, 후 반구) 안에서만
                    # 교환하고 가중치를 전역 순열하지 **않는다** - 전역 섞기를 쓰면
                    # 기존 ③을 한 번 더 재는 셈이 된다.
                    edges, _ = shuf.shuffle_edges_within_hemisphere(
                        ctx.edges, seed=int(self.readout.shuffle_seed),
                        scope_pre_types=HEMI_SCOPE)
                elif self.readout.graph == "shuffled_keepw":
                    # (f) **가중치 보존 전역 섞기** (D388): 전역 섞기와 같은 이중 간선
                    # 교환이지만 가중치를 **전역 순열하지 않는다** - 간선이 자기
                    # `synapse_count`를 들고 간다. 그래서 좌우 분리만 깨지고
                    # 가중치 배치는 그대로다(D387이 가른 두 축 가운데 하나).
                    edges, _ = shuf.shuffle_edges(
                        ctx.edges, seed=int(self.readout.shuffle_seed),
                        permute_weights=False)
                elif self.readout.graph == "shuffled_gfio":
                    # (g) **입력량 보존 좌우 교차 섞기** (D396 · P0-4): GF로 들어가는
                    # 간선 가운데 가중치가 같은 좌·우 쌍의 뒤 끝을 맞바꾼다. GF 세포
                    # 마다의 입력 합·차수가 **정확히** 보존되므로, 기존 섞기에 붙어
                    # 있던 "입력이 14~22 % 늘었다"는 교란이 빠진다.
                    from src.connectome import shuffle_gfio as sgf

                    gf_ids = [str(i) for i in self.readout.ids]
                    edges, _ = sgf.swap_gf_inputs_across_hemisphere(
                        ctx.edges, gf_ids, int(self.readout.shuffle_seed))
                elif self.readout.graph == "shuffled":
                    # 섞기 **실현**마다 시드가 다르다 (D201). `None`이면 설정의
                    # `pilot.seed` - ③과 **같은 실현**이고 D200에 등록된 것이다.
                    edges, _ = shuf.shuffle_edges(
                        ctx.edges,
                        seed=int(self.readout.shuffle_seed
                                 if self.readout.shuffle_seed is not None
                                 else ctx.pilot["seed"]))
                monitor_ids = list(self.readout.ids)
        driven_ids = [str(x) for x in neurons.loc[neurons["role"] != "output",
                                                  "neuron_id"]]
        self.circuit = build_online(
            neurons, edges, self.n_envs, dt=float(ctx.pilot["dt_ms"]) * ms,
            step_ms=1000.0 / float(self.camera.fps), window_ms=self.window_ms,
            rng_seed=self.seed, monitor_ids=monitor_ids, driven_ids=driven_ids)
        self.input_rows = [{"neuron_id": str(r["neuron_id"]),
                            "cell_type": str(r["cell_type"]), "side": str(r["side"])}
                           for r in neurons.to_dict("records")]
        index = {row["neuron_id"]: i for i, row in enumerate(self.input_rows)}
        self._order = [index[nid] for nid in self.circuit.input_ids]
        # 녹화에 그릴 **좌·우 세포**를 가린다 (D219). 열 순서를 추측하지 않고
        # 그래프의 `side`로 가른다(규칙 2). 특징 열은 `readout.ids`(판독) 또는
        # `circuit.output_ids`(등록된 다섯)의 순서다.
        side_of = {str(r["neuron_id"]): str(r["side"])
                   for r in neurons.to_dict("records")}
        if self.readout is not None and self.readout.reduce == "hemisphere":
            # `hemisphere` 판독의 특징은 세포가 아니라 **좌 합 · 우 합 두 열**이다
            # (`f3_readouts.reduce_counts`와 같은 순서). 세포 수로 맞추면 터진다.
            self._cell_sides = ["left", "right"]
        else:
            columns = (list(self.readout.ids) if self.readout is not None
                       else [str(x) for x in self.circuit.output_ids])
            self._cell_sides = [side_of.get(nid) for nid in columns]

    # ------------------------------------------------------------ #
    def cell_firings(self) -> dict:
        """좌·우 판독 세포의 **누적 최댓값 특징** (D219의 화면 요소).

        쪽이 좌·우로 갈리지 않는 판독(세포가 한쪽뿐이거나 쪽을 모르는 경우)은
        **`None`**이다 - 0으로 적으면 "안 켰다"로 읽힌다(규칙 5). 이 값은
        **결정에 쓰이지 않는다**(진단값, D176).
        """
        import numpy as np

        sides = list(getattr(self, "_cell_sides", None) or [])
        features = np.asarray(self._feature_max, dtype=float)
        out: dict[str, list] = {"cell_left": [], "cell_right": []}
        columns = {"left": [i for i, s in enumerate(sides) if s == "left"],
                   "right": [i for i, s in enumerate(sides) if s == "right"]}
        #: 쪽 목록이 **열 수와 맞아야** 쓴다 - 안 맞으면 비운다(터지지 않게)
        usable = bool(columns["left"] and columns["right"]
                      and features.ndim == 2
                      and len(sides) == features.shape[1])
        for env in range(self.n_envs):
            for name, side in (("cell_left", "left"), ("cell_right", "right")):
                if not usable or env >= features.shape[0]:
                    out[name].append(None)
                    continue
                out[name].append(round(float(
                    features[env, columns[side]].max()), 4))
        return out

    # ------------------------------------------------------------ #
    def reset_envs(self, env_ids: Sequence[int], *, episode: int = 0) -> None:
        """에피소드 경계: 그 환경의 인코더·회로·확정 카운터를 비운다."""
        for env in env_ids:
            index = int(env)
            self.encoders[index].reset()
            self._run[index] = 0
            self._on[index] = False
            self._side[index] = 0.0
            self._since_reset[index] = 0
            self._feature_max[index, :] = 0.0
            self._azimuth_sum[index] = 0.0         # D315: 앞 에피소드 방위를 버린다
            self._azimuth_n[index] = 0.0
        if self.circuit is not None:
            self.circuit.reset_envs([int(e) for e in env_ids], episode=int(episode))

    # ------------------------------------------------------------ #
    def detector_values(self):
        """이 스텝의 감지기 출력: (경보 판독에 쓸 값, 방향 특징 벡터)."""
        import numpy as np

        frames = np.asarray(self.frames_fn())
        features = [self.encoders[e].push(frames[e]) for e in range(self.n_envs)]
        if self.detector == "camera_side":
            # ⑧ 좌우 전용 기준선 (P0-2): 경보 값은 **각크기(도)** 하나다. 팽창률도
            # η도 TTC도 쓰지 않는다 - "뭔가 크게 보인다"는 가장 단순한 신호다.
            # 방향 특징은 ④와 **같은** 덩어리 방위이므로, ⑥과의 차이는 "커넥톰이냐
            # 단순 크기+쪽이냐" 하나로 좁혀진다 `[확실]`.
            values = np.asarray(
                [float(np.degrees(f.angular_size_rad)) if f.detected
                 and np.isfinite(f.angular_size_rad) else 0.0 for f in features],
                dtype=float)
            azimuth = np.asarray(
                [float(np.degrees(f.azimuth_rad)) if f.detected
                 and np.isfinite(f.azimuth_rad) else np.nan for f in features])
            return values[:, None], azimuth[:, None], features
        if self.detector == "engineered":
            from src.baselines import lplc2_functional as lf

            values = np.asarray(
                [float(lf.signal(one_frame_report(f, self.camera),
                                 alpha=ENGINEERED_ALPHA)["eta"][0])
                 for f in features], dtype=float)
            # 방향 특징은 ④의 판독과 같다: 검출된 덩어리의 방위(도)
            azimuth = np.asarray(
                [float(np.degrees(f.azimuth_rad)) if f.detected
                 and np.isfinite(f.azimuth_rad) else np.nan for f in features])
            return np.nan_to_num(values, nan=0.0)[:, None], azimuth[:, None], features
        if self.detector == "ttc_integrator":
            from src.baselines import ttc_window as tw

            rates = np.asarray(
                [float(tw.rate_series(one_frame_report(f, self.camera),
                                      TTC_INTEGRATOR_HALF_SATURATION)[0])
                 for f in features], dtype=float)
            counts = self.circuit.step(
                rates_hz=np.repeat(rates[:, None], len(self.circuit.input_ids), axis=1))
            azimuth = np.asarray(
                [float(np.degrees(f.azimuth_rad)) if f.detected
                 and np.isfinite(f.azimuth_rad) else np.nan for f in features])
            return counts, azimuth[:, None], features
        from src.encoder.streaming import frame_rates

        rates = np.asarray([frame_rates(f, self.input_rows,
                                        self.context.pilot["mapping"])
                            for f in features], dtype=float)
        counts = self.circuit.step(rates_hz=rates[:, self._order])
        if self.readout is not None:
            from scripts import f3_readouts as ro

            counts = ro.reduce_counts(counts, self.readout)
        return counts, counts, features

    # ------------------------------------------------------------ #
    def __call__(self, env, step: int):
        """`signal_fn(env, step)` - 경보(0/1)와 방향 `(0, ±1)`을 돌려준다."""
        import numpy as np

        from src.eval import decoder as dec

        torch = env._torch
        values, direction_features, features = self.detector_values()
        self.counters["steps"] += 1
        # 경보 판독: 해독기가 있으면 확률, 없으면(⑦) 창 발화 수 그대로
        if self.alarm_model is not None:
            scores = np.asarray(dec.predict_proba(self.alarm_model, values.tolist()),
                                dtype=float)
        else:
            scores = np.asarray(values, dtype=float).sum(axis=1)
        for e in range(self.n_envs):
            self._since_reset[e] += 1
            if self._since_reset[e] <= self.warmup_steps:
                self._run[e] = 0                   # 예열 프레임: 경보를 걸지 않는다
                continue
            if scores[e] >= self.threshold:
                self._run[e] += 1
            else:
                self._run[e] = 0
            if not self._on[e] and self._run[e] >= self.min_frames:
                self._on[e] = True                    # 켜지면 끝까지 (D129·D164 규칙 2)
                self.counters["alarms"] += 1
        # 방향: **인과 누적 최댓값**으로 사전 등록한 해독기를 돌린다 (D166)
        feature = np.asarray(direction_features, dtype=float)
        if self.detector in ("engineered", "ttc_integrator", "camera_side"):
            # ④·⑦·⑧은 "검출된 프레임의 평균 방위"가 특징이다 - 누적 평균으로 간다
            seen = np.isfinite(feature[:, 0])
            self._azimuth_sum[seen] += feature[seen, 0]
            self._azimuth_n[seen] += 1
            with np.errstate(invalid="ignore", divide="ignore"):
                running = np.where(self._azimuth_n > 0,
                                   self._azimuth_sum / np.maximum(self._azimuth_n, 1),
                                   0.0)
            direction_input = running[:, None]
        else:
            self._feature_max = np.maximum(self._feature_max, feature)
            direction_input = self._feature_max
        # 녹화 겹쳐 그리기용 진단값 (프레임마다 덮어쓴다, D176). 결정에는 쓰지 않는다.
        self.last_diagnostics = {
            "score": [round(float(v), 5) for v in np.asarray(scores).ravel()],
            "latched": [bool(v) for v in self._on],
            "detected": [bool(f.detected) for f in features],
            "azimuth_deg": [(round(float(np.degrees(f.azimuth_rad)), 2)
                             if f.detected and np.isfinite(f.azimuth_rad) else None)
                            for f in features],
            "size_deg": [(round(float(np.degrees(f.angular_size_rad)), 3)
                          if f.detected and np.isfinite(f.angular_size_rad) else None)
                         for f in features],
            **self.cell_firings(),
        }
        alarm = torch.zeros(self.n_envs, device=env.device)
        direction = torch.zeros((self.n_envs, 2), device=env.device)
        if self.direction_model is not None:
            predicted = dec.predict(self.direction_model, direction_input.tolist())
            for e in range(self.n_envs):
                # 해독기 라벨 1 = 캡처 `bearing_deg < 0` (D119의 틀 맞춤).
                # 신호는 bearing 틀의 **쪽**이므로 1 → −1쪽이다.
                self._side[e] = -1.0 if float(predicted[e]) >= 0.5 else 1.0
        for e in range(self.n_envs):
            if not self._on[e]:
                continue
            alarm[e] = 1.0
            direction[e, 1] = float(self._side[e])    # (0, ±1): 쪽만 안다 (D166)
        # 겹쳐 그릴 "판독 방향"은 **정책이 받는 값 그대로**다 (경보가 꺼지면 0)
        self.last_diagnostics["side"] = [round(float(direction[e, 1]), 3)
                                         for e in range(self.n_envs)]
        return alarm, direction

    def alarmed_this_episode(self, env_id: int) -> bool:
        """이번 에피소드에서 경보가 **한 번이라도** 켰나 (녹화 칸 판정용, D179).

        경보는 래치이고 에피소드마다 비우므로(`reset_envs`) 지금 켜져 있다는 것이
        곧 "이번 에피소드에 켰다"는 뜻이다.
        """
        return bool(self._on[int(env_id)])

    def report(self) -> dict:
        """실행에 같이 적는 진단 (판독·임계·확정 규칙을 숨기지 않는다)."""
        return {"detector": self.detector, "threshold": self.threshold,
                "min_frames": self.min_frames, "window_ms": self.window_ms,
                "encoder": "streaming v3 (= encode_frames)",
                "alarm_reading": ("해독기 확률" if self.alarm_model is not None
                                  else "보정 임계 (해독기 없음)"),
                "direction_feature": ("인과 누적 최댓값" if (
                    self.detector in CIRCUIT_DETECTORS or self.readout is not None)
                    else "인과 누적 평균 방위"),
                "direction_encoding": "(0, ±1) - 쪽만 (D166)",
                "circuit": (self.circuit.build_report if self.circuit is not None
                            else None),
                "warmup_steps": self.warmup_steps,
                "counters": dict(self.counters)}


# ------------------------------------------------------------------ #
# Isaac 쪽 손잡이 — 감지기는 별 프로세스에서 돈다 (D172)
# ------------------------------------------------------------------ #
VENV_PYTHON = str(PROJECT_ROOT / ".venv" / "bin" / "python")


def _movement_state(command_l1: float) -> str:
    """명령 L1 → 측정한 이동 상태 (대리 분포와 **같은 구분**, f3_surrogate)."""
    from scripts.f3_surrogate import movement_state_for

    return movement_state_for(command_l1)
#: 작업자 전선의 블록 순서 - **양쪽 끝이 이 하나를 본다** (D219에서 2블록 늘렸다).
#: 앞 두 블록만 정책이 본다. 뒤 여섯은 **녹화 겹쳐 그리기용 진단값**이고 결정에
#: 쓰이지 않으므로 이미 돈 실행의 숫자에는 영향이 없다 (D176).
WIRE_BLOCKS = ("alarm", "side", "score", "detected", "azimuth_deg", "size_deg",
               "cell_left", "cell_right")

#: (e) 반구 보존 섞기가 건드리는 간선의 **전 유형** (D218: LC4·LPLC2 → DN만)
HEMI_SCOPE = ("LC4", "LPLC2")

TAG_FRAME = b"F"
TAG_QUIT = b"Q"


class WorkerSignal:
    """`signal_fn` 규약을 지키면서 감지기를 **별 프로세스**에 맡긴다.

    왜 `[확실]`: Isaac 해석기에는 pandas·brian2가 없어 회로를 돌릴 수 없다. 프레임을
    파이프로 넘기고 (경보, 쪽)을 받는다. 되돌림은 환경의 스텝 카운터가 되돌아가는
    것으로 알아내 마스크로 함께 보낸다(감지기 쪽 인코더·회로 상태를 비운다).
    """

    def __init__(self, detector: str, frames_fn, *, n_envs: int, rows: int, cols: int,
                 fps: float, seed: int = 20271101, timing: str | None = None,
                 python: str | None = None, pilot_config: str | None = None,
                 alarm_decoders: str | None = None, decoders: str | None = None,
                 readout_report: str | None = None, swap=None) -> None:
        import subprocess

        import numpy as np

        self._np = np
        self.detector = str(detector)
        self.frames_fn = frames_fn
        self.n_envs, self.rows, self.cols = int(n_envs), int(rows), int(cols)
        setup = {
            "detector": self.detector, "n_envs": self.n_envs, "rows": self.rows,
            "cols": self.cols, "fps": float(fps), "seed": int(seed),
            "timing": timing,
            "pilot_config": pilot_config or str(PROJECT_ROOT / "configs"
                                                / "F3_connectome.yaml"),
            "alarm_decoders": alarm_decoders or str(PROJECT_ROOT / "reports"
                                                    / "f3_alarm_decoders.json"),
            "decoders": decoders or str(PROJECT_ROOT / "reports" / "f3_decoders.json"),
            # D200 판독의 해독기·보정값 (등록된 다섯은 이 파일을 보지 않는다)
            "readout_report": readout_report or str(SPECIFICITY_REPORT),
        }
        environment = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
        self.process = subprocess.Popen(
            [python or VENV_PYTHON, str(PROJECT_ROOT / "scripts"
                                        / "f3_detector_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            cwd=str(PROJECT_ROOT), env=environment)
        self.process.stdin.write((json.dumps(setup, ensure_ascii=False) + "\n").encode())
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise SystemExit("감지기 작업자가 악수 전에 죽었다 (stderr를 보라)")
        self.worker_report = json.loads(line.decode("utf-8"))
        self._init_state(swap=swap)

    # -------------------------------------------------------------- #
    def _init_state(self, *, swap=None) -> None:
        """줄·통계 상태를 세운다. 부속 프로세스 없이도 부를 수 있다(시험)."""
        np = self._np
        #: (c)2 신호 바꿔치기 (D216). `None`이면 **아무것도 바꾸지 않는다** -
        #: 평소 경로에는 정답이 닿지 않는다 (규칙 3).
        self.swap = swap
        self._last_step = np.full(self.n_envs, -1, dtype=np.int64)
        self._was_on = np.zeros(self.n_envs, dtype=bool)
        self._last_side = np.zeros(self.n_envs)
        self._flips = np.zeros(self.n_envs, dtype=int)
        self._open_row: list = [None] * self.n_envs
        #: 닫혔지만 **결과를 아직 못 받은** 줄 (D174, 2026-10-22 결함). 줄을 닫는
        #: 일은 `f3_env._push_signal()` 안에서 일어나고 결과는 그 **뒤에** 오므로
        #: (`f3_env.py`: episode_records → _reset_episode → _push_signal → on_step)
        #: 닫을 때 참조를 들고 있다가 뒤늦게 온 결과를 그 줄에 붙인다.
        self._awaiting_outcome: list = [None] * self.n_envs
        #: 에피소드마다 마지막으로 본 조건. 되돌림은 **한 스텝 뒤에** 보이므로
        #: 그때 `env.has_ball`·`env.bearing`은 이미 **다음** 에피소드 것이다 -
        #: 끝난 에피소드의 줄을 쓰려면 여기 담아 둔 값을 써야 한다
        self._seen: list = [None] * self.n_envs
        #: 환경마다 센 에피소드 번호. 같은 시드·같은 환경·같은 번호면 **같은 공**이므로
        #: 판독끼리 **짝으로** 맞댈 수 있다 (D200의 짝 비교). 같은 공인지는 줄의
        #: `has_ball`·`bearing_deg`로 **확인**하고 믿지 않는다.
        self._episode_of = np.zeros(self.n_envs, dtype=int)
        # 신호 통계 (대리 분포와 **같은 축**에서 맞대 보려고 모은다, D160 기준 (나)):
        # 에피소드마다 경보가 켜졌나 · 발사 전이었나 · 선행 시간이 얼마였나.
        self.signal_stats = {"episodes": 0, "alarms": 0, "pre_launch_alarms": 0,
                             "leads_s": []}
        #: 경보가 켜지는 순간의 **에피소드별 기록**. 클립별 기록과 같은 꼴이라
        #: 그대로 대리 표(D164)의 재료로 쓸 수 있다 - 그러면 표가 **반응을 포함**한다.
        self.episode_rows: list[dict] = []
        self.counters = {"steps": 0}

    # -------------------------------------------------------------- #
    def __call__(self, env, step: int):
        np = self._np
        torch = env._torch
        frames = np.ascontiguousarray(np.asarray(self.frames_fn(), dtype=np.uint8))
        steps = np.asarray([int(v) for v in env.episode_length_buf], dtype=np.int64)
        resets = (steps <= self._last_step).astype(np.uint8)
        self._last_step = steps
        if resets.any():
            self.signal_stats["episodes"] += int(resets.sum())
            for index in np.nonzero(resets)[0]:
                # 에피소드가 끝났다 - 열려 있던 기록에 **쪽 뒤집힘 수**를 채워 닫는다
                row = self._open_row[int(index)]
                if row is None:
                    # 경보가 없던 에피소드도 줄로 남긴다 `[확실]`: 이 기록이 대리 표의
                    # 재료이므로(D173) 조용한 에피소드를 빼면 경보율·헛경보율의
                    # **분모가 사라져** 둘 다 1.0이 된다 (규칙 5)
                    row = self._silent_row(int(index))
                if row is not None:
                    row["side_flips"] = int(self._flips[int(index)])
                    self.episode_rows.append(row)
                    # 결과는 아직 오지 않았다 - 이 줄을 들고 기다린다
                    self._awaiting_outcome[int(index)] = row
                self._open_row[int(index)] = None
                self._seen[int(index)] = None
                self._episode_of[int(index)] += 1
                self._flips[int(index)] = 0
                self._last_side[int(index)] = 0.0
            self._was_on[resets.astype(bool)] = False
        self.process.stdin.write(TAG_FRAME + resets.tobytes() + frames.tobytes())
        self.process.stdin.flush()
        size = 4 * self.n_envs
        blocks = len(WIRE_BLOCKS)       # 전선 목록 하나만 본다 (D219)
        reply = self.process.stdout.read(blocks * size)
        if reply is None or len(reply) < blocks * size:
            raise SystemExit("감지기 작업자의 답이 끊겼다 (stderr를 보라)")
        parts = [np.frombuffer(reply[k * size:(k + 1) * size], dtype=np.float32)
                 for k in range(blocks)]
        return self._consume(env, steps, parts)

    # -------------------------------------------------------------- #
    def _consume(self, env, steps, parts):
        """작업자의 답을 받아 (경보, 방향)을 만들고 **줄을 쓴다**.

        `__call__`에서 뺀 이유 `[확실]`: (c)2 바꿔치기가 들어가는 자리가 여기라서
        부속 프로세스 없이 시험해야 한다 - 바꿔치기한 값이 **줄에 남는지**가
        결과의 뜻을 바꾼다 (D216).
        """
        np = self._np
        torch = env._torch
        alarm_values, side_values = parts[0], parts[1]
        # (c)2 **신호 바꿔치기** (D216): 작업자의 답을 **받은 뒤** 바꾼다 - 감지기는
        # 정답을 보지 않는다(규칙 3). 바꾼 값으로 줄을 쓰므로 회피율과 방향
        # 정답률이 **같은 신호**를 가리킨다.
        if getattr(self, "swap", None) is not None:
            alarm_values, side_values = self.swap.apply(
                env, steps, alarm_values, side_values)
        # 뒤 네 블록은 **녹화 겹쳐 그리기용**이다. 정책·보상에는 쓰지 않는다.
        self.last_diagnostics = {
            "score": [round(float(v), 5) for v in parts[2]],
            "detected": [bool(v >= 0.5) for v in parts[3]],
            "azimuth_deg": [(None if not np.isfinite(v) else round(float(v), 2))
                            for v in parts[4]],
            "size_deg": [(None if not np.isfinite(v) else round(float(v), 3))
                         for v in parts[5]],
            # 좌·우 판독 세포의 **누적 최댓값 특징** (D219의 화면 요소).
            # 2세포 판독이 아니면 작업자가 NaN을 보내고 여기서 `None`이 된다.
            "cell_left": [(None if not np.isfinite(v) else round(float(v), 4))
                          for v in parts[6]],
            "cell_right": [(None if not np.isfinite(v) else round(float(v), 4))
                           for v in parts[7]],
            "latched": [bool(v >= 0.5) for v in alarm_values],
            # 판독 **쪽** (0, ±1) - 겹쳐 그릴 "판독 방향"이다 (D167).
            # 바꿔치기 팔에서는 **건네진** 쪽이다 (D216).
            "side": [round(float(v), 3) for v in side_values],
        }
        alarm = torch.zeros(self.n_envs, device=env.device)
        direction = torch.zeros((self.n_envs, 2), device=env.device)
        launched = [bool(v) for v in getattr(env, "launched", [False] * self.n_envs)]
        launch_step = [int(v) for v in getattr(env, "launch_step",
                                               [-1] * self.n_envs)]
        flight = int(getattr(env, "flight_steps", 0))
        fps = float(getattr(env, "fps", 50.0))
        for index in range(self.n_envs):
            alarm[index] = float(alarm_values[index])
            side = float(side_values[index])
            direction[index, 1] = side
            on = bool(alarm_values[index] >= 0.5)
            if on and not self._was_on[index]:
                # 경보가 켜지는 순간의 통계 (대리 분포의 재료와 같은 축)
                self.signal_stats["alarms"] += 1
                bearing = float(getattr(env, "bearing", [0.0] * self.n_envs)[index])
                has_ball = bool(getattr(env, "has_ball",
                                        [False] * self.n_envs)[index])
                command = 0.0
                if hasattr(env, "last_action"):
                    try:
                        command = float(env.last_action[index].abs().sum())
                    except Exception:                       # noqa: BLE001
                        command = 0.0
                # 짝 맞춤 열은 **경보 줄에도** 있어야 한다 (D200) `[확실]`: 공
                # 에피소드는 대부분 경보가 켜지므로(⑥에서 1,151 중 1,123),
                # 이 열이 없으면 짝 통계가 쓸 줄이 28개로 줄어든다. D188과 같은
                # 자리다 - 이 줄은 `_seen`을 펼치지 않는 **새 사전**이다.
                row = {"detector": self.detector,
                       "env_id": int(index),
                       "episode_index": int(self._episode_of[index]),
                       # D314: 짝 계획 번호 (짝 모드가 아니면 -1). 장면 짝은 이것으로 맞댄다
                       "plan_index": _plan_index(env, index),
                       "has_ball": has_ball,
                       "alarmed": True, "bearing_deg": round(bearing, 2),
                       "reported_side": side,
                       "movement_state": _movement_state(command),
                       "pre_launch": not launched[index]}
                if (not launched[index]) or not has_ball:
                    self.signal_stats["pre_launch_alarms"] += 1
                    row["remaining_s"] = None
                    row["false_alarm_side"] = side
                    row["direction_correct"] = False
                elif launch_step[index] >= 0:
                    lead = (launch_step[index] + flight - int(steps[index])) / fps
                    self.signal_stats["leads_s"].append(round(float(lead), 4))
                    row["remaining_s"] = round(float(lead), 4)
                    row["direction_correct"] = bool((side > 0) == (bearing > 0))
                self._open_row[index] = row     # 끝날 때 뒤집힘 수를 채워 닫는다
            # 경보가 켜져 있는 동안 **보고된 쪽이 바뀌는 횟수** (D174의 측정 대상):
            # 대리 신호는 에피소드당 한 번만 뽑으므로(D164 규칙 2) 이 수가 크면
            # 대리가 실제보다 **안정적인** 신호를 주고 있다는 뜻이다.
            if on:
                if (self._last_side[index] != 0.0 and side != 0.0
                        and side != self._last_side[index]):
                    self._flips[index] += 1
                self._last_side[index] = side
            self._was_on[index] = on
            # 끝난 에피소드의 줄을 쓸 때 필요한 조건 (경보가 없어도 남긴다)
            self._seen[index] = {
                "env_id": int(index), "episode_index": int(self._episode_of[index]),
                "plan_index": _plan_index(env, index),
                "has_ball": bool(getattr(env, "has_ball",
                                         [False] * self.n_envs)[index]),
                "bearing_deg": round(float(getattr(
                    env, "bearing", [0.0] * self.n_envs)[index]), 2),
                "movement_state": _movement_state(
                    float(env.last_action[index].abs().sum())
                    if hasattr(env, "last_action") else 0.0)}
        self.counters["steps"] += 1
        return alarm, direction

    def note_outcome(self, env_id: int, outcome: dict) -> None:
        """끝난 에피소드의 **결과**(맞음·넘어짐)를 그 줄에 합친다 (D174의 측정).

        왜 바깥에서 주는가 `[확실]`: 감지기는 결과를 보지 않는다(규칙 3). 결과는
        환경이 에피소드 기록으로 내놓는 값이고, 그 시점에 이 줄은 아직 열려 있다.
        """
        index = int(env_id)
        keep = {k: outcome[k] for k in ("hit", "fell", "episode_steps")
                if k in outcome}
        if not keep:
            return
        waiting = self._awaiting_outcome[index]
        if waiting is not None:
            # 이 스텝에 닫힌 줄이 그 결과의 주인이다 `[확실]`: 에피소드 하나가
            # 줄 하나와 결과 하나를 낸다. 붙이고 자리를 비운다 - 다음 에피소드의
            # 줄에 **지난 결과가 새지 않게** 한다.
            waiting.update(keep)
            self._awaiting_outcome[index] = None
            return
        # 결과가 줄보다 먼저 오는 순서(다른 호출자)도 그대로 받는다
        if self._open_row[index] is not None:
            self._open_row[index].update(keep)
        if self._seen[index] is not None:
            self._seen[index].update(keep)

    def _silent_row(self, index: int) -> dict | None:
        """경보가 한 번도 켜지지 않은 에피소드의 줄 (`alarmed: False`)."""
        seen = self._seen[int(index)]
        if seen is None:
            return None
        return {"detector": self.detector, "alarmed": False,
                "remaining_s": None, "direction_correct": False,
                "reported_side": 0.0, "false_alarm_side": None,
                "pre_launch": None, **seen}

    def alarmed_this_episode(self, env_id: int) -> bool:
        """**지금 돌고 있는** 에피소드에서 경보가 한 번이라도 켰나.

        경계를 지나면 다시 False다(새 에피소드는 아직 켠 적이 없다). 에피소드
        기록이 나온 **뒤**에 묻고 싶으면 `alarmed_in_closed_episode`를 쓴다 -
        그 시점에는 줄이 이미 닫혀 이 값이 False이기 때문이다.
        """
        return self._open_row[int(env_id)] is not None

    def alarmed_in_closed_episode(self, env_id: int) -> bool:
        """**방금 끝난** 에피소드가 경보를 켰나 (녹화 칸 판정용, D179).

        왜 따로 필요한가 `[확실]` (2026-10-22 결함): 줄은 "다음 스텝"이 아니라
        `f3_env.step()` 안에서 **같은 스텝에** 닫힌다(episode_records →
        `_reset_episode` → `_push_signal()`). 관문의 `on_step`은 그 뒤에 도므로
        `alarmed_this_episode`는 이미 False이고, 그것으로 칸을 정하면 공 없는
        에피소드가 늘 `alarmed: False`로 떨어져 **헛경보 장면이 영원히 비었다**.

        주의: `note_outcome`이 기다리는 줄의 자리를 비우므로 **결과를 합치기
        전에** 묻는다. 닫힌 줄이 없으면 False다(0으로 메우지 않는다).
        """
        row = self._awaiting_outcome[int(env_id)]
        return bool(row and row.get("alarmed"))

    def direction_correct_in_closed_episode(self, env_id: int) -> bool | None:
        """**방금 끝난** 에피소드의 방향이 맞았나 (녹화 새 칸 판정용, D219).

        경보가 없었으면 **`None`**이다 - 방향을 모르는 것이고 False로 적으면
        "틀렸다"고 꾸미는 셈이다(규칙 5). `alarmed_in_closed_episode`와 같은
        자리를 보므로 `note_outcome`보다 **먼저** 물어야 한다.
        """
        row = self._awaiting_outcome[int(env_id)]
        if not row or not row.get("alarmed"):
            return None
        return bool(row.get("direction_correct"))

    def close(self) -> None:
        try:
            self.process.stdin.write(TAG_QUIT)
            self.process.stdin.flush()
            self.process.wait(timeout=30)
        except Exception:                                   # noqa: BLE001
            self.process.kill()

    def report(self) -> dict:
        import numpy as np

        leads = self.signal_stats["leads_s"]
        episodes = max(1, int(self.signal_stats["episodes"]))
        stats = {
            "n_episode_resets": self.signal_stats["episodes"],
            "alarm_rate_per_episode": round(self.signal_stats["alarms"] / episodes, 4),
            "pre_launch_share": round(self.signal_stats["pre_launch_alarms"]
                                      / max(1, self.signal_stats["alarms"]), 4),
            "lead_median_s": (round(float(np.median(leads)), 4) if leads else None),
            "lead_fraction_ge_0p43": (round(float(np.mean(np.asarray(leads) >= 0.43)), 4)
                                      if leads else None),
            "n_leads": len(leads),
            "side_flips_mean": (round(float(np.mean(
                [r.get("side_flips", 0) for r in self.episode_rows])), 3)
                if self.episode_rows else None),
            "side_flips_share_positive": (round(float(np.mean(
                [1.0 if r.get("side_flips", 0) > 0 else 0.0
                 for r in self.episode_rows])), 4) if self.episode_rows else None),
            "note": "대리 분포의 재료와 **같은 축**이다 - 결과가 아니라 신호를 맞대 본다",
        }
        return {**self.worker_report, "counters": dict(self.counters),
                "signal_stats": stats, "n_episode_rows": len(self.episode_rows),
                "swap": self.report_swap(),
                "transport": "파이프 (프레임 → 경보·쪽)"}

    def report_swap(self) -> dict | None:
        """(c)2 바꿔치기 보고. 평소 경로에서는 `None`이다 (아무것도 안 바꿨다)."""
        swap = getattr(self, "swap", None)
        return None if swap is None else swap.report()
