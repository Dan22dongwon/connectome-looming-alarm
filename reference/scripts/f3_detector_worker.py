"""감지기를 **별 프로세스**로 돌린다 (폐루프의 전제, D172).

왜 프로세스를 나누는가 `[확실]`: Isaac 해석기(`isaac_env`)에는 **pandas도 brian2도
없다**(확인: pandas MISSING · brian2 MISSING · cv2 OK). 회로는 연결체 표(parquet →
pandas)와 Brian2가 필요하므로 **이 저장소의 `.venv`에서만** 돌 수 있다. Isaac 쪽에
그 둘을 설치하면 학습이 의존하는 환경을 흔들게 되므로(넘파이 충돌 위험) 대신
**프레임을 파이프로 넘기고 (경보, 쪽)을 받아 온다**.

주고받는 것 (리틀엔디언 고정 길이):

    악수   Isaac → 작업자 : JSON 한 줄 (n_envs · rows · cols · detector · fps · seed …)
           작업자 → Isaac : JSON 한 줄 (판독·임계·확정 규칙 진단)
    매 스텝 Isaac → 작업자 : b"F" + 되돌림 마스크(uint8 × n_envs)
                              + 회색 프레임(uint8 × n_envs·rows·cols)
           작업자 → Isaac : float32 × n_envs **8블록** (`cl.WIRE_BLOCKS`) - 경보 ·
                              쪽 · 판독 점수 · 검출 여부 · 덩어리 방위(도) ·
                              각크기(도) · 좌 세포 · 우 세포.
                              뒤 여섯 블록은 **녹화 겹쳐 그리기용 진단값**이고 정책은
                              앞 두 블록만 본다(D176). 블록 순서는 양쪽 끝이
                              `cl.WIRE_BLOCKS` 하나만 본다 (D219).
    끝    Isaac → 작업자 : b"Q"

프레임은 **이미 폐루프 크롭**(`crop_for_closed_loop`)된 회색 영상이다. 한 스텝에
32환경 × 55 × 160 = 281 KB로, 파이프 비용은 회로 비용(환경당 4.9 ms)에 비해 작다.

    .venv/bin/python scripts/f3_detector_worker.py        # Isaac 쪽이 띄운다
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TAG_FRAME = b"F"
TAG_QUIT = b"Q"


def read_exactly(stream, size: int) -> bytes:
    """`size` 바이트를 다 읽는다 (파이프는 쪼개서 준다)."""
    chunks, remaining = [], int(size)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("파이프가 끊겼다")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def decoders_for(detector: str, setup: dict) -> tuple:
    """(경보 해독기, 방향 해독기, 보정값). D200 판독은 **다른 파일**에서 온다.

    등록된 다섯의 출처는 바뀌지 않는다 `[확실]` - 주 결과가 그 값에 걸려 있다.
    """
    from scripts import f3_closed_loop as cl

    if detector not in cl.DETECTORS:
        path = Path(setup.get("readout_report") or cl.SPECIFICITY_REPORT)
        row = json.loads(path.read_text(encoding="utf-8"))["readouts"].get(detector)
        if row is None:
            raise SystemExit(f"{detector}의 줄이 없다: {path}")
        if row.get("alarm") is None and detector not in cl.NO_CIRCUIT_READOUTS:
            raise SystemExit(f"{detector}의 경보 해독기가 없다: {path}")
        calibration = cl.alarm_threshold(detector, readout_report=path)
        #: ⑧(P0-2)은 해독기 없이 **보정 임계**로 돈다 - 그때 `alarm`은 `None`이고
        #: 점수가 곧 그 감지기의 원값이다(`ClosedLoopSignal.__call__`). 어느 판독인지
        #: 보고서에 그대로 적힌다 - 조용히 섞이지 않는다 `[확실]`.
        return row.get("alarm"), row.get("direction"), calibration
    alarm_models = json.loads(Path(setup["alarm_decoders"]).read_text(encoding="utf-8")
                              )["models"] if setup.get("alarm_decoders") else {}
    direction_models = json.loads(Path(setup["decoders"]).read_text(encoding="utf-8")
                                  )["models"] if setup.get("decoders") else {}
    calibration = cl.alarm_threshold(detector, timing_path=setup.get("timing"))
    alarm_model = (alarm_models.get(detector)
                   if calibration["reading"] == "해독기 확률" else None)
    # ⑦은 ④와 같은 덩어리 방위 판독을 쓴다 (D163)
    direction_key = "engineered" if detector == "ttc_integrator" else detector
    return alarm_model, direction_models.get(direction_key), calibration


def _needs_context(detector: str) -> bool:
    """이 판독이 연결체 그래프를 읽어야 하나."""
    from scripts import f3_closed_loop as cl

    return (detector in cl.CIRCUIT_DETECTORS or detector == "ttc_integrator"
            or (detector not in cl.DETECTORS
                and detector not in cl.NO_CIRCUIT_READOUTS))


def _build_one(detector: str, setup: dict, frames_holder: dict, camera, n_envs: int,
               context_cache: dict):
    """판독 하나를 세운다. 프레임은 **건네받은 홀더**에서 읽는다 (공유)."""
    from scripts import f3_closed_loop as cl
    from src.eval.compare import load_context

    context = None
    if _needs_context(detector):
        if "context" not in context_cache:
            context_cache["context"] = load_context(
                "dev", pilot_config=setup.get("pilot_config"))
        context = context_cache["context"]
    alarm_model, direction_model, calibration = decoders_for(detector, setup)
    signal = cl.ClosedLoopSignal(
        detector, lambda: frames_holder["frames"], n_envs=n_envs, camera=camera,
        context=context, alarm_model=alarm_model,
        direction_model=direction_model,
        threshold=calibration["threshold"], seed=int(setup.get("seed", 20271101)))
    report = signal.report()
    report["calibration"] = calibration
    report["graph_version"] = (context.graph_version if context is not None else None)
    report["graph_hash"] = (context.pilot["graph_hash"] if context is not None else None)
    return signal, report


def build_signal(setup: dict):
    """악수 정보로 `ClosedLoopSignal`(또는 P0-5 교차 팔)을 세운다."""
    from src.encoder import features as fe

    from scripts import f3_cross_signal as cx

    detector = str(setup["detector"])
    n_envs = int(setup["n_envs"])
    fps = float(setup.get("fps", 50.0))
    camera = fe.CameraIntrinsics(width=int(setup.get("width", 160)),
                                 height=int(setup["rows"]), fx=120.0, fy=120.0,
                                 cx=79.5, cy=59.5, fps=fps)
    frames_holder: dict = {"frames": None}
    context_cache: dict = {}
    if cx.is_cross(detector):
        #: P0-5 (D399): 두 판독을 **같은 홀더**에서 돌린다 - 같은 스텝, 같은 프레임.
        #: 지난 실행의 경보 시각을 재생하지 않는다.
        alarm_name, direction_name = cx.sources(detector)
        alarm_signal, alarm_report = _build_one(
            alarm_name, setup, frames_holder, camera, n_envs, context_cache)
        direction_signal, direction_report = _build_one(
            direction_name, setup, frames_holder, camera, n_envs, context_cache)
        signal = cx.CrossSignal(detector, alarm_signal, direction_signal,
                                n_envs=n_envs)
        report = signal.report()
        report["alarm_source"] = alarm_report
        report["direction_source"] = direction_report
        #: 이 팔의 "보정"은 **경보 쪽**의 것이다 - 실행 보고서에 그대로 적힌다
        report["calibration"] = alarm_report["calibration"]
        report["graph_version"] = (alarm_report.get("graph_version")
                                   or direction_report.get("graph_version"))
        report["graph_hash"] = (alarm_report.get("graph_hash")
                                or direction_report.get("graph_hash"))
        report["process"] = ("별 프로세스 (.venv) - 교차 팔은 판독 둘을 한 프로세스에서 "
                             "함께 돌린다")
        return signal, frames_holder, report
    signal, report = _build_one(detector, setup, frames_holder, camera, n_envs,
                                context_cache)
    report["process"] = "별 프로세스 (.venv) - Isaac 쪽에는 pandas·brian2가 없다"
    return signal, frames_holder, report


def main(argv=None) -> int:
    import numpy as np

    from scripts import f3_closed_loop as cl

    #: 전선 블록 순서 - **Isaac 쪽과 같은 목록**을 본다 (D219)
    cl_wire = cl.WIRE_BLOCKS
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    setup = json.loads(stdin.readline().decode("utf-8"))
    n_envs = int(setup["n_envs"])
    rows, cols = int(setup["rows"]), int(setup["cols"])
    signal, holder, report = build_signal(setup)
    stdout.write((json.dumps(report, ensure_ascii=False, default=str) + "\n").encode())
    stdout.flush()

    frame_bytes = n_envs * rows * cols
    episode = 0
    while True:
        tag = stdin.read(1)
        if not tag or tag == TAG_QUIT:
            break
        if tag != TAG_FRAME:
            raise SystemExit(f"모르는 표: {tag!r}")
        resets = np.frombuffer(read_exactly(stdin, n_envs), dtype=np.uint8)
        frames = np.frombuffer(read_exactly(stdin, frame_bytes), dtype=np.uint8)
        frames = frames.reshape(n_envs, rows, cols)
        if resets.any():
            episode += 1
            signal.reset_envs(np.nonzero(resets)[0].tolist(), episode=episode)
        holder["frames"] = frames
        alarm, direction = signal(_FakeEnv(n_envs), 0)
        diagnostics = getattr(signal, "last_diagnostics", {}) or {}

        def _block(name, default=0.0):
            values = diagnostics.get(name) or []
            out = []
            for index in range(n_envs):
                value = values[index] if index < len(values) else None
                out.append(default if value is None else float(value))
            return np.asarray(out, dtype=np.float32)

        #: 블록 순서는 `cl.WIRE_BLOCKS` **하나만** 본다 (D219: 2블록 늘렸다)
        pieces = {
            "alarm": np.asarray(alarm.values, dtype=np.float32),
            "side": np.asarray([row[1] for row in direction.values],
                               dtype=np.float32),
            "score": _block("score"),
            "detected": np.asarray([1.0 if v else 0.0
                                    for v in (diagnostics.get("detected")
                                              or [False] * n_envs)],
                                   dtype=np.float32),
            "azimuth_deg": _block("azimuth_deg", float("nan")),
            "size_deg": _block("size_deg", float("nan")),
            # 좌·우 판독 세포의 누적 최댓값 - 2세포 판독이 아니면 NaN이다
            "cell_left": _block("cell_left", float("nan")),
            "cell_right": _block("cell_right", float("nan")),
        }
        payload = b"".join(pieces[name].tobytes() for name in cl_wire)
        stdout.write(payload)
        stdout.flush()
    final = signal.report()
    sys.stderr.write(json.dumps({"stage": "f3_detector_worker", "final": final},
                                ensure_ascii=False, default=str) + "\n")
    return 0


class _FakeTensor:
    """`signal_fn` 규약이 쓰는 최소 텐서 (작업자에는 torch가 없다)."""

    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        if isinstance(index, tuple):
            row, column = index
            return self.values[row][column]
        return self.values[index]

    def __setitem__(self, index, value):
        if isinstance(index, tuple):
            row, column = index
            self.values[row][column] = value
        else:
            self.values[index] = value


class _FakeTorch:
    @staticmethod
    def zeros(shape, device=None):
        if isinstance(shape, tuple):
            return _FakeTensor([[0.0] * shape[1] for _ in range(shape[0])])
        return _FakeTensor([0.0] * shape)


class _FakeEnv:
    """감지기는 환경에서 `num_envs`·`device`·`_torch`만 쓴다 (관측은 프레임이다)."""

    def __init__(self, n_envs: int):
        self._torch = _FakeTorch()
        self.num_envs = int(n_envs)
        self.device = "cpu"


if __name__ == "__main__":
    raise SystemExit(main())
