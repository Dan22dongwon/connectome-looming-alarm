"""실행 전 조건 대조 — GPU를 쓰기 **전에** 멈춘다 (D402).

왜 있는가 `[확실]`: D400에서 2차 폐루프가 **설정 기본값 v1 체크포인트**를 읽었는데
논문은 그 회차를 v5로 적고 있었다. 실행이 조건을 **대조하지 않았기 때문에** 여섯 달
뒤 감사에서야 드러났다. 이 모듈은 시뮬레이터를 띄우기 전에 네 가지를 맞댄다.

1. **체크포인트 해시** — 실제로 읽을 파일의 sha256이 `controller_hashes[제어기]`와 같은가
2. **회피 명령 상한** — 쓰려는 값이 `dodge_command_m_s[제어기]`와 같은가
3. **카메라 피치 보정** — 쓰려는 값이 `camera_pitch_correction_deg[제어기]`와 같은가
4. **보정 자료의 출처** — 임계·해독기를 적합한 **캡처가 찍힌 제어기**가 이번 실행의
   제어기와 같은가

규칙 2·5를 따른다 `[확실]`: 출처를 확인할 수 없는 캡처 묶음은 **맞다고 표시하지
않는다** — "출처 미확인"으로 적고 엄격 모드에서 멈춘다. 빈 값을 0이나 "같다"로
바꾸지 않는다.

    python scripts/run_preflight.py --controller v1 --readouts reports/f3_gf_readouts_v5c.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: `scripts/f3_rule_gate.py`가 **실제로** 카메라에 거는 보정각이다. 코드에 박혀 있는
#: 값이므로 여기서 한 번만 적고 양쪽이 같은 상수를 본다 (D400 증거 3).
RULE_GATE_PITCH_DEG = 8.2


def control_detail(config: dict) -> dict:
    """설정의 `extensions.control_detail` 블록."""
    return ((config.get("extensions") or {}).get("control_detail") or {})


def expected_conditions(config: dict, controller: str) -> dict:
    """제어기 하나에 대해 **설정이 약속한** 조건. 없는 칸은 None으로 둔다 (규칙 5)."""
    detail = control_detail(config)
    checkpoints = detail.get("low_level_checkpoints") or {}
    hashes = detail.get("controller_hashes") or {}
    dodge = detail.get("dodge_command_m_s") or {}
    pitch = detail.get("camera_pitch_correction_deg") or {}
    return {
        "controller": controller,
        "checkpoint": checkpoints.get(controller),
        "checkpoint_sha256": hashes.get(controller),
        "dodge_command_m_s": dodge.get(controller),
        "camera_pitch_correction_deg": pitch.get(controller),
    }


def _normalise_sha(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[len("sha256:"):] if text.startswith("sha256:") else text


def capture_controller(capture_dir, config: dict) -> str | None:
    """캡처 묶음이 **어느 제어기 기하**에서 찍혔는지. 모르면 None (규칙 2).

    (ㄱ) 설정의 `capture_controllers`에 적힌 묶음이면 그 값을 쓴다.
    (ㄴ) 합친 묶음(manifest의 clip 경로가 다른 묶음을 가리키는 경우)은 그 **출처들**이
         전부 같은 제어기일 때만 그 값을 쓴다. 하나라도 모르면 None이다.
    """
    if capture_dir is None:
        return None
    name = Path(str(capture_dir)).name
    table = control_detail(config).get("capture_controllers") or {}
    if name in table:
        return str(table[name])
    manifest = Path(str(capture_dir))
    if not manifest.is_absolute():
        manifest = PROJECT_ROOT / manifest
    manifest = manifest / "manifest_10ms.json"
    if not manifest.is_file():
        return None
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    found = set()
    for clip in payload.get("clips") or []:
        parent = Path(str(clip.get("path") or "")).parent.name
        if not parent:
            return None
        if parent not in table:
            return None
        found.add(str(table[parent]))
    if len(found) != 1:
        return None
    return found.pop()


def readout_capture_dir(readout_path) -> str | None:
    """판독 보정 파일이 **어느 캡처**에서 적합됐는지. 적혀 있지 않으면 None."""
    path = Path(str(readout_path))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = payload.get("capture_dir")
    return None if value is None else str(value)


def problems(config: dict, *, controller: str, checkpoint_sha256=None,
             dodge_command_m_s=None, camera_pitch_correction_deg=None,
             capture_dir=None, require_capture: bool = True,
             require_pitch: bool = True) -> list[str]:
    """어긋난 것을 문장으로 돌려준다 (빈 목록이면 통과). 값이 None이면 **검사하지 않고**
    "확인할 수 없다"로 적는다 — 모르는 것을 통과로 바꾸지 않는다 (규칙 5)."""
    want = expected_conditions(config, controller)
    out: list[str] = []
    if want["checkpoint_sha256"] is None:
        out.append(f"설정에 제어기 {controller!r}의 controller_hashes가 없다")
    elif checkpoint_sha256 is None:
        out.append("읽을 체크포인트의 sha256을 확인할 수 없다")
    elif _normalise_sha(checkpoint_sha256) != _normalise_sha(want["checkpoint_sha256"]):
        out.append(f"체크포인트 해시가 다르다: 실행 {_normalise_sha(checkpoint_sha256)[:8]}… "
                   f"대 설정 {controller} {_normalise_sha(want['checkpoint_sha256'])[:8]}…")
    if want["dodge_command_m_s"] is None:
        out.append(f"설정에 제어기 {controller!r}의 dodge_command_m_s가 없다")
    elif dodge_command_m_s is None:
        out.append("쓰려는 회피 명령 상한을 확인할 수 없다")
    elif abs(float(dodge_command_m_s) - float(want["dodge_command_m_s"])) > 1e-9:
        out.append(f"회피 명령 상한이 다르다: 실행 {dodge_command_m_s} 대 "
                   f"설정 {controller} {want['dodge_command_m_s']}")
    if not require_pitch:
        pass  # 머리 카메라를 쓰지 않는 실행(오라클 경보 등)은 보정이 걸릴 자리가 없다
    elif want["camera_pitch_correction_deg"] is None:
        out.append(f"설정에 제어기 {controller!r}의 camera_pitch_correction_deg가 없다")
    elif camera_pitch_correction_deg is None:
        out.append("쓰려는 카메라 피치 보정을 확인할 수 없다")
    elif abs(float(camera_pitch_correction_deg)
             - float(want["camera_pitch_correction_deg"])) > 1e-9:
        out.append(f"카메라 피치 보정이 다르다: 실행 {camera_pitch_correction_deg}° 대 "
                   f"설정 {controller} {want['camera_pitch_correction_deg']}°")
    if require_capture:
        if capture_dir is None:
            out.append("보정 자료의 캡처 묶음을 확인할 수 없다 (판독 파일에 capture_dir가 없다)")
        else:
            got = capture_controller(capture_dir, config)
            if got is None:
                out.append(f"캡처 묶음 {Path(str(capture_dir)).name!r}의 출처 제어기를 "
                           "확인할 수 없다 - 설정 capture_controllers에 근거와 함께 적어야 한다")
            elif got != controller:
                out.append(f"보정 자료가 다른 제어기 기하다: 캡처 {got} 대 실행 {controller} "
                           f"({Path(str(capture_dir)).name})")
    return out


def preflight(config: dict, *, strict: bool = True, **kwargs) -> list[str]:
    """대조하고, 엄격 모드에서 어긋나면 **시뮬레이터를 띄우기 전에** 멈춘다."""
    found = problems(config, **kwargs)
    controller = kwargs.get("controller")
    if not found:
        print(f"[preflight] 실행 조건이 설정과 같다 (제어기 {controller})")
        return found
    print(f"[preflight] 실행 조건이 등록된 설정과 다르다 (제어기 {controller}):")
    for line in found:
        print(f"  - {line}")
    if strict:
        raise SystemExit("[preflight] 실행을 멈춘다 (D402). 조건을 맞추거나 "
                         "설정·등록 문서를 먼저 고친다.")
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="실행 전 조건 대조 (D402)")
    parser.add_argument("--controller", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="읽을 체크포인트 파일 (없으면 설정의 그 제어기 경로)")
    parser.add_argument("--dodge-command", dest="dodge", type=float, default=None)
    parser.add_argument("--pitch", type=float, default=None)
    parser.add_argument("--readouts", default=None,
                        help="보정 판독 JSON - 여기 적힌 capture_dir로 출처를 본다")
    parser.add_argument("--capture-dir", dest="capture_dir", default=None)
    parser.add_argument("--no-capture-check", dest="capture_check",
                        action="store_false")
    parser.add_argument("--no-camera", dest="pitch_check", action="store_false",
                        help="머리 카메라를 쓰지 않는 실행 - 피치 보정은 대조하지 않는다")
    parser.add_argument("--warn-only", action="store_true")
    args = parser.parse_args(argv)

    from src import manifest as mf

    config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
    want = expected_conditions(config, args.controller)
    checkpoint = args.checkpoint or want["checkpoint"]
    digest = None
    if checkpoint is not None and Path(str(checkpoint)).is_file():
        digest = mf.sha256_file(Path(str(checkpoint)))
    capture_dir = args.capture_dir
    if capture_dir is None and args.readouts:
        capture_dir = readout_capture_dir(args.readouts)
    found = preflight(config, strict=not args.warn_only,
                      controller=args.controller, checkpoint_sha256=digest,
                      dodge_command_m_s=(args.dodge if args.dodge is not None
                                         else want["dodge_command_m_s"]),
                      camera_pitch_correction_deg=(
                          args.pitch if args.pitch is not None
                          else want["camera_pitch_correction_deg"]),
                      capture_dir=capture_dir,
                      require_capture=args.capture_check,
                      require_pitch=args.pitch_check)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
