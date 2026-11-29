r"""관절 한계의 **원본 값**과 자르기 경계 (D418 §1). USD를 읽고 GPU는 쓰지 않는다.

왜 다시 쓰는가 `[확실]`: D416에서 자르기 경계를 D410 감사 기록의 **소수 다섯 자리**
값에서 가져왔다. 그 값이 자산의 참값보다 바깥인 관절이 둘 있어 자르기 뒤 목표
초과량이 **2.03×10⁻⁶ rad** 남았고, 등록 관문 G1(문턱 정확히 0)이 깨졌다 (D417 ㄹ).

원인은 자리까지 맞춰 확인했다 `[확실]`:

| 관절 | USD(도) | rad float64 | **rad float32** | 등록했던 값 | 차 | 실측 잔차 |
|---|---|---|---|---|---|---|
| `*_zero_joint` 상한 | 29.999954223632812 | 0.52359797664997187 | 0.52359795570373535 | 0.5236 | +2.027e-06 | 2.030e-06 |
| `*_four/six_joint` 상한 | 105.42423248291016 | 1.8399999682147388 | 1.8399999141693115 | 1.84 | +1.192e-07 | 1.200e-07 |

자산의 도 값 자체가 29.999954°다 - 30°가 아니다. 그래서 "30도니까 0.5236"으로
둥글리면 바깥으로 나간다.

고치는 법 `[확실]`: 경계를 **USD의 도 값 → 라디안 → float32**로 옮기고, 거기서
`math.nextafter`로 **한 눈금 안쪽**을 잡는다. 안쪽으로 한 눈금 당기면 시뮬레이터의
내부 변환이 1 ulp 달라도 자르기가 한계 밖으로 나가지 않는다. 당기는 양은
약 6×10⁻⁸ rad(3.4×10⁻⁶ 도)이고 토크로는 40 × 6e-08 = **2×10⁻⁶ N·m**이다.

그래도 **등록 숫자만 믿지 않는다** `[확실]`: 학습·평가 스크립트가 실행 시
`robot.data.joint_pos_limits`와 **정확히** 맞대어 등록값이 한계 밖이면 멈춘다
(`clip_problems_against_sim`). 둥근 값을 적는 실수를 코드가 막는다.

**D417의 판정은 바꾸지 않는다** - 이 고침은 다음 실행에만 쓴다.

쓰는 법:

    env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python \
        scripts/f4_joint_limits.py --write      # USD에서 뽑는다 (GPU 없다)
    env -u PYTHONPATH .venv/bin/python scripts/f4_joint_limits.py   # 읽기만
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_joint_limits.json"
USD = PROJECT_ROOT / "data" / "raw" / "isaac" / "g1" / "Robots" / "Unitree" / \
    "G1" / "g1.usd"
#: `[확실]` 손 관절 이름 조각. 자르기는 이 14개만 받는다 (D416 §2).
HAND_KEYS = ("_zero_", "_one_", "_two_", "_three_", "_four_", "_five_", "_six_")


def to_float32(x: float) -> float:
    """float64 → float32로 내린 뒤 다시 float64로 본 값. 시뮬레이터가 보는 값이다."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def next_float32(x: float, *, up: bool) -> float:
    """float32 **한 눈금** 다음 값.

    왜 손으로 세는가 `[확실]`: `math.nextafter`는 **float64** 눈금으로 움직이므로
    float32로 되내리면 같은 값으로 돌아온다 - D418에서 실제로 그렇게 아무 일도
    일어나지 않았다. 그래서 비트 무늬를 직접 한 칸 옮긴다.
    """
    f = to_float32(x)
    if math.isnan(f):
        return f
    if math.isinf(f):
        return f
    bits = struct.unpack("<I", struct.pack("<f", f))[0]
    negative = bool(bits >> 31)
    if f == 0.0:
        # ±0에서는 부호 비트를 세우고 가장 작은 정규화 아래 값으로 간다
        bits = 1 if up else (1 << 31) | 1
    elif up != negative:
        bits += 1                    # 크기를 키운다 (양수는 위로, 음수는 아래로)
    else:
        bits -= 1                    # 크기를 줄인다
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def inward(lower: float, upper: float, *, steps: int = 1) -> tuple[float, float]:
    """한계를 **안쪽으로** `steps` 눈금 당긴다 (float32 눈금).

    왜 안쪽인가 `[확실]`: 자르기 경계가 한계보다 **바깥**이면 자른 뒤에도 초과량이
    남는다 (D417 ㄹ). 안쪽이면, 시뮬레이터의 내부 변환이 1 ulp 달라도 남지 않는다.
    당기는 양은 1.84 rad 근처에서 약 1.2×10⁻⁷ rad이고 토크로는 5×10⁻⁶ N·m다.
    """
    lo, hi = to_float32(lower), to_float32(upper)
    if lo > hi:
        raise ValueError(f"한계가 뒤집혔다: ({lower}, {upper})")
    for _ in range(int(steps)):
        # **0은 당기지 않는다** `[확실]`: ① 0.0은 변환 오차가 없으니 지킬 것이
        # 없고 ② `left/right_{four,six}_joint`의 **기본각이 정확히 0**이라
        # 당기면 기본 자세가 자르기 범위 밖으로 나간다 (D412 자산 감사).
        nlo = lo if lo == 0.0 else next_float32(lo, up=True)
        nhi = hi if hi == 0.0 else next_float32(hi, up=False)
        if nlo > nhi:                      # 범위가 눈금보다 좁으면 그만둔다
            break
        lo, hi = nlo, nhi
    return lo, hi


def excess(target: float, lower: float, upper: float) -> float:
    """목표각이 [lower, upper] 밖으로 나간 양. 안이면 0.0."""
    t = float(target)
    if t < lower:
        return lower - t
    if t > upper:
        return t - upper
    return 0.0


def is_hand(name: str) -> bool:
    return any(k in name for k in HAND_KEYS)


# --------------------------------------------------------------------------- #
# USD에서 뽑기 (pxr은 Isaac 환경에만 있다. GPU는 쓰지 않는다)
# --------------------------------------------------------------------------- #

def read_usd(path: Path = USD) -> list[dict[str, Any]]:
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    rows = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        lo_deg = float(joint.GetLowerLimitAttr().Get())
        hi_deg = float(joint.GetUpperLimitAttr().Get())
        lo64, hi64 = math.radians(lo_deg), math.radians(hi_deg)
        lo32, hi32 = to_float32(lo64), to_float32(hi64)
        clip_lo, clip_hi = inward(lo64, hi64)
        rows.append({
            "name": prim.GetName(),
            "usd_lower_deg": lo_deg, "usd_upper_deg": hi_deg,
            "lower_rad_f64": lo64, "upper_rad_f64": hi64,
            "lower_rad_f32": lo32, "upper_rad_f32": hi32,
            "clip_lower_rad": clip_lo, "clip_upper_rad": clip_hi,
            "is_hand": is_hand(prim.GetName()),
        })
    rows.sort(key=lambda r: r["name"])
    return rows


# --------------------------------------------------------------------------- #
# 자르기 경계와 그 검사
# --------------------------------------------------------------------------- #

def hand_clip_cfg(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    """손 14개의 자르기 경계. 값은 **float32 한 눈금 안쪽**이고, 0은 그대로 둔다."""
    out = {}
    for row in rows:
        if not row["is_hand"]:
            continue
        out[row["name"]] = [row["clip_lower_rad"], row["clip_upper_rad"]]
    return out


def rounded_bound_problems(clip_cfg: Mapping[str, Sequence[float]],
                           rows: Sequence[Mapping[str, Any]],
                           *, decimals: int = 5) -> list[str]:
    """경계가 **둥근 값**이거나 한계 밖이면 잡는다 - D416의 잘못을 코드가 막는다."""
    by_name = {r["name"]: r for r in rows}
    problems: list[str] = []
    for name, (low, high) in clip_cfg.items():
        row = by_name.get(name)
        if row is None:
            problems.append(f"{name}: USD에 없는 관절이다")
            continue
        if float(low) < row["lower_rad_f32"] or float(high) > row["upper_rad_f32"]:
            problems.append(
                f"{name}: 경계 ({low}, {high})가 시뮬레이터 한계 "
                f"({row['lower_rad_f32']}, {row['upper_rad_f32']}) **밖**이다 - "
                f"자른 뒤에도 초과량이 남는다 (D417 ㄹ)")
        for side, value in (("하한", low), ("상한", high)):
            if value != 0.0 and round(float(value), decimals) == float(value):
                problems.append(
                    f"{name} {side}: {value}가 소수 {decimals}자리로 딱 끊긴다 - "
                    f"둥근 값을 쓴 것이 아닌지 확인한다 (D416의 잘못)")
    return problems


def clip_problems_against_sim(clip_cfg: Mapping[str, Sequence[float]],
                              sim_lower: Mapping[str, float],
                              sim_upper: Mapping[str, float]) -> list[str]:
    """**실행 시** 시뮬레이터 값과 맞댄다. 밖이면 학습·평가에 들어가지 않는다."""
    problems: list[str] = []
    for name, (low, high) in clip_cfg.items():
        if name not in sim_lower or name not in sim_upper:
            problems.append(f"{name}: 시뮬레이터에 없는 관절이다")
            continue
        lo, hi = float(sim_lower[name]), float(sim_upper[name])
        if float(low) < lo:
            problems.append(
                f"{name}: 자르기 하한 {low!r}이 시뮬레이터 하한 {lo!r}보다 "
                f"{lo - float(low):.3e} rad 낮다")
        if float(high) > hi:
            problems.append(
                f"{name}: 자르기 상한 {high!r}이 시뮬레이터 상한 {hi!r}보다 "
                f"{float(high) - hi:.3e} rad 높다")
    return problems


def residual_excess(clip_cfg: Mapping[str, Sequence[float]],
                    rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """경계로 자른 **뒤** 남는 초과량. 고친 경계에서는 전부 0이어야 한다.

    경계를 **float32로 내려** 센다 `[확실]`: `_clip`은 float32 텐서이므로
    시뮬레이터가 실제로 들고 있는 값은 `to_float32(등록값)`이다. float64로 세면
    D417의 실측(1.200e-07)을 1.4배 어긋나게 예측한다 - 이 자리를 맞춰야 원인이
    확정된다.
    """
    by_name = {r["name"]: r for r in rows}
    out = {}
    for name, (low, high) in clip_cfg.items():
        row = by_name[name]
        lo32, hi32 = to_float32(low), to_float32(high)
        out[name] = max(
            excess(lo32, row["lower_rad_f32"], row["upper_rad_f32"]),
            excess(hi32, row["lower_rad_f32"], row["upper_rad_f32"]))
    return out


#: `[확실]` D416이 등록했던 (둥근) 경계. 비교를 위해 남긴다 - D417의 판정은
#: 이 값으로 내려졌고 **바꾸지 않는다**.
D416_CLIP_CFG: dict[str, list[float]] = {
    "left_five_joint": [-1.84, 0.3], "left_six_joint": [-1.84, 0.0],
    "left_three_joint": [-1.84, 0.3], "left_four_joint": [-1.84, 0.0],
    "left_zero_joint": [-0.5236, 0.5236], "left_one_joint": [-1.0, 1.2],
    "left_two_joint": [0.0, 1.84], "right_five_joint": [-0.3, 1.84],
    "right_six_joint": [0.0, 1.84], "right_three_joint": [-0.3, 1.84],
    "right_four_joint": [0.0, 1.84], "right_zero_joint": [-0.5236, 0.5236],
    "right_one_joint": [-1.2, 1.0], "right_two_joint": [-1.84, 0.0],
}


def build(rows: Sequence[Mapping[str, Any]]) -> dict:
    clip = hand_clip_cfg(rows)
    old_residual = residual_excess(D416_CLIP_CFG, rows)
    new_residual = residual_excess(clip, rows)
    return {
        "stage": "f4_joint_limits",
        "registered": "D418 §1 (정밀도 고침 - 다음 실행에만 쓴다)",
        "source": str(USD.relative_to(PROJECT_ROOT)),
        "rule": ("USD의 도 값 → 라디안 → float32 → `nextafter`로 한 눈금 **안쪽**. "
                 "실행 시 `robot.data.joint_pos_limits`와 정확히 맞댄다"),
        "n_joints": len(rows),
        "joints": [dict(r) for r in rows],
        "hand_clip_cfg": clip,
        "d416_clip_cfg": {k: list(v) for k, v in D416_CLIP_CFG.items()},
        "d416_residual_excess_rad": old_residual,
        "d416_residual_max_rad": max(old_residual.values()),
        "fixed_residual_excess_rad": new_residual,
        "fixed_residual_max_rad": max(new_residual.values()),
        "rounded_bound_problems": rounded_bound_problems(clip, rows),
        "d416_rounded_bound_problems": rounded_bound_problems(D416_CLIP_CFG, rows),
        "inward_step_rad": {
            name: round(abs(clip[name][1] - next(
                r["upper_rad_f32"] for r in rows if r["name"] == name)), 12)
            for name in clip},
        "d417_untouched": ("[확실] D417의 판정은 둥근 경계로 내렸고 **바꾸지 않는다**. "
                           "이 고침은 다음 실행에만 쓴다"),
        "note": ("[확실] USD를 읽기만 했다 - 시뮬레이터를 띄우지 않았고 GPU를 "
                 "쓰지 않았다. 상류 자산은 고치지 않았다"),
    }


def load(path: Path = OUT) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true",
                        help="USD에서 다시 뽑아 적는다 (Isaac 환경 python 필요)")
    args = parser.parse_args(argv)
    if args.write:
        payload = build(read_usd())
    else:
        if not OUT.is_file():
            raise SystemExit(f"아직 뽑지 않았다 - `--write`로 먼저 뽑는다: {OUT}")
        payload = load()

    print(f"관절 {payload['n_joints']}개 · 출처 {payload['source']}")
    print(f"규칙: {payload['rule']}")
    print(f"\n{'관절':20} {'시뮬레이터 상한(f32)':>24} {'D416 경계':>12} "
          f"{'고친 경계':>24} {'D416 잔차':>12}")
    for name in sorted(payload["hand_clip_cfg"]):
        row = next(r for r in payload["joints"] if r["name"] == name)
        old = payload["d416_clip_cfg"][name][1]
        new = payload["hand_clip_cfg"][name][1]
        res = payload["d416_residual_excess_rad"][name]
        print(f"{name:20} {row['upper_rad_f32']:24.17g} {old:12} "
              f"{new:24.17g} {res:12.3e}")
    print(f"\nD416 잔차 최대 {payload['d416_residual_max_rad']:.3e} rad "
          f"→ 고친 뒤 {payload['fixed_residual_max_rad']:.3e} rad")
    print(f"D416 경계의 흠 {len(payload['d416_rounded_bound_problems'])}건 · "
          f"고친 경계의 흠 {len(payload['rounded_bound_problems'])}건")
    for line in payload["d416_rounded_bound_problems"][:4]:
        print(f"  - {line}")
    if payload["rounded_bound_problems"]:
        print("고친 경계에 아직 흠이 있다:")
        for line in payload["rounded_bound_problems"]:
            print(f"  - {line}")
        return 1
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
