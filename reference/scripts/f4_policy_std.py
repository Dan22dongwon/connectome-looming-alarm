"""체크포인트에서 **관절별 행동 표준편차**를 꺼낸다 (D414 §1·§3, 분석 전용).

왜 필요한가 `[확실]`: A1이 손 관절 목표를 범위 안으로 밀어 넣는 힘은 정책 평균이
아니라 **탐색 잡음의 크기**가 정한다. 벽에 평균을 두면 잡음의 절반이 벽을 넘으므로
기대 벌점은 σ에 비례한다. RSL-RL의 `ActorCritic`은 이 σ를 상태와 무관한
`distribution.std_param`(37칸) 하나로 들고 있어 체크포인트만으로 읽을 수 있다.

GPU도 시뮬레이터도 쓰지 않는다 `[확실]` - `torch.load(map_location="cpu")`뿐이다.
torch는 `.venv`에 없으므로 Isaac 환경으로 돌린다:

    env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/f4_policy_std.py --write

관절 이름은 `reports/f4_safety_audit_P0_val20261119.json`의 `setup.joints`에서
가져온다 - 자산 순서(= 행동 순서)가 거기 색인과 함께 적혀 있다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f4" / "f4_policy_std.json"
JOINT_SOURCE = REPORTS / "f4_safety_audit_P0_val20261119.json"

#: `[확실]` 읽을 정책들. 값은 (실행 이름, 체크포인트 파일)이다.
POLICIES: dict[str, tuple[str, str]] = {
    "v5": ("f1_v5_seed20250615", "model_4999.pt"),
    "P0": ("f4_pilot2_P0_seed20271101", "model_5998.pt"),
    "P1": ("f4_pilot2_P1_seed20271101", "model_5998.pt"),
    "P2": ("f4_pilot2_P2_seed20271101", "model_5998.pt"),
    "P3": ("f4_pilot2_P3_seed20271101", "model_5998.pt"),
    "P4": ("f4_pilot2_P4_seed20271101", "model_5998.pt"),
    "P5": ("f4_pilot2_P5_seed20271101", "model_5998.pt"),
    #: D416 파일럿 3차 1단계
    "R0": ("f4_pilot3_R0_seed20271101", "model_5998.pt"),
    "R1": ("f4_pilot3_R1_seed20271101", "model_5998.pt"),
}

#: `[확실]` 묶음은 자산의 구동기 묶음이 아니라 **보고용 묶음**이다. 발목만 따로
#: 보는 까닭: A1이 손과 발목 두 묶음에서만 σ를 줄였기 때문이다 (D414 §3).
GROUPS: dict[str, tuple[str, ...]] = {
    "ankle": ("_ankle_",),
    "knee_hip": ("_knee_", "_hip_"),
    "waist": ("torso_joint",),
    "shoulder_elbow": ("_shoulder_", "_elbow_"),
    "hand": ("_zero_", "_one_", "_two_", "_three_", "_four_", "_five_", "_six_"),
}


def joint_names() -> list[str]:
    rows = json.loads(JOINT_SOURCE.read_text(encoding="utf-8"))["setup"]["joints"]
    return [r["name"] for r in sorted(rows, key=lambda r: r["index"])]


def group_of(name: str) -> str:
    for group, keys in GROUPS.items():
        if any(k in name for k in keys):
            return group
    return "other"


def read_policy(run: str, checkpoint: str):
    """`(σ 목록, 마지막 층 bias 목록)`. 둘 다 37칸이다."""
    import torch

    path = PROJECT_ROOT / "runs" / run / "rsl_rl" / checkpoint
    state = torch.load(path, map_location="cpu", weights_only=False)
    actor = state["actor_state_dict"]
    std = actor["distribution.std_param"].float().tolist()
    bias_key = max((k for k in actor if k.endswith(".bias")),
                   key=lambda k: int(k.split(".")[1]))
    bias = actor[bias_key].float().tolist()
    return std, bias, str(path.relative_to(PROJECT_ROOT)), bias_key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    names = joint_names()
    payload: dict = {
        "stage": "f4_policy_std",
        "registered": "D414 (파일럿 사후 감사 - 분석 전용, 학습 없다)",
        "joint_names": names,
        "joint_groups": {n: group_of(n) for n in names},
        "policies": {},
        "note": ("[확실] σ는 상태와 무관한 전역 모수다(`distribution.std_param`). "
                 "평가는 평균 행동만 쓰므로 σ는 **학습 중 탐색의 크기**를 뜻한다. "
                 "목표각의 표준편차는 행동 저울 0.5를 곱한 값이다"),
    }
    for label, (run, ckpt) in POLICIES.items():
        std, bias, rel, bias_key = read_policy(run, ckpt)
        per_group = {}
        for group in list(GROUPS) + ["other"]:
            vals = [s for n, s in zip(names, std) if group_of(n) == group]
            if vals:
                per_group[group] = round(sum(vals) / len(vals), 5)
        payload["policies"][label] = {
            "checkpoint": rel,
            "bias_key": bias_key,
            "std_param": [round(s, 5) for s in std],
            "last_layer_bias": [round(b, 5) for b in bias],
            "std_mean": round(sum(std) / len(std), 5),
            "std_sq_sum": round(sum(s * s for s in std), 4),
            "std_mean_by_group": per_group,
        }
    print(json.dumps({k: v for k, v in payload.items() if k != "policies"},
                     indent=1, ensure_ascii=False))
    header = f"{'묶음':>16} " + " ".join(f"{k:>8}" for k in payload["policies"])
    print(header)
    for group in list(GROUPS) + ["other"]:
        row = [payload["policies"][p]["std_mean_by_group"].get(group)
               for p in payload["policies"]]
        if any(v is not None for v in row):
            cells = " ".join("     없음" if v is None else f"{v:8.4f}" for v in row)
            print(f"{group:>16} {cells}")
    print(f"{'Σσ²':>16} " + " ".join(
        f"{payload['policies'][p]['std_sq_sum']:8.2f}" for p in payload["policies"]))
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
