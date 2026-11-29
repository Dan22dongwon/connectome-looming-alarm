r"""GF 신경회로와 운동 정책을 잇는 **통합 구조 설계** (D421 §6·§7). 설계만 한다.

**새 GPU 시뮬레이션도 학습도 실행하지 않는다.**

이미 있는 뼈대 `[확실]`: `configs/F3_connectome.yaml`의 `extensions.control_detail`이
GF → 운동 정책 경로를 이미 정의한다 - `low_level_policy: frozen`(학습 중에도 하위
제어기는 고정) · `low_level_task: Isaac-Velocity-Rough-G1` · 제어기별
`low_level_checkpoints` · `controller_hashes` · `dodge_command_m_s` ·
`camera_pitch_correction_deg`. 곧 **통합은 새로 만드는 것이 아니라 기준 정책을
그 자리에 등록하는 일**이다.

신호 계약 `[확실]` (`f4_logic`):

- **회로가 내는 것**(`GF_SIGNALS`): `gf_window_spike_counts`(20 ms 창 발화 수) ·
  `gf_spike_rate_hz` · `alarm_score`(적합된 점수) · `alarm_latched`.
- **회로가 내지 **않는** 것**(`ESTIMATOR_SIGNALS`): `bearing_deg`·`bearing_sin_cos`
  (적합된 해독기가 낸다) · `time_to_contact_s` · `distance_m` · `angular_size_deg` ·
  `angular_size_rate`. 쓰려면 **별도 추정기**라고 적어야 한다
  (`input_contract_problems`가 그 의무를 돌려준다).
- **로봇 자기수용**(`PROPRIOCEPTION_SIGNALS`): 관측 310칸을 이루는 것들.

세 단 `[확실]` (`f4_logic.COMPARISON_TIERS`):

| 단 | 무엇 | 입력 | 추가 학습 |
|---|---|---|---|
| ① | 이진 경보 + 좌우 회피 (지금 쓰는 구조) | `alarm_latched` · `bearing_sin_cos` | **없다** |
| ② | GF 경보 + 기존 회피 정책 | `alarm_latched` · `bearing_sin_cos` | **없다** |
| ③ | GF 연속 출력 + 통합 회피 정책 | `gf_window_spike_counts` · `alarm_score` · `bearing_sin_cos` | **있다** (관측 310 → 310+k) |

왜 ②가 추가 학습 없이 되는가 `[확실]`: 기준 정책은 **속도 명령**을 받는다. GF 경보와
방위 해독기는 그 명령을 **쓰는 쪽**이고 정책의 관측 310칸에 손대지 않는다. f4 정책은
애초에 "명령이 무작위 시점에 계단처럼 바뀌는 것"으로 학습했으므로(D406 ㄷ) 경보가
그 계단을 만드는 것과 같은 자리다.

왜 ③은 학습이 필요한가 `[확실]`: GF 연속 출력을 정책에 넣으려면 관측 차원이 늘고
첫 층의 가중치 모양이 바뀐다. 미세조정이 아니라 **새 학습**이다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_baseline as base               # noqa: E402
from scripts import f4_logic as f4                    # noqa: E402

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_gf_integration.json"
CONFIG = PROJECT_ROOT / "configs" / "F3_connectome.yaml"

#: `[확실]` 기준 정책을 `control_detail`에 등록하려면 채워야 하는 칸.
#: 값이 `None`인 것은 **아직 모르고, 정하기 전에는 폐루프를 돌리지 않는다**.
CONTROLLER_ENTRY: dict[str, Any] = {
    "name": base.BASELINE_NAME,
    "low_level_checkpoints": base.CHECKPOINT,
    "controller_hashes": f"sha256:{base.CHECKPOINT_SHA256}",
    "dodge_command_m_s": 2.0,
    "dodge_command_why": ("R0는 `lin_vel_y ±2.0`으로 배웠다(phase 3) - v5와 같은 "
                          "범위이므로 v5의 2.0을 그대로 쓴다 (D260)"),
    "camera_pitch_correction_deg": None,
    "camera_pitch_why": ("**[모름]** - 규칙은 '정지 자세의 머리 피치를 보정으로 "
                         "상쇄한다'(D87)이고 값은 캡처와 같은 마운트로 쓸어 정한다"
                         "(D96·D100·D281). v1 +8.2° · v5 −3.4°이고 기준 정책은 "
                         "아직 재지 않았다"),
    "hand_clip": "on",
    "hand_clip_source": "reports/f4/f4_joint_limits.json (D418 §1)",
    "hand_clip_why": ("폐루프 묶음에는 자르기 지원이 **없다** - 구간 평가에서 같은 "
                      "구멍을 D418에서 찾았다. 기준 정책은 자르기가 켜져야 그 "
                      "정책이므로 폐루프에도 넣어야 한다"),
}

#: `[확실]` 통합 구조. 층마다 **무엇을 건드리고 무엇을 건드리지 않는가**를 적는다.
LAYERS: tuple[dict[str, Any], ...] = (
    {"layer": "L1", "what": "GF 회로 (고정)",
     "inputs": ["머리 카메라 상단 55행 (인코더)"],
     "outputs": ["gf_window_spike_counts", "gf_spike_rate_hz"],
     "changes": "없다 - D403까지의 회로와 보정을 그대로 쓴다",
     "needs_training": False},
    {"layer": "L2", "what": "경보 판독 (적합된 해독기, 고정)",
     "inputs": ["gf_window_spike_counts"],
     "outputs": ["alarm_score", "alarm_latched"],
     "changes": "없다 - `f3_gf_readouts_coincide.json`의 등록 보정을 쓴다",
     "needs_training": False},
    {"layer": "L3", "what": "방위 판독 (**별도 추정기**, 고정)",
     "inputs": ["gf_window_spike_counts (좌·우)"],
     "outputs": ["bearing_sin_cos"],
     "changes": ("없다. **회로 출력이 아니라 적합된 해독기**이므로 보고에 그렇게 "
                 "적어야 한다 (`input_contract_problems`)"),
     "needs_training": False},
    {"layer": "L4", "what": "명령 생성기 (새로 쓴다 · 학습 없음)",
     "inputs": ["alarm_latched", "bearing_sin_cos"],
     "outputs": ["base_velocity 명령 (vx, vy, yaw)"],
     "changes": ("경보가 걸리면 방위 부호로 좌·우를 골라 `dodge_command_m_s`만큼의 "
                 "횡속도 명령을 **계단으로** 넣고, 떼면 0으로 돌린다. **규칙 기반이고 "
                 "학습하지 않는다**"),
     "needs_training": False},
    {"layer": "L5", "what": "운동 정책 (기준 정책 · 고정)",
     "inputs": ["관측 310칸 (명령 3칸 포함)"],
     "outputs": ["행동 37칸 → 저울 0.5 → 기본각 → **손 14관절 자르기** → PD"],
     "changes": "없다 - 가중치를 바꾸지 않는다 (`low_level_policy: frozen`)",
     "needs_training": False},
)

#: `[확실]` L4가 지켜야 하는 것. 과거에 실제로 밟은 덫을 코드로 막는다.
L4_RULES: tuple[dict[str, str], ...] = (
    {"rule": "`rel_standing_envs = 0.0`으로 되돌린다",
     "why": ("`p1_logic.zero_velocity_commands`가 1.0을 세우면 명령 항이 매 스텝 "
             "명령을 0으로 덮어써 **회피 명령이 정책에 닿지 않는다** "
             "(`velocity_command.py:196`)")},
    {"rule": "명령은 **계단**으로 넣고 기울기를 주지 않는다",
     "why": "f4 정책이 그렇게 배웠다 (D406 ㄷ) - 다른 꼴을 주면 학습 분포 밖이다"},
    {"rule": "`dodge_command_m_s`는 설정에서 읽고 코드에 박지 않는다",
     "why": ("1차에서 `f3_env.py`에 1.0이 박혀 제어기를 바꿔도 명령이 따라오지 "
             "않았다. 값이 미확정이면 `f3_logic.dodge_command_m_s`가 **막는다**")},
    {"rule": "거리·충돌까지 남은 시간을 쓰지 않는다",
     "why": ("회로가 내지 않는다. 쓰면 **별도 추정기**로 이름 붙여 보고해야 한다 "
             "(`ESTIMATOR_SIGNALS`)")},
    {"rule": "손 14관절 자르기를 폐루프에도 켠다",
     "why": "기준 정책은 자르기가 켜진 상태로 정의됐다 (D421 §2)"},
)

#: `[확실]` 지시서 §7 - 추가 학습이 필요한 것과 기존 정책으로 검증할 수 있는 것.
NO_TRAINING_NEEDED: tuple[dict[str, Any], ...] = (
    {"id": "V1", "what": "기준 정책의 다중 시드 재검증",
     "how": ("같은 체크포인트를 **평가 시드만 바꿔** 구간 평가한다. 학습이 아니라 "
             "평가 시드를 늘리는 것이다"),
     "gpu_hours": 0.21, "why": ("정지 0.01929와 회피 0.38375가 평가 시드에 얼마나 "
                                "흔들리는지 - 지금은 한 시드다"),
     "blocks": ["모든 성능 주장"]},
    {"id": "V2", "what": "폐루프에 자르기 지원 넣기 + 기준 정책 등록",
     "how": ("`f3_rule_gate.py` 계열에 `--hand_clip`을 넣고 "
             "`control_detail`에 `r0clip` 항목을 적는다. 코드·설정 작업이고 "
             "**GPU가 들지 않는다**"),
     "gpu_hours": 0.0, "why": "기준 정책은 자르기가 켜져야 그 정책이다",
     "blocks": ["V3", "V4"]},
    {"id": "V3", "what": "카메라 피치 보정 측정",
     "how": ("`f3_camera_manual`로 같은 마운트에서 쓸어 정지 자세 머리 피치를 "
             "상쇄하는 값을 찾는다 (D87·D96·D100·D281과 같은 절차)"),
     "gpu_hours": 0.3, "why": "`camera_pitch_correction_deg`가 **[모름]**이다",
     "blocks": ["V4"]},
    {"id": "V4", "what": "②단 폐루프 평가 (GF 경보 + 기준 정책)",
     "how": ("L1~L5를 이어 공을 던지고 회피율·방향 정확도·경보 선행·헛경보를 잰다. "
             "**정책 가중치를 바꾸지 않는다**"),
     "gpu_hours": 2.45, "why": ("세 단 가운데 ②가 추가 학습 없이 되는 유일한 단이다. "
                                "①(사람 규칙)과 나란히 두면 회로의 몫이 보인다"),
     "blocks": []},
    {"id": "V5", "what": "회피 시간 0.35 s 목표의 달성 가능성 진단",
     "how": ("기준 정책의 명령 추종 지연을 끊어 본다 - 명령 계단부터 첫 2 cm까지 "
             "0.08875 s, 0.22 m까지 0.38375 s이므로 **나머지 0.295 s가 어디서 "
             "쓰이는지** 구간별로 쪼갠다. 기존 기록으로 먼저 해 보고 모자라면 "
             "구간 평가를 한 판 더 돈다"),
     "gpu_hours": 0.07, "why": "연구 목표 0.35 s에 0.034 s 미달이다",
     "blocks": []},
)
NEEDS_TRAINING: tuple[dict[str, Any], ...] = (
    {"id": "T1", "what": "③단 - GF 연속 출력을 관측에 넣는 통합 정책",
     "why_training": ("관측이 310 → 310+k로 늘어 첫 층 가중치 모양이 바뀐다. "
                      "미세조정이 아니라 **새 학습**이다"),
     "gpu_hours": "4,096환경 × 5,000반복 × 3시드 ≈ 2.17 h + 평가 1.5 h",
     "precondition": ("②단(V4)이 끝나 회로의 몫이 수치로 나온 **뒤에만** 뜻이 있다 - "
                      "②가 이미 목표를 채우면 ③은 필요하지 않다"),
     "approved": False},
    {"id": "T2", "what": "회피 시간 단축 학습 (0.35 s 목표)",
     "why_training": "보상을 바꾸거나 명령 분포를 바꿔야 한다",
     "gpu_hours": "파일럿 6조건 × 1,024 × 1,000 ≈ 0.6 h + 평가",
     "precondition": ("V5가 '어디서 시간이 쓰이는지'를 먼저 가려야 한다. "
                      "지금 손 관절 보상을 더 조정하지 않는다는 결정과 충돌하지 "
                      "않도록 **손 보상은 건드리지 않는다**"),
     "approved": False},
    {"id": "T3", "what": "R1·R2~R5 추가 학습",
     "why_training": "—",
     "gpu_hours": "—",
     "precondition": ("**하지 않는다** (지시서 §3). 셀 ②가 같은 이득을 재학습 없이 "
                      "주고, D는 손 정상화만으로 충분함이 D420에서 확인됐다"),
     "approved": False},
)

#: `[확실]` 로드맵 - 순서와 막는 관계만 적는다. 승인은 따로 받는다.
ROADMAP: tuple[dict[str, Any], ...] = (
    {"step": 1, "items": ["V2"], "gpu_hours": 0.0,
     "gate": "코드·설정만. 자르기가 폐루프에서 **측정으로** 켜졌는지 확인한다"},
    {"step": 2, "items": ["V1", "V5"], "gpu_hours": 0.28,
     "gate": ("V1이 정지·회피의 시드 간 변동을 내놓는다. 변동이 D420의 차이보다 "
              "크면 '기준 정책'의 수치를 다시 적는다")},
    {"step": 3, "items": ["V3"], "gpu_hours": 0.3,
     "gate": "`camera_pitch_correction_deg`가 정해져야 폐루프가 뜻을 가진다"},
    {"step": 4, "items": ["V4"], "gpu_hours": 2.45,
     "gate": ("②단이 ①단(사람 규칙)과 견줘 어느 축에서 낫고 못한지 나온다. "
              "여기까지가 **추가 학습 없이 갈 수 있는 끝**이다")},
    {"step": 5, "items": ["T1", "T2"], "gpu_hours": None,
     "gate": ("4단계 결과를 보고 **그때 승인을 받는다**. ②가 목표를 채우면 "
              "③을 돌릴 까닭이 없다")},
)


def controller_entry_problems(entry: dict[str, Any] = CONTROLLER_ENTRY
                              ) -> list[str]:
    """설정에 넣기 전 검사. 값이 미확정이면 폐루프를 돌리지 못한다."""
    problems: list[str] = []
    for key in ("name", "low_level_checkpoints", "controller_hashes",
                "dodge_command_m_s", "hand_clip"):
        if entry.get(key) in (None, ""):
            problems.append(f"{key}가 비었다")
    if entry.get("camera_pitch_correction_deg") is None:
        problems.append("camera_pitch_correction_deg가 **[모름]**이다 - 폐루프를 "
                        "돌리기 전에 측정해야 한다 (V3)")
    if not str(entry.get("controller_hashes", "")).startswith("sha256:"):
        problems.append("controller_hashes가 'sha256:' 꼴이 아니다")
    if entry.get("hand_clip") != "on":
        problems.append("기준 정책은 자르기가 켜져야 그 정책이다")
    return problems


def contract_problems(tier: str = "②") -> list[str]:
    """그 단의 입력이 신호 계약을 지키는지. 추정기 입력은 **표기 의무**를 돌려준다."""
    names = next(inputs for name, _, inputs in f4.COMPARISON_TIERS
                 if name == tier)
    return f4.input_contract_problems(names)


def layer_problems(layers=LAYERS) -> list[str]:
    problems: list[str] = []
    seen = set()
    for row in layers:
        if row["layer"] in seen:
            problems.append(f"층 이름이 겹친다: {row['layer']}")
        seen.add(row["layer"])
        for key in ("what", "inputs", "outputs", "changes"):
            if not row.get(key):
                problems.append(f"{row['layer']}: '{key}'가 비었다")
    if any(row["needs_training"] for row in layers):
        problems.append("②단 구조에 학습이 필요한 층이 있다 - 설계를 다시 본다")
    return problems


def roadmap_problems(roadmap=ROADMAP, no_train=NO_TRAINING_NEEDED,
                     needs=NEEDS_TRAINING) -> list[str]:
    problems: list[str] = []
    ids = {r["id"] for r in no_train} | {r["id"] for r in needs}
    steps = [r["step"] for r in roadmap]
    if steps != sorted(steps) or len(set(steps)) != len(steps):
        problems.append(f"단계 번호가 1..n이 아니다: {steps}")
    for row in roadmap:
        for item in row["items"]:
            if item not in ids:
                problems.append(f"{row['step']}단계: 모르는 항목 {item}")
        if not row.get("gate"):
            problems.append(f"{row['step']}단계: 넘어가는 조건을 적지 않았다")
    first = roadmap[0]
    if first["gpu_hours"] != 0.0:
        problems.append("1단계에 GPU가 든다 - 코드·설정만이어야 한다")
    # 학습이 드는 항목은 마지막 단계에만
    train_ids = {r["id"] for r in needs}
    for row in roadmap[:-1]:
        if train_ids & set(row["items"]):
            problems.append(f"{row['step']}단계에 학습 항목이 있다: {row['items']}")
    for row in needs:
        if row["approved"]:
            problems.append(f"{row['id']}: 승인되지 않은 항목을 승인됨으로 적었다")
    return problems


def build() -> dict:
    return {
        "stage": "f4_gf_integration",
        "registered": "D421 §6·§7 (설계만 - 새 시뮬레이션·학습 없다)",
        "baseline_policy": {
            "name": base.BASELINE_NAME, "label": base.BASELINE_LABEL,
            "checkpoint": base.CHECKPOINT,
            "sha256": base.CHECKPOINT_SHA256,
            "record": "reports/f4/f4_baseline_policy.json",
        },
        "existing_skeleton": {
            "config": str(CONFIG.relative_to(PROJECT_ROOT)),
            "block": "extensions.control_detail",
            "fields": ["low_level_policy: frozen", "low_level_task",
                       "low_level_checkpoints", "controller_hashes",
                       "dodge_command_m_s", "camera_pitch_correction_deg"],
            "note": ("[확실] 통합은 새로 만드는 것이 아니라 기준 정책을 이 자리에 "
                     "등록하는 일이다. `low_level_policy: frozen`은 학습 중에도 "
                     "하위 제어기를 고정한다는 D84의 결정이다"),
        },
        "signal_contract": {
            "gf": list(f4.GF_SIGNALS),
            "estimator": list(f4.ESTIMATOR_SIGNALS),
            "proprioception": list(f4.PROPRIOCEPTION_SIGNALS),
            "note": ("[확실] 거리·충돌까지 남은 시간은 **회로가 내지 않는다**. "
                     "방위도 적합된 해독기가 낸다 - 쓰면 '별도 추정기'로 적어야 한다"),
        },
        "tiers": [{"tier": name, "what": what, "inputs": list(inputs),
                   "contract_problems": f4.input_contract_problems(inputs),
                   "needs_training": name == "③"}
                  for name, what, inputs in f4.COMPARISON_TIERS],
        "layers": [dict(r) for r in LAYERS],
        "layer_problems": layer_problems(),
        "l4_rules": [dict(r) for r in L4_RULES],
        "controller_entry": dict(CONTROLLER_ENTRY),
        "controller_entry_problems": controller_entry_problems(),
        "no_training_needed": [dict(r) for r in NO_TRAINING_NEEDED],
        "needs_training": [dict(r) for r in NEEDS_TRAINING],
        "roadmap": [dict(r) for r in ROADMAP],
        "roadmap_problems": roadmap_problems(),
        "minimum_experiments": {
            "to_make_the_baseline_trustworthy": ["V1"],
            "to_close_the_loop": ["V2", "V3", "V4"],
            "total_gpu_hours_without_training": round(
                sum(r["gpu_hours"] for r in NO_TRAINING_NEEDED), 3),
            "note": ("[확실] 추가 학습 없이 갈 수 있는 끝은 ②단 폐루프 평가(V4)다. "
                     "거기까지 합 약 3.03 GPU h이고, 학습이 드는 T1·T2는 그 결과를 "
                     "보고 **그때 승인을 받는다**"),
        },
        "not_run": ("[확실] 이 설계를 쓰는 동안 새 시뮬레이션도 학습도 돌리지 "
                    "않았다. 설정 파일도 바꾸지 않았다 - `controller_entry`는 "
                    "**제안**이고 V2에서 승인 뒤에 넣는다"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()

    print(f"기준 정책: {payload['baseline_policy']['label']}")
    print(f"\n신호 계약")
    print(f"  회로가 내는 것: {payload['signal_contract']['gf']}")
    print(f"  회로가 내지 않는 것: {payload['signal_contract']['estimator']}")
    print("\n세 단")
    for row in payload["tiers"]:
        mark = "**학습 필요**" if row["needs_training"] else "학습 없음"
        print(f"  {row['tier']} {row['what'][:34]:36} {mark}")
        for line in row["contract_problems"]:
            print(f"      ! {line}")
    print("\n통합 구조")
    for row in payload["layers"]:
        print(f"  {row['layer']} {row['what']:28} {row['inputs']} → {row['outputs']}")
    print("\nL4가 지킬 것")
    for row in payload["l4_rules"]:
        print(f"  - {row['rule']}")
    print("\n기준 정책을 설정에 넣으려면")
    for key, value in payload["controller_entry"].items():
        if key.endswith("_why"):
            continue
        print(f"  {key:32} {value}")
    if payload["controller_entry_problems"]:
        print("  미확정:")
        for line in payload["controller_entry_problems"]:
            print(f"    - {line}")
    print("\n추가 학습 **없이** 할 수 있는 것")
    for row in payload["no_training_needed"]:
        print(f"  {row['id']} {row['what']:36} {row['gpu_hours']:5.2f} GPU h")
    print("\n추가 학습이 **필요한** 것 (승인 전)")
    for row in payload["needs_training"]:
        print(f"  {row['id']} {row['what']:36} {row['gpu_hours']}")
    print("\n로드맵")
    for row in payload["roadmap"]:
        gpu = "그때 정한다" if row["gpu_hours"] is None else f"{row['gpu_hours']} h"
        print(f"  {row['step']}단계 {str(row['items']):22} {gpu:12} {row['gate'][:56]}")
    if payload["layer_problems"] or payload["roadmap_problems"]:
        print("\n설계에 흠이 있다:", payload["layer_problems"],
              payload["roadmap_problems"])
        return 1
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
