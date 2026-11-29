"""P-4 사후 진단 (E-4/C5와 C4). **설계는 바꾸지 않고 측정만 한다.**

- E-4(C5): 접촉 순간의 몸통 높이·기울기·비발 부위 최저 높이를 PREPARE 있음/없음으로 비교하고,
  넘어진 에피소드를 **균형을 먼저 잃었는지** 아니면 **낮은 자세 탓에 접촉 판정만 빨라졌는지**로 나눈다.
- `[탐색]` 넘어짐 정의를 바꿔 다시 세어 결론이 달라지는지 본다. 연구설계 5장은 1차 결과를
  "에피소드별 넘어짐 여부"로만 적고 **조작적 정의를 주지 않으므로**, 아래 셋은 재구성이다 `[추정]`.
- C4: PREPARE의 **명령 오프셋 대 실제 무릎 각도 변화**를 재서 정책이 얼마나 상쇄하는지 적는다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/p4_diag.py --num_envs 128
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S, OBSERVE_S = 3.0, 3.0
TILT_FALL_DEG = 45.0        # [추정] 재구성한 "균형 상실" 기준
HEIGHT_FALL_M = 0.35        # [추정] 재구성한 "주저앉음" 기준
CONTACT_N = 1.0             # 환경의 종료 조건과 같은 접촉 문턱
FOOT_PARTS = ("ankle_roll", "ankle_pitch")


def _parse(argv=None):
    from isaaclab.app import add_launcher_args

    from scripts.p1_env_check import POLICIES

    parser = argparse.ArgumentParser(description="P-4 진단 (측정만)")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--candidate", default="shallow_slow")
    parser.add_argument("--lead_s", type=float, default=0.2)
    parser.add_argument("--bearing", type=float, default=0.0)
    parser.add_argument("--policy", choices=tuple(POLICIES), default="rough")
    parser.add_argument("--mass_randomisation", choices=("on", "off"), default="on")
    parser.add_argument("--heading", choices=("off", "on"), default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=SETTLE_S + OBSERVE_S + 1.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    return parser.parse_args(argv)


def run_arm(wrapped, policy, bearing, force_n, candidate, lead_s, prep, p3) -> dict:
    """한 팔(PREPARE 있음/없음)을 돌리며 자세·접촉·무릎을 매 스텝 기록한다."""
    import torch

    unwrapped = wrapped.unwrapped
    robot = unwrapped.scene["robot"]
    contact = unwrapped.scene["contact_forces"]
    names = list(robot.body_names)
    torso = names.index("torso_link")
    knees = prep.joint_ids(robot.joint_names)
    non_foot = [i for i, n in enumerate(names) if not any(p in n for p in FOOT_PARTS)]
    sensor_names = list(contact.body_names)
    sensor_non_foot = [i for i, n in enumerate(sensor_names)
                       if not any(p in n for p in FOOT_PARTS)]
    sensor_torso = sensor_names.index("torso_link") if "torso_link" in sensor_names else None
    scale = float(unwrapped.action_manager.get_term("joint_pos").cfg.scale)
    step_dt = float(unwrapped.step_dt)

    settle = int(round(SETTLE_S / step_dt))
    pulse_steps = max(1, int(round(0.10 / step_dt)))
    steps = settle + pulse_steps + int(round(OBSERVE_S / step_dt))
    start = settle - int(round(float(lead_s) / step_dt)) if candidate else None

    wrapped.reset()
    robot.permanent_wrench_composer.reset(env_ids=slice(None))
    fx, fy = p3.force_direction(bearing)
    n = unwrapped.num_envs
    dev = unwrapped.device
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    first_term = torch.full((n,), -1, dtype=torch.long, device=dev)
    first_tilt = torch.full((n,), -1, dtype=torch.long, device=dev)
    first_lowh = torch.full((n,), -1, dtype=torch.long, device=dev)
    first_nonfoot = torch.full((n,), -1, dtype=torch.long, device=dev)
    at_contact: dict = {}
    knee_ref = None
    knee_trace = []

    obs = wrapped.get_observations()
    for step in range(steps):
        if step == settle:
            forces = torch.zeros((n, 1, 3), device=dev)
            forces[:, 0, 0] = float(force_n) * fx
            forces[:, 0, 1] = float(force_n) * fy
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=forces, torques=torch.zeros_like(forces),
                body_ids=[torso], env_ids=slice(None))
        if step == settle + pulse_steps:
            robot.permanent_wrench_composer.reset(env_ids=slice(None))

        offset_rad = 0.0
        if candidate and start is not None and step >= start:
            offset_rad = prep.offset_at(candidate, (step - start) * step_dt)
        if candidate and start is not None and step == start:
            knee_ref = robot.data.joint_pos[:, knees].clone()

        with torch.inference_mode():
            action = policy(obs).clone()
            if offset_rad:
                action[:, knees] += prep.action_offset(offset_rad, scale)
            obs, _, _, _ = wrapped.step(action)

        data = robot.data
        up = torch.clamp(-data.projected_gravity_b[:, 2], -1.0, 1.0)
        tilt = torch.rad2deg(torch.arccos(up))
        torso_h = data.body_pos_w[:, torso, 2]
        min_nonfoot_h = data.body_pos_w[:, non_foot, 2].min(dim=1).values
        forces_w = torch.linalg.norm(contact.data.net_forces_w, dim=-1)
        nonfoot_hit = (forces_w[:, sensor_non_foot] > CONTACT_N).any(dim=1)

        terminated = unwrapped.termination_manager.terminated
        for mask, buf in ((terminated, first_term), (tilt > TILT_FALL_DEG, first_tilt),
                          (torso_h < HEIGHT_FALL_M, first_lowh), (nonfoot_hit, first_nonfoot)):
            new = mask & (buf < 0)
            buf[new] = step
        fell |= terminated

        if candidate and knee_ref is not None:
            actual = (robot.data.joint_pos[:, knees] - knee_ref).mean().item()
            knee_trace.append({"step": step, "commanded_rad": offset_rad, "actual_rad": actual})
        if step == settle:
            at_contact = {
                "torso_height_m": float(torso_h.mean()),
                "torso_height_p05_m": float(torch.quantile(torso_h, 0.05)),
                "tilt_deg": float(tilt.mean()),
                "min_nonfoot_height_m": float(min_nonfoot_h.mean()),
                "commanded_offset_rad": offset_rad,
            }

    def _counts(buf):
        return int((buf >= 0).sum())

    lost_balance_first = int(((first_term >= 0) & (first_tilt >= 0) &
                              (first_tilt <= first_term)).sum())
    contact_first = int(((first_term >= 0) & ((first_tilt < 0) |
                                              (first_tilt > first_term))).sum())
    return {
        "arm": "prepare" if candidate else "none",
        "n_envs": n,
        "at_contact": at_contact,
        "falls_env_default": _counts(first_term),
        "falls_nonfoot_contact": _counts(first_nonfoot),
        "falls_tilt_gt_45": _counts(first_tilt),
        "falls_height_lt_035": _counts(first_lowh),
        "fallen_lost_balance_first": lost_balance_first,
        "fallen_contact_first": contact_first,
        "tilt_at_termination_deg": None,
        "knee_trace": knee_trace,
    }


def main(argv=None) -> int:
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import p1_logic as p1
    from scripts import p3_logic as p3
    from scripts import p4_logic as p4
    from scripts import prepare as prep
    from scripts.p1_env_check import POLICIES, _apply_common

    args = _parse(argv)
    candidate = next(c for c in prep.CANDIDATES if c["name"] == args.candidate)
    force = p4.FORCE_N[args.bearing]

    task = POLICIES[args.policy]["task"]
    checkpoint = POLICIES[args.policy]["checkpoint"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["diagnostic"] = ("[확실] 측정 전용. PREPARE 설계·판정 기준·외력은 그대로다.")
    setup["fall_definitions"] = {
        "env_default": "환경 종료 조건 (torso_link 접촉 > 1 N)",
        "nonfoot_contact": "[추정] 발목 외 어느 바디든 접촉 > 1 N",
        "tilt_gt_45": f"[추정] 몸체 기울기 > {TILT_FALL_DEG}°",
        "height_lt_035": f"[추정] 몸통 높이 < {HEIGHT_FALL_M} m",
    }

    out_path = Path(args.out or (PROJECT_ROOT / "reports" / "p4_diag.json"))
    started = time.monotonic()
    with launch_simulation(env_cfg, args):
        import gymnasium as gym

        import isaaclab_tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        arms = [run_arm(wrapped, policy, args.bearing, force, None, None, prep, p3),
                run_arm(wrapped, policy, args.bearing, force, candidate, args.lead_s, prep, p3)]
        payload = {"stage": "p4_diag", "setup": setup, "bearing_deg": args.bearing,
                   "force_n": force, "delta_v_m_s": p4.delta_v(force),
                   "candidate": candidate, "lead_s": args.lead_s,
                   "arms": arms, "runtime_s": time.monotonic() - started}
        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                            encoding="utf-8")
        env.close()
    print(f"[p4_diag] -> {out_path}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
