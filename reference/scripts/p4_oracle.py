"""P-4: 상한 점검 — **충돌 시각을 아는 제어기**가 PREPARE를 최적 타이밍에 건다 (D56).

구조는 사전 등록대로 셋이다:
  ① 선택(시드 A): 후보 3 × 선행 3 × 방향 3 × {없음, 있음}
  ② 판정(시드 B): 고정한 조합만 방향당 128회 × 2팔
  ③ 탐색(`[탐색]`): 같은 조합을 약한 외력에서

외력은 D55 고정값(펄스 0.10 s, 방향별 힘)이고, PREPARE는 P-2를 통과한 세 후보다.
제어기가 펄스 시각을 **미리 안다**는 점이 이 단계의 전부다 - 감지기는 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0
OBSERVE_S = 3.0


def _parse(argv=None):
    from isaaclab.app import add_launcher_args

    from scripts.p1_env_check import POLICIES

    parser = argparse.ArgumentParser(description="P-4 상한 점검 (오라클 타이밍)")
    parser.add_argument("--mode", choices=("select", "judge", "explore"), required=True)
    parser.add_argument("--candidates", default=None, help="쉼표 구분. 기본은 P-2 통과 셋")
    parser.add_argument("--leads", default=None, help="선행 타이밍 s. 기본은 D56의 셋")
    parser.add_argument("--forces", default=None, help="방위각:힘 쌍 (탐색용). 기본은 D55 고정값")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--policy", choices=tuple(POLICIES), default="rough")
    parser.add_argument("--mass_randomisation", choices=("on", "off"), default="on")
    parser.add_argument("--heading", choices=("off", "on"), default="off")
    parser.add_argument("--seconds", type=float, default=SETTLE_S + OBSERVE_S + 1.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    return parser.parse_args(argv)


def one_condition(wrapped, policy, bearing_deg, force_n, candidate, lead_s, prep, p3) -> dict:
    """리셋 → 안정 → (선행 시각에 PREPARE 시작) → 펄스 → 관찰."""
    import torch

    unwrapped = wrapped.unwrapped
    robot = unwrapped.scene["robot"]
    torso = list(robot.body_names).index("torso_link")
    knees = prep.joint_ids(robot.joint_names)
    scale = float(unwrapped.action_manager.get_term("joint_pos").cfg.scale)
    step_dt = float(unwrapped.step_dt)

    settle = int(round(SETTLE_S / step_dt))
    pulse_steps = max(1, int(round(0.10 / step_dt)))
    steps = settle + pulse_steps + int(round(OBSERVE_S / step_dt))
    prepare_start = settle - int(round(float(lead_s) / step_dt)) if candidate else None

    wrapped.reset()
    robot.permanent_wrench_composer.reset(env_ids=slice(None))
    fx, fy = p3.force_direction(bearing_deg)
    fell = torch.zeros(unwrapped.num_envs, dtype=torch.bool, device=unwrapped.device)
    before = torch.zeros_like(fell)
    offset_at_contact = 0.0

    obs = wrapped.get_observations()
    for step in range(steps):
        if step == settle:
            before = fell.clone()
            forces = torch.zeros((unwrapped.num_envs, 1, 3), device=unwrapped.device)
            forces[:, 0, 0] = float(force_n) * fx
            forces[:, 0, 1] = float(force_n) * fy
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=forces, torques=torch.zeros_like(forces),
                body_ids=[torso], env_ids=slice(None))
        if step == settle + pulse_steps:
            robot.permanent_wrench_composer.reset(env_ids=slice(None))

        offset_rad = 0.0
        if candidate and prepare_start is not None and step >= prepare_start:
            offset_rad = prep.offset_at(candidate, (step - prepare_start) * step_dt)
            if step == settle:
                offset_at_contact = offset_rad
        with torch.inference_mode():
            action = policy(obs).clone()
            if offset_rad:
                action[:, knees] += prep.action_offset(offset_rad, scale)
            obs, _, _, _ = wrapped.step(action)
        fell |= unwrapped.termination_manager.terminated

    scored = int((~before).sum())
    after = int((fell & ~before).sum())
    return {
        "bearing_deg": float(bearing_deg), "force_n": float(force_n), "pulse_s": 0.10,
        "candidate": (candidate or {}).get("name", "none"),
        "lead_s": float(lead_s) if candidate else None,
        "offset_at_contact_rad": offset_at_contact,
        "n_envs": int(unwrapped.num_envs), "n_scored": scored, "n_fell": after,
        "n_fell_before_pulse": int(before.sum()),
        "rate": after / scored if scored else float("nan"),
    }


def main(argv=None) -> int:
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import p1_logic as p1
    from scripts import p3_logic as p3
    from scripts import p4_logic as p4
    from scripts import prepare as prep
    from scripts.p1_env_check import POLICIES, _apply_common, checkpoint_dims

    args = _parse(argv)
    if args.seed is None:
        args.seed = p4.SEED_A if args.mode == "select" else p4.SEED_B
    candidates = list(prep.CANDIDATES)
    if args.candidates:
        wanted = set(str(args.candidates).split(","))
        candidates = [c for c in candidates if c["name"] in wanted]
    leads = ([float(x) for x in str(args.leads).split(",")] if args.leads else list(p4.LEADS_S))
    forces = dict(p4.FORCE_N)
    if args.forces:
        forces = {float(k): float(v) for k, v in
                  (pair.split(":") for pair in str(args.forces).split(","))}

    task = POLICIES[args.policy]["task"]
    checkpoint = POLICIES[args.policy]["checkpoint"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["checkpoint_dims"] = checkpoint_dims(checkpoint)
    setup["mode"] = args.mode
    setup["seed_set"] = "A" if args.seed == p4.SEED_A else ("B" if args.seed == p4.SEED_B else "기타")
    setup["forces"] = {str(k): v for k, v in forces.items()}
    setup["delta_v_m_s"] = {str(k): p4.delta_v(v) for k, v in forces.items()}

    out_path = Path(args.out or (PROJECT_ROOT / "reports" / f"p4_{args.mode}.json"))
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

        arms = [(None, None)] + [(c, lead) for c in candidates for lead in leads]
        rows = []
        for bearing, force in forces.items():
            for candidate, lead in arms:
                row = one_condition(wrapped, policy, bearing, force, candidate, lead, prep, p3)
                row["delta_v_m_s"] = p4.delta_v(force)
                rows.append(row)
                print(f"  방위 {bearing:+.0f}° {row['candidate']:14s} 선행 {row['lead_s']} "
                      f"-> {row['n_fell']}/{row['n_scored']} ({row['rate']:.2f})", flush=True)
                payload = {"stage": f"p4_{args.mode}", "setup": setup, "rows": rows,
                           "runtime_s": time.monotonic() - started}
                out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                               default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[p4:{args.mode}] {len(rows)}조건 -> {out_path}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
