"""P-2: **위협 없이 PREPARE만 반복**해 넘어짐이 0인지 본다 (사전 등록 기준 그대로).

PREPARE는 정책이 내는 관절 목표 위에 얹는 사다리꼴 오프셋이다(D37 (a), `scripts/prepare.py`).
외력은 없다 - play 모드가 무작위 밀기를 제거하고(D42 표) 우리는 아무 힘도 넣지 않는다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/p2_prepare.py --candidate deep_slow

판정: **종료 0건 / PREPARE 200회**. 1건이라도 나면 그 후보는 탈락이다(D39).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse(argv=None):
    from isaaclab.app import add_launcher_args

    from scripts.p1_env_check import POLICIES

    parser = argparse.ArgumentParser(description="P-2 PREPARE 반복 (위협 없음)")
    parser.add_argument("--candidate", default="all")
    parser.add_argument("--num_envs", type=int, default=40)
    parser.add_argument("--repetitions", type=int, default=200)
    parser.add_argument("--period_s", type=float, default=3.0)
    parser.add_argument("--policy", choices=tuple(POLICIES), default="rough")
    parser.add_argument("--mass_randomisation", choices=("on", "off"), default="on")
    parser.add_argument("--heading", choices=("off", "on"), default="off")
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--seconds", type=float, default=0.0)   # schedule이 정한다
    parser.add_argument("--stage", default="stand")             # _apply_common 호환
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    return parser.parse_args(argv)


def run_candidate(wrapped, policy, candidate, plan, p1, prep, setup) -> dict:
    """한 후보를 돌리고 종료 수·자세를 돌려준다."""
    import torch

    unwrapped = wrapped.unwrapped
    robot = unwrapped.scene["robot"]
    knees = prep.joint_ids(robot.joint_names)
    scale = float(unwrapped.action_manager.get_term("joint_pos").cfg.scale)
    steps = int(round(plan["seconds"] / float(unwrapped.step_dt)))
    starts = plan["start_steps"]

    fell = torch.zeros(unwrapped.num_envs, dtype=torch.bool, device=unwrapped.device)
    first_step: dict[int, int] = {}
    applied_max = 0.0
    heights, tilts = [], []

    obs = wrapped.get_observations()
    started = time.monotonic()
    for step in range(steps):
        elapsed = [(step - s) * float(unwrapped.step_dt) for s in starts if step >= s]
        offset_rad = max((prep.offset_at(candidate, e) for e in elapsed), default=0.0)
        applied_max = max(applied_max, offset_rad)
        with torch.inference_mode():
            action = policy(obs).clone()
            if offset_rad:
                action[:, knees] += prep.action_offset(offset_rad, scale)
            obs, _, _, _ = wrapped.step(action)
        terminated = unwrapped.termination_manager.terminated
        for index in torch.nonzero(terminated & ~fell).flatten().tolist():
            first_step.setdefault(int(index), step)
        fell |= terminated
        if step % 25 == 0:
            data = robot.data
            heights.append(float(data.root_pos_w[:, 2].median()))
            up = torch.clamp(-data.projected_gravity_b[:, 2], -1.0, 1.0)
            tilts.append(float(torch.rad2deg(torch.arccos(up)).median()))
    elapsed_s = time.monotonic() - started

    return {
        "candidate": dict(candidate),
        "max_rate_rad_s": prep.max_rate_rad_s(candidate),
        "action_scale": scale,
        "knee_joints": [robot.joint_names[i] for i in knees],
        "schedule": plan,
        "applied_max_offset_rad": applied_max,
        "verdict": prep.verdict(len(first_step), plan["n_prepare"]),
        "fallen_env_ids": sorted(first_step),
        "first_termination_step_by_env": {str(k): v for k, v in sorted(first_step.items())},
        "root_height_median_m": {"min": min(heights), "max": max(heights)} if heights else None,
        "tilt_median_deg": {"min": min(tilts), "max": max(tilts)} if tilts else None,
        "throughput": p1.throughput(unwrapped.num_envs, steps, elapsed_s,
                                    step_dt=float(unwrapped.step_dt)),
        "settings": setup,
    }


def main(argv=None) -> int:
    import torch  # noqa: F401

    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import p1_logic as p1
    from scripts import prepare as prep
    from scripts.p1_env_check import POLICIES, _apply_common, checkpoint_dims

    args = _parse(argv)
    wanted = ([c for c in prep.CANDIDATES if c["name"] == args.candidate]
              if args.candidate != "all" else list(prep.CANDIDATES))
    if not wanted:
        raise SystemExit(f"모르는 후보: {args.candidate}")
    plan = prep.schedule(args.num_envs, args.repetitions, args.period_s, 0.02)
    args.seconds = plan["seconds"]

    task = POLICIES[args.policy]["task"]
    checkpoint = POLICIES[args.policy]["checkpoint"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["checkpoint_dims"] = checkpoint_dims(checkpoint)
    setup["threat"] = "없음 (외력 이벤트는 play 모드에서 제거됨, 우리도 넣지 않는다)"

    out_path = Path(args.out or (PROJECT_ROOT / "reports" / f"p2_{args.candidate}.json"))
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

        results = [run_candidate(wrapped, policy, c, plan, p1, prep, setup) for c in wanted]
        payload = {"stage": "p2", "results": results,
                   "note": ("[확실] 위협 없이 PREPARE만 반복했다. 판정은 사전 등록 기준"
                            "(종료 0건)이며 후보 선택은 D39의 규칙을 따른다.")}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                            encoding="utf-8")
        env.close()

    for row in results:
        v = row["verdict"]
        print(f"{row['candidate']['name']:14s} 종료 {v['n_terminated']}/{v['n_prepare']}회  "
              f"통과 {v['passed']}  최대오프셋 {row['applied_max_offset_rad']:.2f} rad")
    print(f"[p2] -> {out_path}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
