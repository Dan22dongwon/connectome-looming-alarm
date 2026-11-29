"""안정화 구간 **L** 측정 (D254 등록 · D255 수치 · 판정 로직은 `f1_logic`).

무엇을 재는가 `[확실]`: 리셋 직후부터 고수준 명령을 **0으로 두고**, D254의 네 조건이
**창 0.5초 동안 연속으로 만족되기 시작하는 시각**을 환경마다 잰다. L은 **두 제어기의
95 분위수 중 큰 쪽을 0.1초 단위로 올림**한 값이고(등록 규칙), **2.0초를 넘으면 멈추고
보고한다**(D254 · D256 우발 계획).

함께 적는 것 (D256 우발 계획 (a)~(d)) `[확실]`: 조건별 만족 비율 · 동시 공중 지속
길이의 분포 · 네 조건 동시 만족 창의 비율 · 조건을 하나씩 뺐을 때의 L `[탐색]`.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_settle_length.py \
        --num_envs 256 --label v1
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 명령 0으로 지켜보는 시간. 상한 2.0초 + 창 0.5초보다 넉넉히 길게 둔다 - L이 상한을
#: 넘는지 **보려면** 상한 밖까지 재야 한다(D256은 넘으면 멈추라고만 했다).
WATCH_S = 6.0
TOL_N = 1.0                     # 발 접지로 보는 접촉력 (f1_controller_eval.py와 같다)


def main(argv=None) -> int:              # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="안정화 구간 L 측정 (D254·D255)")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--label", default="v1", help="제어기 이름 (보고에 적는다)")
    parser.add_argument("--checkpoint", default=None,
                        help="기본은 configs/F3_connectome.yaml이 가리키는 제어기")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=WATCH_S)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--allow_stock", action="store_true")
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common
    from src import manifest as mf

    out_path = Path(args.out or (PROJECT_ROOT / "reports"
                                 / f"f1_settle_length_{args.label}.json"))
    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                             play_mode=True, overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    env_cfg.scene.ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        filter_shape_prim_expr=[f1.GROUND_SHAPE],
        history_length=1,
    )
    env_cfg.terminations.base_contact = None
    # 명령은 **0으로 고정**이다 (발사 전 구간을 재는 것이다)
    env_cfg.commands.base_velocity.rel_standing_envs = 1.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s),
                                   float(args.seconds) + 5.0)
    setup["physics_dt_s"] = float(env_cfg.sim.dt)

    f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
    detail = (f3_config.get("extensions") or {}).get("control_detail") or {}
    configured = detail.get("low_level_checkpoint")
    by_name = detail.get("low_level_checkpoints") or {}
    checkpoint = p1.resolve_checkpoint(args.checkpoint or by_name.get(args.label),
                                       configured)
    if not Path(checkpoint).exists():
        raise SystemExit(f"체크포인트가 없다: {checkpoint}")
    if Path(checkpoint) == Path(POLICIES[args.policy]["checkpoint"]) and not args.allow_stock:
        raise SystemExit("재고 체크포인트는 2차 제어기가 아니다 - --allow_stock을 적어야 쓴다")
    setup["checkpoint"] = str(checkpoint)
    setup["checkpoint_sha256"] = mf.sha256_file(Path(checkpoint))
    setup["label"] = args.label
    setup["registered"] = "D254 (정지 정의·L 규칙) · D255 (수치 승인) · D256 (우발 계획)"
    setup["thresholds"] = {
        "window_s": f1.STANDING_WINDOW_S,
        "foot_travel_m": f1.STANDING_FOOT_TRAVEL_M,
        "base_speed_m_s": f1.STANDING_BASE_SPEED_M_S,
        "head_ang_vel_rms_rad_s": f1.STANDING_HEAD_RATE_RAD_S,
        "settle_limit_s": f1.SETTLE_LIMIT_S,
        "contact_tol_n": TOL_N,
    }
    setup["watch_s"] = float(args.seconds)

    started = time.monotonic()
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch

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

        u = wrapped.unwrapped
        robot = u.scene["robot"]
        ground_contact = u.scene["ground_contact"]
        ground_names = list(ground_contact.body_names)
        feet = [b for b in ground_names if b.endswith("ankle_roll_link")]
        feet_ids = [ground_names.index(b) for b in feet]
        body_names = list(robot.body_names)
        foot_body_ids = [body_names.index(b) for b in feet if b in body_names]
        head_idx = body_names.index("head_link")
        setup["sensors"] = {"feet": feet, "contact_tol_n": TOL_N}
        physics_dt = float(u.step_dt)
        sample_dt = physics_dt * hold          # = 정책 주기 0.02 s
        setup["physics_step_s"] = physics_dt
        setup["sample_step_s"] = sample_dt
        setup["sample_note"] = ("[확실] 판정 표본은 **정책 주기**로 뽑는다 - D255의 머리 "
                                "각속도 기준이 카메라 한 프레임(0.02 s)에서 유도된 값이다. "
                                "다만 **동시 공중은 물리 스텝마다 세어** 표본에 그 구간의 "
                                "누적 수로 담는다 - 짧은 들림을 놓치지 않는다")
        n, dev = u.num_envs, u.device
        total = int(round(float(args.seconds) / physics_dt))

        wrapped.reset()
        obs = wrapped.get_observations()
        action = None
        # 환경 × 스텝 표본: 네 양을 스텝마다 그대로 쌓는다 (판정은 순수 로직이 한다)
        samples: list[list[dict]] = [[] for _ in range(n)]
        air_accum = torch.zeros(n, dtype=torch.long, device=dev)
        for step in range(total):
            term = u.command_manager.get_term("base_velocity")
            term.vel_command_b[:, :] = 0.0
            if step % hold == 0:
                with torch.inference_mode():
                    action = policy(obs)
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(action)

            # 동시 공중은 **물리 스텝마다** 센다 - 20 ms보다 짧은 들림을 놓치지 않으려면
            # 표본 주기로 띄워 보면 안 된다 (D254 (i)는 "창 안 동시 공중 0"이다).
            force = torch.linalg.norm(
                _as_torch(ground_contact.data.force_matrix_w), dim=-1).amax(dim=-1)
            touching = force[:, feet_ids] > TOL_N
            air_accum += (~touching).all(dim=1).long()     # 두 발이 **동시에** 공중
            if step % hold:                    # 나머지 셋은 정책 주기로 쌓는다
                continue
            airborne = air_accum.clone()
            air_accum.zero_()
            foot_xy = _as_torch(robot.data.body_pos_w)[:, foot_body_ids, :2]
            speed = torch.linalg.norm(
                _as_torch(robot.data.root_lin_vel_w)[:, :2], dim=-1)
            head = torch.linalg.norm(
                _as_torch(robot.data.body_ang_vel_w)[:, head_idx], dim=-1)
            for env_index, (a, xy, s, h) in enumerate(zip(
                    airborne.tolist(), foot_xy.tolist(), speed.tolist(), head.tolist())):
                samples[env_index].append({"feet_airborne": int(a), "foot_xy": xy,
                                           "base_speed_m_s": s,
                                           "head_ang_vel_rad_s": h})
            if step % 50 == 0:
                print(f"  스텝 {step}/{total}", flush=True)

    # ---- 판정 (시뮬레이터 밖) -------------------------------------------- #
    from itertools import combinations

    from scripts import f1_logic as f1

    physics_dt = float(setup["physics_step_s"])
    steps = f1.standing_window_steps(sample_dt)
    KEYS = ("feet_airborne_zero", "foot_travel", "base_speed", "head_rate")

    # 창을 한 번만 훑어 **조건 네 개의 참거짓**과 네 양을 모은다.
    per_env_flags: list[list[tuple[bool, ...]]] = []
    quantities: dict[str, list[float]] = {"foot_travel_max_m": [], "base_speed_mean_m_s": [],
                                          "head_rate_rms": [], "feet_airborne_max": []}
    for rows in samples:
        flags = []
        for end_index in range(steps, len(rows) + 1):
            verdict = f1.standing_window_verdict(rows[end_index - steps:end_index],
                                                 dt_s=sample_dt)
            flags.append(tuple(verdict["conditions"][key] for key in KEYS))
            for key in quantities:
                quantities[key].append(float(verdict[key]))
        per_env_flags.append(flags)

    def first_time(flags, keep) -> float | None:
        """고른 조건들만으로 **연속 창**이 처음 채워지는 시각 (창의 끝)."""
        for index, row in enumerate(flags):
            if all(row[position] for position in keep):
                return (index + steps) * sample_dt
        return None

    def summarise(keep) -> dict:
        times = [first_time(flags, keep) for flags in per_env_flags]
        got = [value for value in times if value is not None]
        return {"n_envs": len(times), "n_reached": len(got),
                "median_s": (f1.percentile(got, 0.5) if got else None),
                "p95_s": (f1.percentile(got, 0.95) if got else None),
                "max_s": (max(got) if got else None),
                "min_s": (min(got) if got else None)}

    all_four = summarise(tuple(range(4)))
    shares = {key: sum(row[position] for flags in per_env_flags for row in flags)
              / sum(len(flags) for flags in per_env_flags)
              for position, key in enumerate(KEYS)}
    share_all = sum(all(row) for flags in per_env_flags for row in flags) \
        / sum(len(flags) for flags in per_env_flags)

    # (b) 동시 공중이 한 번에 몇 ms 지속되는지 - 길이는 **물리 스텝 수**로 센다
    bursts: list[float] = []
    for rows in samples:
        run = 0
        for row in rows:
            count = int(row["feet_airborne"])
            if count:
                run += count
            elif run:
                bursts.append(run * physics_dt * 1000.0)
                run = 0
        if run:
            bursts.append(run * physics_dt * 1000.0)

    # (d) 조건을 **하나씩·둘씩** 뺐을 때 `[탐색]`
    dropped = {}
    for size in (1, 2):
        for drop in combinations(range(4), size):
            keep = tuple(p for p in range(4) if p not in drop)
            name = " + ".join(KEYS[p] for p in drop)
            dropped[f"−{name}"] = summarise(keep)

    report = {
        "stage": "f1_settle_length",
        "setup": setup,
        "note": "[확실] 공·감지기·학습 없음. 명령은 끝까지 0이다. 정지가 되지 않은 환경은 "
                "분모에 남기고 0으로 메우지 않는다 (규칙 5)",
        "first_standing_s": {**all_four,
                             "n_never": all_four["n_envs"] - all_four["n_reached"]},
        "share_all_four": share_all,
        "share_per_condition": shares,
        "window_quantities": {key: {"median": f1.percentile(values, 0.5),
                                    "p90": f1.percentile(values, 0.9),
                                    "min": min(values), "max": max(values)}
                              for key, values in quantities.items()},
        "airborne_bursts_ms": {
            "n": len(bursts),
            "median": (f1.percentile(bursts, 0.5) if bursts else None),
            "p90": (f1.percentile(bursts, 0.9) if bursts else None),
            "max": (max(bursts) if bursts else None),
        },
        "drop_conditions": dropped,
        "runtime_s": round(time.monotonic() - started, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    first_block = report["first_standing_s"]
    print(f"[settle] {args.label}: 정지 도달 {first_block['n_reached']}/"
          f"{first_block['n_envs']} · 중앙 {first_block['median_s']} s · "
          f"95 분위 {first_block['p95_s']} s · 네 조건 동시 창 비율 "
          f"{report['share_all_four']:.4f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
