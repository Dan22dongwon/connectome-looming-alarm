"""관절별 안전 감사 (D410). **학습 없다** - 토크 포화와 연한 한계를 관절 이름까지 쪼갠다.

왜 필요한가 `[확실]`: `f4_stand_dodge_eval.py`는 토크를 **관절 축으로 최대**만 적어서
(`torque_abs_max_nm`) 어느 관절이 300 N·m에 닿는지 알 수 없다. 연한 관절 한계 위반
비율도 "아무 관절이라도 벗어난 스텝의 비율"이라 v5와 새 정책이 **둘 다 1.0**으로 나와
가르지 못한다. 이 판은 관절 37개를 따로 세어 그 둘을 가른다.

무엇을 재는가 (지시서 2026-11-19 §2) `[확실]`:

    관절마다   |토크| 최대 · 포화 스텝 비율 · **최장 연속 포화 길이** · 설정 상한
    관절마다   연한 위치 한계 밖 스텝 비율 · 기본 자세가 이미 밖인지
    구간마다   정지 · 첫걸음 · 측면 이동 · 방향 반전 · 복귀를 **따로**
    스텝마다   다리 관절 목표 변화량과 **그 스텝의 포화 관절 수** (관계를 보려고)

포화 문턱은 설정 상한의 `SATURATION_FRACTION`이다. 실물 G1의 관절별 허용 토크는
확인하지 못했으므로 `[모름]`으로 남긴다 - 여기서 읽는 상한은 **시뮬레이터 설정값**이다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f4_safety_audit.py \
        --label v5 --checkpoint <ckpt> --num_envs 64 --seed 20271231
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: `[확실]` 설정 상한의 이 비율 이상이면 포화로 본다. 상한에 **정확히** 닿는 값만
#: 세면 수치 오차로 놓칠 수 있다.
SATURATION_FRACTION = 0.99
#: 구간 길이 (s). 포화가 정지 구간에서도 상시로 나오므로 길게 볼 필요가 없다.
SETTLE_S = 1.8
STAND_S = 10.0
DRIVE_S = 1.5
RELEASE_S = 2.5


def main(argv=None) -> int:              # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="관절별 안전 감사 (D410)")
    parser.add_argument("--label", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--max_vy", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20271231)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seconds", type=float, default=STAND_S)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common
    from src import manifest as mf

    out_path = Path(args.out or (PROJECT_ROOT / "reports"
                                 / f"f4_safety_audit_{args.label}.json"))
    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                             play_mode=True, overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    env_cfg.terminations.base_contact = None
    # **0.0이어야 한다** - 1.0이면 명령 항이 회피 명령을 매 스텝 0으로 덮는다
    # (`velocity_command.py:196`). `f4_stand_dodge_eval.py:96`과 같은 이유다.
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s),
                                   SETTLE_S + STAND_S + 5.0)

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"체크포인트가 없다: {checkpoint}")
    setup.update({
        "label": args.label,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": mf.sha256_file(checkpoint),
        "registered": "D410 (관절별 안전 감사 - 분석 전용, 학습 없다)",
        "saturation_fraction": SATURATION_FRACTION,
        "max_vy_m_s": float(args.max_vy),
        "physics_dt_s": float(env_cfg.sim.dt),
        "policy_dt_s": float(policy_dt),
        "real_robot_torque_note": ("[모름] 실제 Unitree G1의 관절별 허용 토크를 "
                                   "확인하지 못했다. 여기서 읽는 상한은 "
                                   "시뮬레이터 설정값(`joint_effort_limits`)이다"),
    })

    started = time.monotonic()
    segments: list[dict] = []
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
        joint_names = list(robot.joint_names)
        n, dev = u.num_envs, u.device
        physics_dt = float(u.step_dt)

        effort = _as_torch(robot.data.joint_effort_limits).float()
        if effort.dim() == 1:
            effort = effort.unsqueeze(0).expand(n, -1)
        soft = _as_torch(robot.data.soft_joint_pos_limits).float()
        if soft.dim() == 2:
            soft = soft.unsqueeze(0).expand(n, -1, -1)
        hard = _as_torch(robot.data.joint_pos_limits).float()
        if hard.dim() == 2:
            hard = hard.unsqueeze(0).expand(n, -1, -1)
        default = _as_torch(robot.data.default_joint_pos).float()
        threshold = effort * SATURATION_FRACTION

        leg_ids = [i for i, nm in enumerate(joint_names)
                   if any(k in nm for k in ("hip", "knee", "ankle"))]
        ankle_ids = [i for i, nm in enumerate(joint_names) if "ankle" in nm]
        finger_ids = [i for i, nm in enumerate(joint_names)
                      if any(k in nm for k in ("zero_", "one_", "two_", "three_",
                                               "four_", "five_", "six_"))]
        setup["joints"] = [
            {"index": i, "name": nm,
             "effort_limit_nm": round(float(effort[0, i]), 4),
             "soft_lower_rad": round(float(soft[0, i, 0]), 5),
             "soft_upper_rad": round(float(soft[0, i, 1]), 5),
             "hard_lower_rad": round(float(hard[0, i, 0]), 5),
             "hard_upper_rad": round(float(hard[0, i, 1]), 5),
             "default_rad": round(float(default[0, i]), 5),
             # 기본 자세가 이미 연한 한계 밖인가 - 위반 비율 1.0의 가장 흔한 까닭
             "default_outside_soft": bool(
                 (default[0, i] < soft[0, i, 0]) or (default[0, i] > soft[0, i, 1])),
             "is_leg": i in leg_ids}
            for i, nm in enumerate(joint_names)]

        def run_segment(name: str, schedule):
            """명령 일정을 돌리며 관절별 통계를 모은다. schedule = [(초, (vx,vy,yaw))]."""
            wrapped.reset()
            obs = wrapped.get_observations()
            action = None
            bounds, acc = [], 0
            for seconds, command in schedule:
                steps_here = int(round(float(seconds) / physics_dt))
                bounds.append((acc, acc + steps_here, command))
                acc += steps_here
            total = acc
            # 마지막 칸(= 구동 구간)부터 잰다. 이름이 'stand'면 전부 잰다.
            measure_from = 0 if name == "stand" else bounds[1][0]

            # 목표각 초과량 - **등록된 주 지표**다 (D412). 관절마다 최대와 평균.
            excess_max = torch.zeros((n, len(joint_names)), device=dev)
            excess_sum = torch.zeros((n, len(joint_names)), device=dev)
            non_finite = torch.zeros((n, len(joint_names)), device=dev)
            sat_steps = torch.zeros((n, len(joint_names)), device=dev)
            run_now = torch.zeros((n, len(joint_names)), device=dev)
            run_max = torch.zeros((n, len(joint_names)), device=dev)
            torque_max = torch.zeros((n, len(joint_names)), device=dev)
            torque_sum = torch.zeros((n, len(joint_names)), device=dev)
            soft_out = torch.zeros((n, len(joint_names)), device=dev)
            steps_counted = 0
            target_samples = 0
            # 스텝별 기록 - 포화를 **발목·손가락·다리로 갈라** 적는다. 갈라 두지
            # 않으면 손가락 포화가 수를 지배해 상관의 부호가 뒤집힌다 `[확실]`.
            pairs: list[dict] = []
            previous_target = None

            for step in range(total):
                command = next(c for low, high, c in bounds if low <= step < high)
                cmd = torch.tensor(command, device=dev, dtype=torch.float32)
                u.command_manager._terms["base_velocity"].vel_command_b[:] = cmd
                if step % hold == 0:
                    with torch.inference_mode():
                        action = policy(obs)
                    target = default + 0.5 * action        # 관절 목표각 (D404 등록)
                    if step >= measure_from:
                        finite = torch.isfinite(target)
                        safe = torch.where(finite, target, torch.zeros_like(target))
                        below = (hard[..., 0] - safe).clamp(min=0.0)
                        above = (safe - hard[..., 1]).clamp(min=0.0)
                        over = below + above
                        excess_max = torch.maximum(excess_max, over)
                        excess_sum += over
                        non_finite += (~finite).float()
                        target_samples += 1
                    if previous_target is not None and step >= measure_from:
                        delta = (target - previous_target).abs()
                        gap = float(delta[:, leg_ids].amax().item()) if leg_ids else 0.0
                    else:
                        gap = None
                    previous_target = target
                else:
                    gap = None
                obs, *_ = wrapped.step(action)

                if step >= measure_from:
                    torque = _as_torch(robot.data.applied_torque).abs().float()
                    torque_max = torch.maximum(torque_max, torque)
                    torque_sum += torque
                    saturated = (torque >= threshold).float()
                    sat_steps += saturated
                    run_now = (run_now + saturated) * saturated
                    run_max = torch.maximum(run_max, run_now)
                    angles = _as_torch(robot.data.joint_pos).float()
                    soft_out += ((angles < soft[..., 0]) | (angles > soft[..., 1])).float()
                    steps_counted += 1
                    if gap is not None:
                        pairs.append({
                            "leg_gap_rad": round(gap, 5),
                            "ankle_sat": round(float(
                                saturated[:, ankle_ids].sum(dim=1).mean()), 4),
                            "finger_sat": round(float(
                                saturated[:, finger_ids].sum(dim=1).mean()), 4),
                            "leg_sat": round(float(
                                saturated[:, leg_ids].sum(dim=1).mean()), 4),
                        })

            per_joint = []
            for i, nm in enumerate(joint_names):
                per_joint.append({
                    "name": nm,
                    "torque_abs_max_nm": round(float(torque_max[:, i].max()), 4),
                    "torque_abs_mean_nm": round(
                        float(torque_sum[:, i].sum() / (n * max(steps_counted, 1))), 4),
                    "saturated_step_share": round(
                        float(sat_steps[:, i].sum() / (n * max(steps_counted, 1))), 6),
                    "saturated_share_worst_env": round(
                        float((sat_steps[:, i] / max(steps_counted, 1)).max()), 6),
                    "longest_saturated_run_steps": int(run_max[:, i].max()),
                    "longest_saturated_run_ms": round(
                        float(run_max[:, i].max()) * physics_dt * 1000.0, 3),
                    "soft_limit_out_share": round(
                        float(soft_out[:, i].sum() / (n * max(steps_counted, 1))), 6),
                    # 목표각이 **단단한** 한계 밖으로 나간 양 (rad). D412의 주 지표.
                    "target_excess_max_rad": round(float(excess_max[:, i].max()), 5),
                    "target_excess_mean_rad": round(
                        float(excess_sum[:, i].sum()
                              / (n * max(target_samples, 1))), 5),
                    "non_finite_target_share": round(
                        float(non_finite[:, i].sum()
                              / (n * max(target_samples, 1))), 6),
                })
            return {"stage": name, "schedule": [
                        {"seconds": s, "command": list(c)} for s, c in schedule],
                    "steps_counted": steps_counted,
                    "n_envs": n,
                    "target_samples": target_samples,
                    "per_joint": per_joint,
                    "target_gap_vs_saturation": pairs}

        vy = float(args.max_vy)
        segments.append(run_segment("stand", [(SETTLE_S + STAND_S, (0.0, 0.0, 0.0))]))
        segments.append(run_segment("dodge_left",
                                    [(SETTLE_S, (0.0, 0.0, 0.0)),
                                     (DRIVE_S, (0.0, vy, 0.0)),
                                     (RELEASE_S, (0.0, 0.0, 0.0))]))
        segments.append(run_segment("reversal",
                                    [(SETTLE_S, (0.0, 0.0, 0.0)),
                                     (DRIVE_S, (0.0, vy, 0.0)),
                                     (DRIVE_S, (0.0, -vy, 0.0))]))

    payload = {"stage": "f4_safety_audit", "setup": setup, "segments": segments,
               "runtime_s": round(time.monotonic() - started, 2),
               "note": ("[확실] 분석 전용이다 - 학습도 보상 변경도 없다. 포화 문턱은 "
                        f"설정 상한의 {SATURATION_FRACTION}이고, 실물 허용 토크는 "
                        "[모름]이다. `dodge_left`·`reversal`은 **구동 구간부터** 재고 "
                        "`stand`는 처음부터 전부 잰다")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"[f4] -> {out_path}")
    for seg in segments:
        worst = sorted(seg["per_joint"], key=lambda r: -r["saturated_step_share"])[:4]
        print(f"  {seg['stage']:12s} " + " · ".join(
            f"{r['name']} {r['saturated_step_share']:.3f}" for r in worst))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
