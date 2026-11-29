r"""목표각 제한의 **사슬 전체**를 관절별로 재는 계기 (D416 §5).

왜 따로 만드는가 `[확실]`: `f4_safety_audit.py`는 토크와 목표 초과량만 적고
목표각을 **자신이 다시 셈한다**(`default + 0.5 × action`). 자르기를 켜면 그 셈과
실제로 전달된 값이 **갈라지므로**, 행동 항에서 ①날 행동 ②자르기 전 목표
③자르기 뒤 목표를 **직접 읽어야** 한다. 기존 계기는 건드리지 않는다 - 그 출력은
잠겨 있고 과거 판정의 근거다.

재는 것 (지시서 §5) `[확실]`:

- `raw_action` 관절별 평균·표준편차·최소·최대
- `pre_clip` 목표각과 단단한 한계 초과량 (최대·평균)
- `post_clip` 목표각과 초과량 - 자르기를 켜면 **구성상 0**이다
- 관절별 자르기 발생 비율과 **연속 자르기 지속시간**
- 실제 관절각의 기본각 이탈 · 실제 적용 토크 · 포화 비율·최장 연속 포화
- 행동의 분산·표준편차 (환경·시간)
- 발목·무릎·엉덩이의 목표각·토크 변화
- 비유한 행동 비율 - **자르기는 NaN을 걸러 주지 않는다**

두 동작점을 **함께** 잰다 `[확실]`:

- `det`: 관측 잡음 꺼짐 + 평균 행동 (= 등록 평가와 같은 동작점. 판정은 이쪽)
- `stoch`: 관측 잡음 켜짐 + 표집 행동 (= 학습과 같은 동작점)

**전달 검사** `[확실]`: `action_term.processed_actions`와
`robot.data.joint_pos_target`을 매 결정 스텝마다 맞대어, 자른 뒤 목표가 실제로
PD에 들어가는지 확인한다. 어긋나면 배선 결함이므로 **그 자리에서 멈춘다**.

쓰는 법:

    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python \
        scripts/f4_clip_audit.py --label R1 \
        --checkpoint runs/f4_pilot3_R1_seed20271101/rsl_rl/model_5998.pt \
        --seed 20261119 --num_envs 64
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
#: `[확실]` 포화 문턱은 D410과 같다 - 뜻을 바꾸면 과거 수치와 못 견준다.
SATURATION_FRACTION = 0.99
#: `[확실]` 구간 일정. `f4_safety_audit`과 같은 뜻이다.
SETTLE_S = 1.8
STAND_S = 10.0
DODGE_S = 1.5
HAND_KEYS = ("_zero_", "_one_", "_two_", "_three_", "_four_", "_five_", "_six_")


def _as_torch(x):
    return x.torch if hasattr(x, "torch") else x


def group_of(name: str) -> str:
    if any(k in name for k in HAND_KEYS):
        return "hand"
    if "_ankle_" in name:
        return "ankle"
    if "_knee_" in name:
        return "knee"
    if "_hip_" in name:
        return "hip"
    if name == "torso_joint":
        return "waist"
    return "arm"


def main(argv=None) -> int:              # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="목표각 제한 사슬 감사 (D416 §5)")
    parser.add_argument("--label", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--modes", default="det,stoch")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--hand_clip", default="auto",
                        choices=("auto", "on", "off"),
                        help=("auto = 등록된 조건대로(D416 둥근 경계) · "
                              "on = D418의 **고친 경계**를 쓴다 · off = 끈다. "
                              "셀을 가려 재려면 지정한다 (D418 §2)"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab.utils.seed import configure_seed
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts.p1_env_check import LOCAL_USD, POLICIES
    from src import manifest as mf

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = (PROJECT_ROOT / checkpoint).resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"체크포인트가 없다: {checkpoint}")
    registration = REPORTS / "f4" / "f4_pilot3_registration.json"
    if not registration.is_file():
        raise SystemExit(f"등록 파일이 없다: {registration}")
    reg = json.loads(registration.read_text(encoding="utf-8"))
    arm = next((a for a in reg["scope"]["arms"] if a["arm"] == args.label), None)

    task = POLICIES["rough"]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                             play_mode=True, overrides=[])
    # `[확실]` `enable_corruption`은 **구성 때** 읽혀 항별 `noise`를 None으로 지운다
    # (`observation_manager.py:643-644`). 그래서 평가 설정(`play_mode=True`)에는
    # 잡음 객체가 남아 있지 않다. 확률 동작점을 재려면 **학습 설정**에서 항별
    # 잡음 설정을 꺼내 와 실행 중에 꽂아야 한다 - `compute`는 매번 `term_cfg.noise`를
    # 읽으므로(`:445-449`) 꽂고 빼는 것으로 두 동작점을 가를 수 있다.
    train_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                       play_mode=False, overrides=[])
    train_noise = {}
    for name in dir(train_cfg.observations.policy):
        if name.startswith("_"):
            continue
        term = getattr(train_cfg.observations.policy, name)
        if term is not None and hasattr(term, "noise"):
            train_noise[name] = term.noise
    env_cfg.scene.robot.spawn.usd_path = str(LOCAL_USD)
    env_cfg.scene.num_envs = int(args.num_envs)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.commands.base_velocity.rel_standing_envs = 1.0
    for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        setattr(env_cfg.commands.base_velocity.ranges, axis, (0.0, 0.0))
    # 등록된 조건을 그대로 켠다 - 평가에서도 자르기가 들어가야 한다
    clip_source = None
    clip_cfg: dict | None = None
    if args.hand_clip == "on":
        from scripts import f4_joint_limits as jl

        limits = jl.load()
        clip_cfg = {name: tuple(float(v) for v in bounds)
                    for name, bounds in limits["hand_clip_cfg"].items()}
        problems = jl.rounded_bound_problems(
            {k: list(v) for k, v in clip_cfg.items()}, limits["joints"])
        if problems:
            raise SystemExit("자르기 경계에 흠이 있다 - 멈춘다:\n  "
                             + "\n  ".join(problems))
        clip_source = "reports/f4/f4_joint_limits.json (D418 §1 고친 경계)"
    elif args.hand_clip == "auto" and arm is not None and arm["clip"]:
        clip_cfg = {name: tuple(float(v) for v in bounds)
                    for name, bounds in arm["clip_cfg"].items()}
        clip_source = "reports/f4/f4_pilot3_registration.json (D416 둥근 경계)"
    if clip_cfg is not None:
        if len(clip_cfg) != 14:
            raise SystemExit(f"자르기 경계가 손 14개가 아니다: {len(clip_cfg)}")
        env_cfg.actions.joint_pos.clip = clip_cfg
    configure_seed(int(args.seed))
    env_cfg.seed = int(args.seed)

    setup = {
        "task": task, "label": args.label, "seed": int(args.seed),
        "num_envs": int(args.num_envs),
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": mf.sha256_file(checkpoint),
        "registered": "D416 §5 (추가 측정)",
        "clip_applied": clip_cfg is not None,
        "clip_joints": (len(clip_cfg) if clip_cfg else 0),
        "clip_source": clip_source,
        "clip_cfg": ({k: list(v) for k, v in clip_cfg.items()}
                     if clip_cfg else None),
        "hand_clip_mode": str(args.hand_clip),
        "policy_dt_s": policy_dt, "physics_dt_s": float(env_cfg.sim.dt),
        "hold_steps": hold, "saturation_fraction": SATURATION_FRACTION,
        "usd_path": str(LOCAL_USD),
        "train_noise_terms": {k: (None if v is None else repr(v)[:120])
                              for k, v in train_noise.items()},
        "real_robot_torque_note": ("[모름] 실물 Unitree G1의 관절별 허용 토크를 "
                                   "확인하지 못했다. 여기 상한은 시뮬레이터 설정값이다"),
    }

    started = time.monotonic()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results: dict = {}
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
        term = u.action_manager.get_term("joint_pos")
        names = list(robot.joint_names)
        n, dev = u.num_envs, u.device
        physics_dt = float(u.step_dt)
        effort = _as_torch(robot.data.joint_effort_limits).float()
        if effort.dim() == 1:
            effort = effort.unsqueeze(0).expand(n, -1)
        hard = _as_torch(robot.data.joint_pos_limits).float()
        if hard.dim() == 2:
            hard = hard.unsqueeze(0).expand(n, -1, -1)
        default = _as_torch(robot.data.default_joint_pos).float()
        threshold = effort * SATURATION_FRACTION
        scale = _as_torch(getattr(term, "_scale"))
        offset = _as_torch(getattr(term, "_offset"))
        clip_lo = clip_hi = None
        if getattr(term.cfg, "clip", None) is not None:
            bounds = _as_torch(getattr(term, "_clip")).float()
            clip_lo, clip_hi = bounds[..., 0], bounds[..., 1]

        # **실행 시 검사** `[확실]`: 등록 숫자만 믿지 않는다. 자르기 경계가
        # 시뮬레이터 한계 밖이면 자른 뒤에도 초과량이 남는다 (D417 ㄹ).
        if clip_cfg is not None:
            from scripts import f4_joint_limits as jl

            sim_lo = {nm: float(hard[0, i, 0]) for i, nm in enumerate(names)}
            sim_hi = {nm: float(hard[0, i, 1]) for i, nm in enumerate(names)}
            bound_problems = jl.clip_problems_against_sim(
                {k: list(v) for k, v in clip_cfg.items()}, sim_lo, sim_hi)
            setup["clip_bound_problems"] = bound_problems
            if bound_problems and args.hand_clip == "on":
                raise SystemExit(
                    "자르기 경계가 시뮬레이터 한계 밖이다 - 멈춘다:\n  "
                    + "\n  ".join(bound_problems))

        setup["joints"] = [
            {"index": i, "name": nm, "group": group_of(nm),
             "effort_limit_nm": round(float(effort[0, i]), 4),
             "hard_lower_rad": round(float(hard[0, i, 0]), 5),
             "hard_upper_rad": round(float(hard[0, i, 1]), 5),
             "default_rad": round(float(default[0, i]), 5),
             "clip_lower_rad": (None if clip_lo is None
                                else round(float(clip_lo[0, i]), 5)),
             "clip_upper_rad": (None if clip_hi is None
                                else round(float(clip_hi[0, i]), 5))}
            for i, nm in enumerate(names)]

        schedule = [(SETTLE_S, (0.0, 0.0, 0.0)), (STAND_S, (0.0, 0.0, 0.0)),
                    (DODGE_S, (0.0, 2.0, 0.0))]

        def excess(target):
            finite = torch.isfinite(target)
            safe = torch.where(finite, target, torch.zeros_like(target))
            below = (hard[..., 0] - safe).clamp(min=0.0)
            above = (safe - hard[..., 1]).clamp(min=0.0)
            return below + above, (~finite).float()

        obs_names = list(u.observation_manager._group_obs_term_names["policy"])
        obs_cfgs = list(u.observation_manager._group_obs_term_cfgs["policy"])
        baseline_noise = [c.noise for c in obs_cfgs]

        def set_corruption(on: bool) -> dict:
            """항별 `noise`를 꽂거나 뺀다. 무엇을 바꿨는지 돌려준다."""
            changed = {}
            for name, cfg, was in zip(obs_names, obs_cfgs, baseline_noise):
                want = train_noise.get(name) if on else was
                cfg.noise = want
                changed[name] = want is not None
            return changed

        def run(mode: str) -> dict:
            stochastic = mode == "stoch"
            noise_on = set_corruption(stochastic)
            wrapped.reset()
            obs = wrapped.get_observations()
            action = None
            z = lambda: torch.zeros((n, len(names)), device=dev)  # noqa: E731
            acc = {k: z() for k in (
                "raw_sum", "raw_sq", "raw_min", "raw_max",
                "pre_ex_sum", "pre_ex_max", "post_ex_sum", "post_ex_max",
                "clip_hits", "clip_run_now", "clip_run_max",
                "dev_sum", "dev_max", "tq_sum", "tq_max",
                "sat_steps", "sat_run_now", "sat_run_max", "nonfinite")}
            acc["raw_min"] = acc["raw_min"] + 1e9
            acc["raw_max"] = acc["raw_max"] - 1e9
            decisions = 0
            phys_steps = 0
            delivery_max_gap = 0.0
            total = sum(int(round(s / physics_dt)) for s, _ in schedule)
            bounds_list, at = [], 0
            for seconds, command in schedule:
                steps_here = int(round(float(seconds) / physics_dt))
                bounds_list.append((at, at + steps_here, command))
                at += steps_here

            for step in range(total):
                command = next(c for lo, hi, c in bounds_list if lo <= step < hi)
                cmd = torch.tensor(command, device=dev, dtype=torch.float32)
                u.command_manager._terms["base_velocity"].vel_command_b[:] = cmd
                if step % hold == 0:
                    with torch.inference_mode():
                        action = policy(obs, stochastic_output=stochastic)
                    raw = _as_torch(action).float()
                    pre = raw * scale + offset
                    acc["raw_sum"] += raw
                    acc["raw_sq"] += raw * raw
                    acc["raw_min"] = torch.minimum(acc["raw_min"], raw)
                    acc["raw_max"] = torch.maximum(acc["raw_max"], raw)
                    pre_ex, nonfin = excess(pre)
                    acc["pre_ex_sum"] += pre_ex
                    acc["pre_ex_max"] = torch.maximum(acc["pre_ex_max"], pre_ex)
                    acc["nonfinite"] += nonfin
                    decisions += 1
                obs, *_ = wrapped.step(action)
                # 자르기 뒤 목표 - 행동 항이 들고 있는 값을 **직접** 읽는다
                post = _as_torch(term.processed_actions).float()
                post_ex, _ = excess(post)
                acc["post_ex_sum"] += post_ex
                acc["post_ex_max"] = torch.maximum(acc["post_ex_max"], post_ex)
                hit = (post != (raw * scale + offset)).float()
                acc["clip_hits"] += hit
                acc["clip_run_now"] = (acc["clip_run_now"] + hit) * hit
                acc["clip_run_max"] = torch.maximum(acc["clip_run_max"],
                                                    acc["clip_run_now"])
                # 전달 검사 - PD가 받은 목표와 같아야 한다
                delivered = _as_torch(robot.data.joint_pos_target).float()
                gap = float((delivered - post).abs().amax())
                delivery_max_gap = max(delivery_max_gap, gap)
                pos = _as_torch(robot.data.joint_pos).float()
                dev_now = (pos - default).abs()
                acc["dev_sum"] += dev_now
                acc["dev_max"] = torch.maximum(acc["dev_max"], dev_now)
                torque = _as_torch(robot.data.applied_torque).abs().float()
                acc["tq_sum"] += torque
                acc["tq_max"] = torch.maximum(acc["tq_max"], torque)
                sat = (torque >= threshold).float()
                acc["sat_steps"] += sat
                acc["sat_run_now"] = (acc["sat_run_now"] + sat) * sat
                acc["sat_run_max"] = torch.maximum(acc["sat_run_max"],
                                                   acc["sat_run_now"])
                phys_steps += 1

            per_joint = []
            for i, nm in enumerate(names):
                raw_mean = float(acc["raw_sum"][:, i].sum() / (n * decisions))
                raw_ms = float(acc["raw_sq"][:, i].sum() / (n * decisions))
                var = max(0.0, raw_ms - raw_mean * raw_mean)
                per_joint.append({
                    "name": nm, "group": group_of(nm),
                    "raw_action_mean": round(raw_mean, 5),
                    "raw_action_std": round(var ** 0.5, 5),
                    "raw_action_var": round(var, 5),
                    "raw_action_min": round(float(acc["raw_min"][:, i].min()), 5),
                    "raw_action_max": round(float(acc["raw_max"][:, i].max()), 5),
                    "pre_clip_excess_mean_rad": round(
                        float(acc["pre_ex_sum"][:, i].sum() / (n * decisions)), 5),
                    "pre_clip_excess_max_rad": round(
                        float(acc["pre_ex_max"][:, i].max()), 5),
                    "post_clip_excess_mean_rad": round(
                        float(acc["post_ex_sum"][:, i].sum() / (n * phys_steps)), 8),
                    "post_clip_excess_max_rad": round(
                        float(acc["post_ex_max"][:, i].max()), 8),
                    "clip_step_share": round(
                        float(acc["clip_hits"][:, i].sum() / (n * phys_steps)), 5),
                    "clip_longest_run_ms": round(
                        float(acc["clip_run_max"][:, i].max()) * physics_dt * 1000.0, 2),
                    "actual_abs_deviation_mean_rad": round(
                        float(acc["dev_sum"][:, i].sum() / (n * phys_steps)), 5),
                    "actual_abs_deviation_max_rad": round(
                        float(acc["dev_max"][:, i].max()), 5),
                    "torque_abs_mean_nm": round(
                        float(acc["tq_sum"][:, i].sum() / (n * phys_steps)), 4),
                    "torque_abs_max_nm": round(float(acc["tq_max"][:, i].max()), 4),
                    "saturated_step_share": round(
                        float(acc["sat_steps"][:, i].sum() / (n * phys_steps)), 5),
                    "longest_saturated_run_ms": round(
                        float(acc["sat_run_max"][:, i].max()) * physics_dt * 1000.0, 2),
                    "non_finite_action_share": round(
                        float(acc["nonfinite"][:, i].sum() / (n * decisions)), 8),
                })
            by_group: dict[str, dict] = {}
            for g in ("hand", "ankle", "knee", "hip", "waist", "arm"):
                rows = [r for r in per_joint if r["group"] == g]
                if not rows:
                    continue
                by_group[g] = {
                    "n_joints": len(rows),
                    "pre_clip_excess_max_rad": max(
                        r["pre_clip_excess_max_rad"] for r in rows),
                    "post_clip_excess_max_rad": max(
                        r["post_clip_excess_max_rad"] for r in rows),
                    "clip_step_share_max": max(r["clip_step_share"] for r in rows),
                    "clip_longest_run_ms": max(r["clip_longest_run_ms"] for r in rows),
                    "saturated_step_share_max": max(
                        r["saturated_step_share"] for r in rows),
                    "torque_abs_max_nm": max(r["torque_abs_max_nm"] for r in rows),
                    "actual_abs_deviation_max_rad": max(
                        r["actual_abs_deviation_max_rad"] for r in rows),
                    "raw_action_std_mean": round(
                        sum(r["raw_action_std"] for r in rows) / len(rows), 5),
                    "raw_action_abs_max": max(
                        max(abs(r["raw_action_min"]), abs(r["raw_action_max"]))
                        for r in rows),
                    "non_finite_action_share_max": max(
                        r["non_finite_action_share"] for r in rows),
                }
            return {"mode": mode, "stochastic": stochastic,
                    "observation_corruption": stochastic,
                    "noisy_obs_terms": sorted(k for k, v in noise_on.items() if v),
                    "decisions": decisions, "physics_steps": phys_steps,
                    "delivery_max_gap_rad": round(delivery_max_gap, 10),
                    "delivery_ok": delivery_max_gap <= 1e-5,
                    "per_joint": per_joint, "by_group": by_group}

        for mode in modes:
            results[mode] = run(mode)

    payload = {"stage": "f4_clip_audit", "setup": setup, "modes": results,
               "runtime_s": round(time.monotonic() - started, 1),
               "note": ("[확실] 자르기 뒤 초과량이 0인 것은 **구성상** 그렇다 - "
                        "학습 성능 향상의 근거로 쓰지 않는다 (D416 §5). "
                        "`det`가 등록 판정의 동작점이고 `stoch`는 학습과 같은 동작점이다")}
    out = Path(args.out) if args.out else (
        REPORTS / f"f4_clip_audit_{args.label}_s{args.seed}.json")
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[f4] -> {out}")
    for mode, block in results.items():
        g = block["by_group"]
        print(f"  [{mode}] 전달 검사 {'통과' if block['delivery_ok'] else '실패'} "
              f"(최대 차 {block['delivery_max_gap_rad']:.2e} rad)")
        for name in ("hand", "ankle", "knee", "hip"):
            if name not in g:
                continue
            row = g[name]
            print(f"     {name:6} pre초과 {row['pre_clip_excess_max_rad']:8.4f} · "
                  f"post초과 {row['post_clip_excess_max_rad']:10.2e} · "
                  f"자르기비율 {row['clip_step_share_max']:.4f} · "
                  f"포화 {row['saturated_step_share_max']:.4f} · "
                  f"토크max {row['torque_abs_max_nm']:8.2f} · "
                  f"|raw|max {row['raw_action_abs_max']:8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
