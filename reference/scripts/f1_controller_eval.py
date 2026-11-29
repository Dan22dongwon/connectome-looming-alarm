"""저수준 제어기 평가 한 판 (v1·v2를 **같은 방식**으로 잰다). 공도 감지기도 학습도 없다.

무엇을 재는가: D235 기준 **②**(비우는 시간) · **③**(정지 모드) · **④**(회피 중 균형) ·
**⑤**(실현 최대 횡속도)와 D236 **③**(두 출발 조건·몸체 y축 변위) · **⑤**(거리 여러 개) ·
**⑥**(자세) · **⑦**(포화 명령값). 거리 집합·포화 허용·판정 관문은 D239에 등록돼 있다.
기준 **①**(T05 30초 서기)은 `scripts/p1_env_check.py --stage stand`가 따로 낸다.

거리의 정의 `[확실]`: **명령이 들어간 스텝의 몸체 y축** 방향 변위다(D236 ③). 1차는 xy
평면 전체 노름으로 쟀는데 걷던 중 출발에서는 전진 성분이 섞여 횡 회피를 과대평가한다 -
두 정의를 **나란히** 적는다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_controller_eval.py --num_envs 256 --label v1
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0                 # 명령 0으로 안정 (1차와 같다, f1_mobility.py:131-135)
DRIVE_S = 2.0                  # 횡 명령을 유지하는 시간
WALK_S = 2.0                   # (나) 걷던 중 출발: 전진 1.0 m/s로 걷는 시간
STAND_S = 30.0                 # 기준 ③ 정지 모드 창
BALANCE_S = 1.5                # 기준 ④ 동작별 창
STEADY_S = 1.0                 # 실현 속도의 정상 구간 (창의 마지막 1 s)
SAMPLE_S = 0.01                # 변위 표본 간격 (순수 판정과 맞대 보는 용도)
TOL_N = 1.0                    # 발 접지로 보는 접촉력 (f1_contact_audit.py와 같다)
#: 사전 측정 쓸기 (D235: 1.0/1.5/2.0/2.5에 선형성 확인용 0.5를 더한다 - 측정값만)
SWEEP_VY = (0.5, 1.0, 1.5, 2.0, 2.5)


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="저수준 제어기 평가 (D235·D236·D239)")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--label", default="v1", help="제어기 이름 (보고에 적는다)")
    parser.add_argument("--max_vy", type=float, default=1.0,
                        help="그 제어기의 '최대 횡' 명령 (v1 = 1.0)")
    parser.add_argument("--sweep", default=None,
                        help="쓸기 명령 덮어쓰기 (연기 시험용). 기본은 등록된 집합")
    parser.add_argument("--stages", default="sweep,walking,stand,balance")
    parser.add_argument("--distances", default=None,
                        help="비우는 시간을 재는 거리 집합 (쉼표). 기본은 등록 집합(D239)")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--checkpoint", default=None,
                        help="기본은 configs/F3_connectome.yaml의 v1 하위 제어기")
    parser.add_argument("--allow_stock", action="store_true",
                        help="재고 체크포인트를 일부러 쓸 때만 (옆으로 걷지 못한다, D73)")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts import prepare as prep
    from scripts.f1_dodge import _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common

    stages = [s for s in args.stages.split(",") if s]
    sweep = (tuple(float(x) for x in args.sweep.split(",")) if args.sweep else SWEEP_VY)
    out_path = Path(args.out or (PROJECT_ROOT / "reports"
                                 / f"f1_controller_eval_{args.label}.json"))
    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    # 발 접지를 보려면 지면 필터 센서가 필요하다 (공은 쓰지 않는다)
    env_cfg.scene.ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        filter_shape_prim_expr=[f1.GROUND_SHAPE],
        history_length=1,
    )
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)      # D71: 실험 물리 스텝
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s),
                                   SETTLE_S + STAND_S + 5.0)
    setup["physics_dt_s"] = float(env_cfg.sim.dt)
    # 기본은 **설정이 가리키는 v1 하위 제어기**다 (F-3 폐루프와 같은 것).
    # 재고 체크포인트는 옆으로 걷지 못하므로(D73) 잠자코 그것으로 재는 길을 막는다.
    from src import manifest as mf
    f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
    configured = ((f3_config.get("extensions") or {}).get("control_detail") or {}
                  ).get("low_level_checkpoint")
    checkpoint = p1.resolve_checkpoint(args.checkpoint, configured)
    if not Path(checkpoint).exists():
        raise SystemExit(f"체크포인트가 없다: {checkpoint}")
    if Path(checkpoint) == Path(POLICIES[args.policy]["checkpoint"]) and not args.allow_stock:
        raise SystemExit("재고 체크포인트는 옆으로 걷지 못한다 (D73) - "
                         "--allow_stock을 적어야 쓴다")
    setup["checkpoint"] = str(checkpoint)
    setup["checkpoint_sha256"] = mf.sha256_file(Path(checkpoint))
    setup["checkpoint_source"] = ("--checkpoint" if args.checkpoint
                                  else "configs/F3_connectome.yaml (v1)")
    setup["label"] = args.label
    setup["max_vy_command"] = float(args.max_vy)
    setup["sweep_vy"] = [round(c, 4) for c in sweep]
    setup["sweep_is_registered"] = (tuple(sweep) == SWEEP_VY)
    distances = f1.clear_distances(args.distances.split(",") if args.distances else None)
    setup["distances_m"] = [round(d, 4) for d in distances]
    setup["distances_are_registered"] = (tuple(distances) == f1.V2_CLEAR_DISTANCES_M)
    setup["pass_distance_m"] = round(f1.V2_CLEAR_PASS_DISTANCE_M, 4)
    setup["registered"] = "D235 ②③④⑤ · D236 ③⑤⑥⑦ · D239"
    setup["stages"] = stages

    rows: list[dict] = []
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
        joint_names = list(robot.joint_names)
        knee_ids = prep.joint_ids(joint_names)        # ("knee",) - P-2와 같은 고르기
        setup["sensors"] = {"feet": feet, "knee_joints": [joint_names[i] for i in knee_ids],
                            "contact_tol_n": TOL_N}
        step_dt = float(u.step_dt)
        settle = int(round(SETTLE_S / step_dt))
        sample_every = max(1, int(round(SAMPLE_S / step_dt)))
        n, dev = u.num_envs, u.device

        def run(name: str, schedule, ref_segment: int, *, stand_mode: bool = False) -> dict:
            """명령 일정을 돌리고 **기준 구간부터**의 움직임을 잰다.

            `schedule`은 (초, (vx, vy, yaw)) 묶음이고 `ref_segment`는 측정이 시작되는
            칸이다 - 그 칸의 첫 스텝이 "명령 시점"이고 거리·시간의 기준점이다.
            """
            bounds, acc = [], 0
            for seconds, command in schedule:
                steps_here = int(round(float(seconds) / step_dt))
                bounds.append((acc, acc + steps_here, command))
                acc += steps_here
            ref_step = bounds[ref_segment][0]
            total = acc

            wrapped.reset()
            obs = wrapped.get_observations()
            action = None
            base_xy = None
            axis = None                     # 명령 시점의 몸체 y축 (세계 좌표)
            crossed = {d: torch.full((n,), -1, dtype=torch.long, device=dev)
                       for d in distances}
            fell = torch.zeros(n, dtype=torch.bool, device=dev)
            vy_sum = torch.zeros(n, device=dev)
            vx_sum = torch.zeros(n, device=dev)
            vy_steps = 0
            vy_max = torch.zeros(n, device=dev)
            posture = {k: torch.zeros((), device=dev)
                       for k in ("root_z", "knee", "tilt_deg")}
            posture_steps = 0
            series: list[list[float]] = []       # 표본화한 변위 (순수 판정과 맞대 본다)
            foot_base = None
            foot_travel = torch.zeros(n, device=dev)
            airborne_both = 0
            head_sq = torch.zeros(n, device=dev)
            head_steps = 0

            for step in range(total):
                for low, high, command in bounds:
                    if low <= step < high:
                        term = u.command_manager.get_term("base_velocity")
                        term.vel_command_b[:, 0] = command[0]
                        term.vel_command_b[:, 1] = command[1]
                        term.vel_command_b[:, 2] = command[2]
                        break
                if step % hold == 0:
                    with torch.inference_mode():
                        action = policy(obs)
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)

                if step == ref_step:
                    base_xy = _as_torch(robot.data.root_pos_w)[:, :2].clone()
                    yaw = torch.tensor(
                        [f1.yaw_from_quat(q)
                         for q in _as_torch(robot.data.root_quat_w).tolist()], device=dev)
                    axis = torch.stack([-torch.sin(yaw), torch.cos(yaw)], dim=-1)
                    foot_base = (_as_torch(robot.data.body_pos_w)[:, foot_body_ids, :2]
                                 .clone())
                if base_xy is None or step < ref_step:
                    continue

                delta = _as_torch(robot.data.root_pos_w)[:, :2] - base_xy
                lateral = (delta * axis).sum(dim=-1).abs()      # 몸체 y축 성분 (D236 ③)
                for distance, marks in crossed.items():
                    marks[(lateral >= float(distance)) & (marks < 0)] = step
                tilt = torch.rad2deg(torch.arccos(
                    (-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1.0, 1.0)))
                fell |= tilt > f1.FALL_TILT_DEG
                vy_now = _as_torch(robot.data.root_lin_vel_b)[:, 1].abs()
                vy_max = torch.maximum(vy_max, vy_now)
                vx_now = _as_torch(robot.data.root_lin_vel_b)[:, 0]
                if step >= total - int(round(STEADY_S / step_dt)):
                    vy_sum += vy_now
                    vx_sum += vx_now
                    vy_steps += 1
                posture["root_z"] += _as_torch(robot.data.root_pos_w)[:, 2].mean()
                posture["knee"] += _as_torch(robot.data.joint_pos)[:, knee_ids].mean()
                posture["tilt_deg"] += tilt.mean()
                posture_steps += 1
                if (step - ref_step) % sample_every == 0:
                    series.append(lateral.tolist())
                if stand_mode:
                    gf = torch.linalg.norm(
                        _as_torch(ground_contact.data.force_matrix_w), dim=-1).amax(dim=-1)
                    touching = gf[:, feet_ids] > TOL_N
                    airborne_both += int((~touching.any(dim=1)).sum())
                    travel = torch.linalg.norm(
                        _as_torch(robot.data.body_pos_w)[:, foot_body_ids, :2] - foot_base,
                        dim=-1).amax(dim=1)
                    foot_travel = torch.maximum(foot_travel, travel)
                    head_sq += torch.linalg.norm(
                        _as_torch(robot.data.body_ang_vel_w)[:, head_idx], dim=-1) ** 2
                    head_steps += 1

            times = {}
            for distance, marks in crossed.items():
                per_env = [None if int(m) < 0 else (int(m) - ref_step) * step_dt
                           for m in marks.tolist()]
                times[f"{round(float(distance), 4)}"] = f1.env_bootstrap_mean(per_env)
            # 표본화한 변위로 같은 값을 다시 구해 맞대 본다 (축·부호 결함을 잡는다)
            check = None
            if series:
                columns = [[row[e] for row in series] for e in range(n)]
                pure = [f1.clear_time_from_series(c, SAMPLE_S, f1.V2_CLEAR_PASS_DISTANCE_M)
                        for c in columns]
                gpu = [None if int(m) < 0 else (int(m) - ref_step) * step_dt
                       for m in crossed[f1.V2_CLEAR_PASS_DISTANCE_M].tolist()]
                diffs = [abs(a - b) for a, b in zip(pure, gpu) if a is not None
                         and b is not None]
                check = {"max_diff_s": (max(diffs) if diffs else None),
                         "sample_s": SAMPLE_S,
                         "n_compared": len(diffs),
                         "note": "표본 간격보다 작아야 한다 (같은 양을 두 길로 쟀다)"}
            row = {
                "stage": name,
                "schedule": [{"seconds": s, "command": list(c)} for s, c in schedule],
                "ref_segment": ref_segment,
                "n_envs": n,
                "clear_time_s": times,
                "clear_time_cross_check": check,
                "realised_vy": {
                    "steady_mean": (float(vy_sum.mean()) / vy_steps if vy_steps else None),
                    "max": float(vy_max.mean()),
                    "max_single_env": float(vy_max.max()),
                    "steady_window_s": STEADY_S,
                    # 전진 속도도 적는다 - "옆으로 못 가는가, 아예 못 움직이는가"를 가른다
                    "steady_mean_vx": (float(vx_sum.mean()) / vy_steps if vy_steps
                                       else None),
                },
                "fall_rate": round(float(fell.float().mean()), 4),
                "posture": {key: (float(value / posture_steps) if posture_steps else None)
                            for key, value in (("root_z_m", posture["root_z"]),
                                               ("knee_rad", posture["knee"]),
                                               ("tilt_deg", posture["tilt_deg"]))},
            }
            if stand_mode:
                row["standing"] = {
                    "both_feet_airborne_count": airborne_both,
                    "foot_travel_m": float(foot_travel.mean()),
                    "foot_travel_max_env_m": float(foot_travel.max()),
                    "head_shake_rms": (math.sqrt(float((head_sq / head_steps).mean()))
                                       if head_steps else None),
                    "window_s": STAND_S,
                    "note": "[확실] 동시 공중은 (환경 × 스텝) 수다. 발 이동은 창 시작 "
                            "위치에서의 최대 변위 중 두 발의 큰 쪽이다",
                }
            print(f"  {name:>22s} | 비우는 시간 "
                  f"{times[f'{round(float(f1.V2_CLEAR_PASS_DISTANCE_M), 4)}']['mean']} s "
                  f"· 실현 vy {row['realised_vy']['steady_mean']} "
                  f"· 넘어짐 {row['fall_rate']}", flush=True)
            return row

        if "sweep" in stages:
            for command in sweep:
                for sign, side in ((1.0, "left"), (-1.0, "right")):
                    rows.append(run(f"sweep_{command}_{side}",
                                    [(SETTLE_S, (0.0, 0.0, 0.0)),
                                     (DRIVE_S, (0.0, sign * command, 0.0))], 1))
        if "walking" in stages:
            for command in sorted({1.0, float(args.max_vy)}):
                for sign, side in ((1.0, "left"), (-1.0, "right")):
                    rows.append(run(f"walking_{command}_{side}",
                                    [(SETTLE_S, (0.0, 0.0, 0.0)),
                                     (WALK_S, (1.0, 0.0, 0.0)),
                                     (DRIVE_S, (0.0, sign * command, 0.0))], 2))
        if "forward" in stages:
            rows.append(run("forward_1.0", [(SETTLE_S, (0.0, 0.0, 0.0)),
                                            (DRIVE_S, (1.0, 0.0, 0.0))], 1))
        if "stand" in stages:
            rows.append(run("stand_still", [(SETTLE_S, (0.0, 0.0, 0.0)),
                                            (STAND_S, (0.0, 0.0, 0.0))], 1,
                            stand_mode=True))
        if "balance" in stages:
            top = float(args.max_vy)
            rows.append(run("balance_burst_start",
                            [(SETTLE_S, (0.0, 0.0, 0.0)), (BALANCE_S, (0.0, top, 0.0))], 1))
            rows.append(run("balance_burst_stop",
                            [(SETTLE_S, (0.0, 0.0, 0.0)), (BALANCE_S, (0.0, top, 0.0)),
                             (BALANCE_S, (0.0, 0.0, 0.0))], 2))
            rows.append(run("balance_reversal",
                            [(SETTLE_S, (0.0, 0.0, 0.0)), (BALANCE_S, (0.0, top, 0.0)),
                             (BALANCE_S, (0.0, -top, 0.0))], 2))

        payload = {
            "stage": "f1_controller_eval", "setup": setup, "rows": rows,
            "summary": summarise(rows, f1, float(args.max_vy)),
            "runtime_s": round(time.monotonic() - started, 1),
            "note": "[확실] 공·감지기·학습 없음. 거리는 명령 시점 몸체 y축 변위다(D236 ③). "
                    "기준 ①(T05)은 p1_env_check.py --stage stand가 따로 낸다",
        }
        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                       default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[controller_eval] -> {out_path}")
    return 0


def summarise(rows, f1, deployed_command: float) -> dict:
    """⑤ 실현 최대 횡속도 · ⑦ 포화 명령값 · 판정에 넣을 묶음 (순수 계산)."""
    sweep_rows = [r for r in rows if r["stage"].startswith("sweep_")]
    points, per_side = [], {}
    for row in sweep_rows:
        _, command, side = row["stage"].split("_")
        realised = row["realised_vy"]["steady_mean"]
        per_side.setdefault(float(command), {})[side] = realised
    for command, sides in sorted(per_side.items()):
        usable = [v for v in sides.values() if v is not None]
        if usable:
            points.append((command, sum(usable) / len(usable)))
    stand = next((r for r in rows if r["stage"] == "stand_still"), None)
    balance = {r["stage"].removeprefix("balance_"): r["fall_rate"]
               for r in rows if r["stage"].startswith("balance_")}
    pass_key = f"{round(float(f1.V2_CLEAR_PASS_DISTANCE_M), 4)}"
    return {
        "sweep_points": [[c, v] for c, v in points],
        "saturation_command": f1.saturation_command(points) if points else None,
        "saturation_tol_vy": f1.V2_SATURATION_TOL_VY,
        "max_lateral_vy": (max(v for _c, v in points) if points else None),
        "per_side": {f"{c}": s for c, s in per_side.items()},
        "measurements": {
            # 기준 ②는 **배포 명령**에서 판정한다 (D241). 같은 명령 1.0끼리의 비교는
            # 진단으로 함께 적는다 - v1과 v2를 같은 조건에서도 볼 수 있게.
            "clear_time_s": f1.deployed_clear_time(rows, deployed_command),
            "clear_time_same_command_1p0": f1.deployed_clear_time(rows, 1.0),
            "deployed_command": deployed_command,
            "pass_distance_m": f1.V2_CLEAR_PASS_DISTANCE_M,
            "standing": (stand or {}).get("standing"),
            # 기준 ⑥(자세, v3부터)의 입력. v2 판정은 이 칸을 보지 않는다
            "posture_standing": (stand or {}).get("posture"),
            "dodge_falls": balance or None,
            "max_lateral_vy": (max(v for _c, v in points) if points else None),
            "note": "기준 ②는 **정지 출발·좌 명령 1.0**(1차와 같은 조건)으로 판정한다. "
                    "①(T05)은 이 보고에 없다 - 판정 때 합친다",
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
