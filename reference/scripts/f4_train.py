"""B안 통합 Stand-to-Dodge PPO 학습 (D406). 단계마다 한 프로세스다.

**파일럿 상한이 코드로 막혀 있다** `[확실]`: 1024환경 × 1000반복을 넘으면
`f4_logic.pilot_problems`가 멈춘다 - 본학습은 별도 승인이 필요하다(지시서 9절).
`--approved-full "<승인 근거>"`를 적으면 풀리고, 그 문장은 `train.json`에 남는다.

커리큘럼 (D406 ㄴ) `[확실]` - **명령 분포와 켜는 보상 항**으로 구현한다:

    phase1  Stable Stand     명령 전부 0 · 정지 항만
    phase2  Stand to Step    정지 50 % · 횡 ±2.0 · 재표집 0.5~1.5 s · + 출발 가속
    phase3  Dodge and Recover 정지 50 % · 횡 ±2.0 · 재표집 1.0~3.0 s · + 목표 도달
    phase4  Reflex Trigger   정지 50 % · 재표집 0.3~1.0 s (무작위 시점·방향)
    phase5  Robustness       phase4 + 밀기·질량·마찰·초기 자세 흔들기

**한계 하나를 먼저 적는다** `[확실]`: 이 저수준 정책은 관측 310차원 안에 **속도 명령
3칸**만 갖고 있어 경보를 직접 볼 수 없다. phase4의 "경보 연동"은 여기서 **명령이 무작위
시점에 계단처럼 바뀌는 것**으로만 구현된다 - GF 연속 출력을 정책에 **넣는** 비교(③단)는
관측 차원을 늘려야 하므로 v5 미세조정으로는 되지 않는다(`docs/f4_stand_to_dodge.md`).

IsaacLab 저장소는 건드리지 않는다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f4_train.py \
        --phase 1 --seed 20271101 --num_envs 1024 --iterations 300 --resume v5
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: `[확실]` 단계별 명령 분포. `rel_standing_envs`는 **정지 명령을 받는 환경의 비율**이고
#: 재고는 0.02, v5는 0.25였다. 정지가 1급 과제가 되었으므로 0.5로 올린다 (D406).
PHASE_COMMANDS = {
    1: {"rel_standing_envs": 1.0, "lin_vel_y": (0.0, 0.0), "lin_vel_x": (0.0, 0.0),
        "ang_vel_z": (0.0, 0.0), "resampling_s": (1000.0, 1000.0)},
    2: {"rel_standing_envs": 0.5, "lin_vel_y": (-2.0, 2.0), "lin_vel_x": (0.0, 0.0),
        "ang_vel_z": (0.0, 0.0), "resampling_s": (0.5, 1.5)},
    3: {"rel_standing_envs": 0.5, "lin_vel_y": (-2.0, 2.0), "lin_vel_x": (0.0, 1.0),
        "ang_vel_z": (-1.0, 1.0), "resampling_s": (1.0, 3.0)},
    4: {"rel_standing_envs": 0.5, "lin_vel_y": (-2.0, 2.0), "lin_vel_x": (0.0, 1.0),
        "ang_vel_z": (-1.0, 1.0), "resampling_s": (0.3, 1.0)},
    5: {"rel_standing_envs": 0.5, "lin_vel_y": (-2.0, 2.0), "lin_vel_x": (0.0, 1.0),
        "ang_vel_z": (-1.0, 1.0), "resampling_s": (0.3, 1.0)},
}

#: `[확실]` 단계별로 **켜는** 새 항. 정지 항 여섯은 모든 단계에서 켠다 - 게이트가
#: 정지 명령에서만 듣게 하므로 회피 단계를 방해하지 않는다(D406 ㄱ).
STANDING_TERMS = ("stand_still_foot_travel", "stand_still_feet_air",
                  "stand_still_knee_deviation", "stand_still_base_height",
                  "stand_still_head_rate", "stand_still_both_feet_contact")
PHASE_EXTRA_TERMS = {
    1: (),
    2: ("launch_acceleration",),
    3: ("launch_acceleration", "dodge_reach"),
    4: ("launch_acceleration", "dodge_reach"),
    5: ("launch_acceleration", "dodge_reach"),
}


def main(argv=None) -> int:              # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="B안 통합 Stand-to-Dodge PPO (D406)")
    parser.add_argument("--phase", type=int, choices=(1, 2, 3, 4, 5), required=True)
    parser.add_argument("--arm", default=None,
                        choices=("P0", "P1", "P2", "P3", "P4", "P5",
                                 "R0", "R1", "R2", "R3", "R4", "R5"),
                        help=("P*는 파일럿 2차의 보상 조건 (D412), R*는 파일럿 3차의 "
                              "목표각 제한·A1 조건 (D416). 주지 않으면 phase 그대로"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--resume", default=None,
                        help="출발 체크포인트. 'v1'·'v5'는 설정에서 찾고, 경로도 된다")
    parser.add_argument("--approved-full", dest="approved_full", default=None,
                        help="파일럿 상한을 넘기려면 **승인 근거 문장**을 적는다")
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--smoke", action="store_true",
                        help=("배선 확인용 연기 시험. 등록 예산 검사를 건너뛰되 "
                              "반복을 5회로 묶고 run_id에 'smoke_'를 붙인다 - "
                              "등록된 실행으로 오인될 수 없다"))
    parser.add_argument("--physics_dt", type=float, default=None,
                        help="기본은 1차·v5와 같은 학습 물리 스텝 0.005")
    parser.add_argument("--asset", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.seed import configure_seed
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import f1_rewards_v2 as rw1
    from scripts import f4_logic as f4
    from scripts import f4_rewards as rw4
    from scripts.p1_env_check import LOCAL_USD, POLICIES
    from src import manifest as mf

    # ---- 파일럿 상한 (D406 ㄹ) ------------------------------------------- #
    limits = f4.pilot_problems(args.num_envs, args.iterations)
    if limits and not args.approved_full:
        for line in limits:
            print(f"  - {line}")
        raise SystemExit("[f4] 파일럿 상한을 넘었다 - 멈춘다. 본학습은 "
                         "--approved-full \"<승인 근거>\"로만 돈다 (D406 ㄹ)")

    run_id = args.run_id or f"f4_phase{args.phase}_seed{args.seed}"
    if args.smoke:
        run_id = f"smoke_{run_id}"
    run_dir = PROJECT_ROOT / "runs" / run_id
    if (run_dir / "train.json").exists():
        raise SystemExit(f"이미 돈 실행이다 (덮지 않는다): {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    task = POLICIES["rough"]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                             play_mode=False, overrides=[])
    asset = args.asset or f1.V2_TRAINING_ASSET
    usd_path = str(LOCAL_USD.parent / asset)
    env_cfg.scene.robot.spawn.usd_path = usd_path

    # ---- 등록된 바탕: v5와 **같은 평지 설정** (D235·D249) ----------------- #
    plan = PHASE_COMMANDS[args.phase]
    # `apply_v2_training_cfg`가 밀기 사건을 **지우므로** 먼저 집어 둔다 - phase5는
    # 그것을 되돌려야 한다 `[확실]` (f1_logic:641-642).
    stock_push = getattr(env_cfg.events, "push_robot", None)
    stock_force = getattr(env_cfg.events, "base_external_force_torque", None)
    if stock_push is None:
        raise SystemExit("재고 설정에 push_robot 사건이 없다 - phase5를 지을 수 없다")
    applied = f1.apply_v2_training_cfg(
        env_cfg, lin_vel_y=plan["lin_vel_y"],
        rel_standing_envs=float(plan["rel_standing_envs"]),
        resampling_s=plan["resampling_s"])
    command = env_cfg.commands.base_velocity
    command.ranges.lin_vel_x = tuple(plan["lin_vel_x"])
    command.ranges.ang_vel_z = tuple(plan["ang_vel_z"])

    # ---- 강건성 단계만 흔든다 (D406 ㄴ phase5) --------------------------- #
    robustness = {"push_robot": False, "external_force": False,
                  "joint_reset_range": None}
    if args.phase == 5:
        env_cfg.events.push_robot = stock_push
        env_cfg.events.base_external_force_torque = stock_force
        env_cfg.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)
        robustness.update({"push_robot": True,
                           "external_force": stock_force is not None,
                           "joint_reset_range": (0.9, 1.1)})

    # ---- 보상 항 ---------------------------------------------------------- #
    feet_sensor = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")
    feet_asset = SceneEntityCfg("robot", body_names=".*_ankle_roll_link")
    weights = {t["name"]: t["weight"] for t in f4.REWARD_PLAN}
    env_cfg.rewards.stand_still_foot_travel = RewTerm(
        func=rw1.stand_still_foot_travel, weight=weights["stand_still_foot_travel"],
        params={"sensor_cfg": feet_sensor, "asset_cfg": feet_asset,
                "command_name": "base_velocity"})
    env_cfg.rewards.stand_still_feet_air = RewTerm(
        func=rw1.stand_still_feet_air, weight=weights["stand_still_feet_air"],
        params={"sensor_cfg": feet_sensor, "command_name": "base_velocity"})
    env_cfg.rewards.stand_still_knee_deviation = RewTerm(
        func=rw1.stand_still_knee_deviation,
        weight=weights["stand_still_knee_deviation"],
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint"]),
                "command_name": "base_velocity"})
    env_cfg.rewards.stand_still_base_height = RewTerm(
        func=rw1.stand_still_base_height, weight=weights["stand_still_base_height"],
        params={"target_height": f1.V3_TARGET_HEIGHT_M,
                "command_name": "base_velocity"})
    env_cfg.rewards.stand_still_head_rate = RewTerm(
        func=rw4.stand_still_head_rate, weight=weights["stand_still_head_rate"],
        params={"asset_cfg": SceneEntityCfg("robot", body_names=rw4.HEAD_BODY),
                "command_name": "base_velocity"})
    env_cfg.rewards.stand_still_both_feet_contact = RewTerm(
        func=rw4.stand_still_both_feet_contact,
        weight=weights["stand_still_both_feet_contact"],
        params={"sensor_cfg": feet_sensor, "command_name": "base_velocity"})
    extra = PHASE_EXTRA_TERMS[args.phase]
    if "launch_acceleration" in extra:
        env_cfg.rewards.launch_acceleration = RewTerm(
            func=rw1.make_launch_acceleration_cls(),
            weight=weights["launch_acceleration"],
            params={"command_name": "base_velocity"})
    if "dodge_reach" in extra:
        env_cfg.rewards.dodge_reach = RewTerm(
            func=rw4.make_dodge_reach_cls(), weight=weights["dodge_reach"],
            params={"command_name": "base_velocity",
                    "target_m": f4.CLEAR_DISTANCES_M[0]})

    # ---- 파일럿 2차의 팔별 보상 (D412) ----------------------------------- #
    # 저울은 등록 파일에서 **읽는다** - 여기서 손으로 적지 않는다.
    arm_terms: list[str] = []
    arm3: dict | None = None
    if args.arm and args.arm.startswith("R"):
        # ---- 파일럿 3차 (D416): 목표각 제한 + A1 + 기본자세항 제외 --------- #
        from scripts import f4_rewards2 as rw5

        reg3_path = PROJECT_ROOT / "reports" / "f4" / "f4_pilot3_registration.json"
        if not reg3_path.is_file():
            raise SystemExit(f"등록 파일이 없다 - 먼저 등록한다: {reg3_path}")
        reg3 = json.loads(reg3_path.read_text(encoding="utf-8"))
        arm3 = next((a for a in reg3["scope"]["arms"] if a["arm"] == args.arm), None)
        if arm3 is None:
            raise SystemExit(f"등록에 없는 팔이다: {args.arm}")
        # 예산도 등록과 맞춘다 - 다르면 들어가지 않는다
        want_envs = int(reg3["scope"]["num_envs"])
        want_iters = int(reg3["scope"]["iterations"])
        if args.smoke:
            if int(args.iterations) > 5:
                raise SystemExit("[f4] 연기 시험은 5반복까지다")
        elif int(args.num_envs) != want_envs or int(args.iterations) > want_iters:
            raise SystemExit(
                f"[f4] 예산이 등록과 다르다: 실행 {args.num_envs}×{args.iterations} 대 "
                f"등록 {want_envs}×{want_iters} (D416) - 멈춘다")
        if not args.smoke and int(args.seed) != int(reg3["scope"]["train_seed"]):
            raise SystemExit(
                f"[f4] 학습 시드가 등록과 다르다: {args.seed} 대 "
                f"{reg3['scope']['train_seed']} (D416) - 멈춘다")
        # ① 목표각 제한 (D) - 손 14개만, 관절별 단단한 한계
        if arm3["clip"]:
            clip_cfg = {name: tuple(float(v) for v in bounds)
                        for name, bounds in arm3["clip_cfg"].items()}
            if len(clip_cfg) != 14:
                raise SystemExit(f"등록된 제한이 손 14개가 아니다: {len(clip_cfg)}")
            env_cfg.actions.joint_pos.clip = clip_cfg
            arm_terms.append("D")
        # ② A1 - 자르기를 켜면 **자르기 전** 목표를 읽는다
        if arm3["a1_weight"] is not None:
            params: dict = {"action_term": "joint_pos",
                            "target_source": arm3["a1_target_source"]}
            if arm3["a1_joint_patterns"] and arm3["a1_joints"] == "hand":
                params["joint_names"] = list(arm3["a1_joint_patterns"])
            env_cfg.rewards.joint_target_outside_limits = RewTerm(
                func=rw5.make_target_outside_limits_cls(),
                weight=float(arm3["a1_weight"]), params=params)
            arm_terms.append(f"A1({arm3['a1_joints']})")
        # ③ B - 기본자세항에서 결함 관절 넷을 뺀다
        if arm3["fingers_exclude"]:
            stock = env_cfg.rewards.joint_deviation_fingers
            keep = [p for p in (".*_five_joint", ".*_three_joint", ".*_six_joint",
                                ".*_four_joint", ".*_zero_joint", ".*_one_joint",
                                ".*_two_joint")]
            drop = set(arm3["fingers_exclude"])
            # 정규식을 **이름 목록**으로 바꾸고 결함 관절만 뺀다
            every = [f"{side}_{part}_joint"
                     for side in ("left", "right")
                     for part in ("five", "three", "six", "four", "zero",
                                  "one", "two")]
            kept = [n for n in every if n not in drop]
            if len(kept) != len(every) - len(drop):
                raise SystemExit("기본자세항에서 뺄 관절 이름이 맞지 않는다")
            stock.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=kept)
            arm_terms.append("B")
            del keep
    elif args.arm:
        from scripts import f4_reward_plan2 as plan2
        from scripts import f4_rewards2 as rw5

        registration = PROJECT_ROOT / "reports" / "f4" / "f4_pilot2_registration.json"
        if not registration.is_file():
            raise SystemExit(f"등록 파일이 없다 - 먼저 등록한다: {registration}")
        reg2 = json.loads(registration.read_text(encoding="utf-8"))
        frozen = reg2["reward_weights_frozen"]
        arm = next((a for a in reg2["scope"]["arms"] if a["arm"] == args.arm), None)
        if arm is None:
            raise SystemExit(f"등록에 없는 팔이다: {args.arm}")
        arm_terms = list(arm["terms"])
        balance_joints = SceneEntityCfg(
            "robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*",
                                  "torso_joint"])
        if "A1" in arm_terms:
            env_cfg.rewards.joint_target_outside_limits = RewTerm(
                func=rw5.make_target_outside_limits_cls(), weight=frozen["A1"],
                params={"action_term": "joint_pos"})
        if "A2" in arm_terms:
            env_cfg.rewards.balance_torque_margin = RewTerm(
                func=rw5.balance_torque_margin, weight=frozen["A2"],
                params={"asset_cfg": balance_joints,
                        "fraction": plan2.TORQUE_MARGIN_FRACTION})
        if "B" in arm_terms:
            env_cfg.rewards.leg_target_rate_excess = RewTerm(
                func=rw5.make_leg_target_rate_cls(), weight=frozen["B"],
                params={"action_term": "joint_pos",
                        "free_rad": plan2.LEG_TARGET_RATE_FREE_RAD})
        if "C" in arm_terms:
            env_cfg.rewards.recover_settle = RewTerm(
                func=rw5.make_recover_settle_cls(), weight=frozen["C"],
                params={"sensor_cfg": feet_sensor,
                        "head_cfg": SceneEntityCfg("robot",
                                                   body_names=rw4.HEAD_BODY),
                        "reference_s": plan2.RECOVER_WINDOW_S,
                        "base_speed_m_s": f1.STANDING_BASE_SPEED_M_S,
                        "head_rate_rad_s": f1.STANDING_HEAD_RATE_RAD_S})
        if "D" in arm_terms:
            # `dodge_reach`를 **대신한다** - 둘을 함께 켜면 같은 일에 두 번 준다
            env_cfg.rewards.dodge_reach = None
            env_cfg.rewards.dodge_reach_time_shaped = RewTerm(
                func=rw5.make_dodge_reach_time_shaped_cls(), weight=frozen["D"],
                params={"target_m": f4.CLEAR_DISTANCES_M[0],
                        "reference_s": plan2.REACH_REFERENCE_S})
        if "E" in arm_terms:
            env_cfg.rewards.reversal_reach_time_shaped = RewTerm(
                func=rw5.make_dodge_reach_time_shaped_cls(), weight=frozen["E"],
                params={"target_m": f4.CLEAR_DISTANCES_M[0],
                        "reference_s": plan2.REVERSAL_REFERENCE_S,
                        "sign_change_only": True})

    env_cfg.scene.num_envs = int(args.num_envs)
    if args.physics_dt:
        env_cfg.sim.dt = float(args.physics_dt)

    # 1차·v5 바탕과 대조한다 - 등록되지 않은 차이가 있으면 **학습에 들어가지 않는다**
    seen = {
        "lin_vel_x": tuple(env_cfg.commands.base_velocity.ranges.lin_vel_x),
        "ang_vel_z": tuple(env_cfg.commands.base_velocity.ranges.ang_vel_z),
        "episode_length_s": float(env_cfg.episode_length_s),
        "decimation": int(env_cfg.decimation),
        "sim_dt": float(env_cfg.sim.dt),
        "add_base_mass": getattr(env_cfg.events, "add_base_mass", None) is not None,
        "asset": asset,
    }
    baseline_problems = f1.v2_training_baseline_problems(seen)
    # phase1·2는 **등록된 차이**로 명령 범위를 좁힌다 - 그 둘만 허용한다
    allowed = {1: ("lin_vel_x", "ang_vel_z"), 2: ("lin_vel_x", "ang_vel_z")}
    if args.phase in allowed:
        baseline_problems = [p for p in baseline_problems
                             if not any(key in p for key in allowed[args.phase])]
    if baseline_problems:
        raise SystemExit("v5 학습 바탕과 다르다 (등록된 차이가 아니다):\n  "
                         + "\n  ".join(baseline_problems))

    # ---- 등록 대조 (D408): 조건이 등록과 다르면 **학습에 들어가지 않는다** ---- #
    registration = None
    reg_path = PROJECT_ROOT / "reports" / "f4" / "f4_main_registration.json"
    if args.approved_full and reg_path.is_file():
        registration = json.loads(reg_path.read_text(encoding="utf-8"))

    resume_path = None
    if args.resume:
        f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        detail = (f3_config.get("extensions") or {}).get("control_detail") or {}
        by_name = detail.get("low_level_checkpoints") or {}
        resume_path = Path(by_name.get(args.resume, args.resume))
        if not resume_path.exists():
            raise SystemExit(f"출발 체크포인트가 없다: {resume_path}")
        if registration is not None:
            want = registration["scope"]["start_checkpoint_sha256"]
            got = mf.sha256_file(resume_path)
            if got != want:
                raise SystemExit(
                    f"[f4] 출발 체크포인트가 등록과 다르다: 실행 {got[:12]}… 대 등록 "
                    f"{want[:12]}… (D408) - 멈춘다")

    agent_cfg.max_iterations = int(args.iterations)
    agent_cfg.seed = int(args.seed)
    env_cfg.seed = int(args.seed)
    agent_cfg.experiment_name = run_id
    log_dir = str(run_dir / "rsl_rl")
    env_cfg.log_dir = log_dir

    setup = {
        "run_id": run_id, "phase": int(args.phase), "seed": int(args.seed),
        "num_envs": int(args.num_envs), "iterations": int(args.iterations),
        "task": task, "asset": asset, "usd_path": usd_path,
        "physics_dt_s": float(env_cfg.sim.dt),
        "command_plan": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in plan.items()},
        "applied_overrides": applied,
        "reward_terms": list(STANDING_TERMS) + list(extra) + list(arm_terms),
        "reward_weights": {k: weights[k] for k in
                           list(STANDING_TERMS) + list(extra)},
        "arm": args.arm,
        "arm_terms": list(arm_terms),
        "action_clip_joints": (len(env_cfg.actions.joint_pos.clip)
                               if getattr(env_cfg.actions.joint_pos, "clip", None)
                               else 0),
        "action_clip": (dict(env_cfg.actions.joint_pos.clip)
                        if getattr(env_cfg.actions.joint_pos, "clip", None)
                        else None),
        "arm3_registered": (None if arm3 is None else
                            {k: arm3[k] for k in ("clip", "a1_weight", "a1_joints",
                                                  "a1_target_source",
                                                  "fingers_exclude", "stage")}),
        "arm_registered": ("D412 (파일럿 2차 조건 등록)" if args.arm else None),
        "reward_plan_problems": f4.reward_plan_problems(),
        "robustness": robustness,
        "resume_checkpoint": (None if resume_path is None else str(resume_path)),
        "resume_sha256": (None if resume_path is None
                          else mf.sha256_file(resume_path)),
        "baseline_check": {"seen": seen, "problems": baseline_problems,
                           "source": "D240 보탬 · v5 학습 바탕"},
        "pilot_limits": {"problems": limits,
                         "approved_full": args.approved_full,
                         "max_envs": f4.PILOT_MAX_ENVS,
                         "max_iterations": f4.PILOT_MAX_ITERATIONS},
        "cost_estimate": f4.gpu_hours_estimate(args.num_envs, args.iterations),
        "registered": "D404 (연구 등록) · D406 (보상·커리큘럼·상한)",
        "note": ("[확실] phase4의 '경보 연동'은 **명령이 무작위 시점에 계단처럼 바뀌는 "
                 "것**으로만 구현된다 - 저수준 관측에 경보 칸이 없다. GF 연속 출력을 "
                 "정책에 넣는 ③단 비교는 관측 차원을 늘려야 한다 (D406 ㄷ)"),
    }
    if setup["reward_plan_problems"]:
        raise SystemExit("보상 계획이 D406 ㄱ을 지키지 않는다: "
                         + "; ".join(setup["reward_plan_problems"]))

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
        seen_dims = {
            "obs_dim": int(sum(env.unwrapped.observation_manager
                               .group_obs_dim["policy"])),
            "action_dim": int(env.unwrapped.action_manager.total_action_dim),
        }
        setup["interfaces_seen"] = seen_dims
        if registration is not None:
            want = registration["interfaces"]
            for key in ("obs_dim", "action_dim"):
                if seen_dims[key] != int(want[key]):
                    raise SystemExit(
                        f"[f4] {key}이 등록과 다르다: 실행 {seen_dims[key]} 대 등록 "
                        f"{want[key]} (D408) - 멈춘다")
            setup["registration_checked"] = str(reg_path)
            print(f"[f4] 등록 대조 통과 (관측 {seen_dims['obs_dim']} · 행동 "
                  f"{seen_dims['action_dim']} · 출발 해시 일치)", flush=True)
        runner = create_rsl_rl_runner(wrapped, agent_cfg, log_dir=log_dir)
        if resume_path is not None:
            runner.load(str(resume_path))
            print(f"[f4] 이어서 학습한다: {resume_path}", flush=True)
        configure_seed(int(args.seed), torch_deterministic=False)
        print(f"[f4] {run_id} · phase {args.phase} · {args.iterations} 반복 · "
              f"{args.num_envs} 환경", flush=True)
        runner.learn(num_learning_iterations=int(args.iterations),
                     init_at_random_ep_len=agent_cfg.init_at_random_ep_len)
        setup["runtime_s"] = round(time.monotonic() - started, 1)
        checkpoints = sorted(Path(log_dir).glob("model_*.pt"),
                             key=lambda p: p.stat().st_mtime)
        setup["checkpoints"] = len(checkpoints)
        setup["last_checkpoint"] = str(checkpoints[-1]) if checkpoints else None
        setup["last_checkpoint_sha256"] = (mf.sha256_file(checkpoints[-1])
                                           if checkpoints else None)
        (run_dir / "train.json").write_text(
            json.dumps(setup, indent=1, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8")
        env.close()
    print(f"[f4] -> {run_dir / 'train.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
