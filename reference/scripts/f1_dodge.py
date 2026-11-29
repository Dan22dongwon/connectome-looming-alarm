"""F-1: 공을 피할 수 있나 (사전 등록 `docs/plan_dodge.md` 5절).

**정답 정보**(공의 발사 시각·방향을 안다)로 짠 회피 동작을 하위 제어기(Rough-G1)의 이동
명령으로 넣고, **전신 피격 회피율**(D65)을 잰다. 감지기도 학습도 쓰지 않는다.

한 조건 = 리셋 → 안정 → (선행 시각에 회피 명령 시작) → 공 발사 → 관찰.
공은 장면의 강체(구)이고 **환경마다 하나씩** 있다.

측정 설계 (진단으로 고친 것):
- **피격 = 공과의 접촉**이다. `net_forces_w`(모든 접촉의 합)를 쓰면 서 있기만 해도 발에
  100~400 N(땅)이 잡혀 전신 피격이 32/32로 나온다 - 공을 상대로 거른
  `force_matrix_w`를 쓴다 (D67).
- 접촉은 **물리 스텝마다** 읽는다. Newton은 한 정책 스텝 안의 서브스텝을 모두 돌린 뒤에
  센서를 갱신하므로, 정책 스텝 경계에서만 읽으면 공 접촉의 70~90 %를 놓친다 (D66).
- 조준에 **선행(속도 x 비행시간) 보정을 쓰지 않는다** (D69).
- 접근거리는 충돌체 **박스 표면**까지 잰다. 바디 원점까지 재면 조준점 높이만큼의 가짜
  간격이 적힌다 (D68).

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_dodge.py --num_envs 64
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def _as_torch(value):
    """Isaac Lab의 일부 데이터는 warp 배열로 온다. torch로 맞춘다."""
    if hasattr(value, "torch"):
        return value.torch
    try:
        import warp as wp

        return wp.to_torch(value)
    except Exception:                       # noqa: BLE001
        return value


SETTLE_S = 3.0
OBSERVE_AFTER_S = 1.0       # 공이 지나간 뒤 관찰
PARK_M = 50.0               # 발사 전 공을 치워 두는 위치
#: [확실] D35의 USD 점검: 몸통 충돌체(0.12 x 0.22 x 0.29 m 박스) 중심이 루트보다 이만큼 위다
TORSO_COLLIDER_OFFSET_Z = 0.165


def _parse(argv=None):
    from isaaclab.app import add_launcher_args

    from scripts.p1_env_check import POLICIES

    parser = argparse.ArgumentParser(description="F-1 공 피하기 타당성 (학습 없음)")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--speeds", default=None)
    parser.add_argument("--bearings", default=None)
    parser.add_argument("--actions", default="none,A,B")
    parser.add_argument("--leads", default=None)
    parser.add_argument("--policy", choices=tuple(POLICIES), default="rough")
    parser.add_argument("--mass_randomisation", choices=("on", "off"), default="on")
    parser.add_argument("--heading", choices=("off", "on"), default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=SETTLE_S + 2.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    # 진단: 물리 스텝을 줄여 충돌 검출 효과를 본다 (제어 주기 0.02 s는 유지)
    parser.add_argument("--ghost_ball", action="store_true",
                        help="공의 충돌을 끈다 (피격은 기하 판정으로만 센다, D98)")
    parser.add_argument("--checkpoint", default=None,
                        help="체크포인트 경로 교체 (D79 검증용)")
    parser.add_argument("--physics_dt", type=float, default=None,
                        help="기본값은 D71의 f1_logic.PHYSICS_DT_S")
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    return parser.parse_args(argv)


def add_ball(env_cfg, f1, ghost: bool = False) -> dict:
    """환경마다 공 하나 + **공만 거른** 접촉 센서. 탄성·마찰은 기본값을 쓴다."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sensors import ContactSensorCfg

    spawn = sim_utils.SphereCfg(
        radius=f1.BALL_RADIUS_M,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        mass_props=sim_utils.MassPropertiesCfg(mass=f1.BALL_MASS_KG),
        # D98: 유령 공은 충돌을 끈다 - 피격은 기하로만 센다(학습용 후보)
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=not ghost),
        activate_contact_sensors=True,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.35, 0.1)),
    )
    env_cfg.scene.ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK_M, PARK_M, 1.0)),
    )
    # D67: 피격은 **공과의** 접촉이다. 상대를 공으로 거른 센서를 따로 둔다
    # (환경 기본 `contact_forces`는 보상·종료가 쓰므로 건드리지 않는다).
    env_cfg.scene.ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball"],
        history_length=1,
    )
    # D82: 안전 지표 "공 이외 접촉"도 **거른 센서**로 잰다. 집계 센서(`net_forces_w`)는
    # 그 바디에 걸린 모든 접촉의 **벡터 합**이라 서로 상쇄될 수 있고, 실제로 공이
    # `torso_link`를 때린 순간에도 1 N 이하가 나오는 경우가 있었다.
    # (`max_contact_data_count_per_prim`으로 늘리는 방법은 Newton 백엔드에서
    #  지원되지 않는다 - 설정하면 경고와 함께 무시된다.)
    env_cfg.scene.ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        filter_shape_prim_expr=[f1.GROUND_SHAPE],      # 지면은 셰이프다 (바디 필터는 실패한다)
        history_length=1,
    )
    return {"radius_m": f1.BALL_RADIUS_M, "mass_kg": f1.BALL_MASS_KG,
            "ghost": bool(ghost),
            "physics_material": "기본값 (설정하지 않음, 실행 시 기록)",
            "note": "[확실] 환경마다 공 하나. 발사 전에는 멀리 치워 둔다. "
                    "피격은 공을 거른 접촉 행렬로 센다. 지면 필터 센서도 함께 만든다"}


def ball_force_norms(ball_contact, torch):
    """(환경, 바디) 공-접촉 힘 크기. 공 필터가 없으면 그대로 멈춘다."""
    matrix = ball_contact.data.force_matrix_w
    if matrix is None:
        raise RuntimeError("공 필터 접촉 행렬이 없다 - filter_prim_paths_expr 확인")
    return torch.linalg.norm(_as_torch(matrix), dim=-1).amax(dim=-1)


def _pass_geometry(hit_flags, pass_local, pass_height, f1) -> dict:
    """피한 에피소드에서 공이 지나간 구역 분포 (D78). 피격된 에피소드는 세지 않는다."""
    zones: dict[str, int] = {}
    xs, ys, zs, heights = [], [], [], []
    for flag, local, height in zip(hit_flags, pass_local, pass_height):
        if flag or local is None:
            continue
        zones[f1.pass_zone(local)] = zones.get(f1.pass_zone(local), 0) + 1
        xs.append(local[0]); ys.append(local[1]); zs.append(local[2])
        heights.append(height)

    def stat(values):
        if not values:
            return None
        ordered = sorted(values)
        return {"min": round(ordered[0], 3), "median": round(ordered[len(ordered) // 2], 3),
                "max": round(ordered[-1], 3)}

    return {"n_avoided": len(xs), "zones": zones,
            "local_x_m": stat(xs), "local_y_m": stat(ys), "local_z_m": stat(zs),
            "world_height_m": stat(heights),
            "note": "최근접 시점의 공 위치(몸체 좌표). 'z'는 루트 원점 기준 높이다"}


def one_condition(wrapped, policy, bearing, speed, action, lead_s, f1, hold,
                  recorder=None) -> dict:
    """리셋 → 안정 → 회피 명령 → 공 발사 → 관찰. 피격은 **공과의 전신 접촉**으로 센다."""
    import torch
    from isaaclab.utils.math import quat_apply

    unwrapped = wrapped.unwrapped
    robot = unwrapped.scene["robot"]
    ball = unwrapped.scene["ball"]
    contact = unwrapped.scene["contact_forces"]
    ball_contact = unwrapped.scene["ball_contact"]
    ground_contact = unwrapped.scene["ground_contact"]
    sensor_names = list(ball_contact.body_names)
    groups = {
        "whole_body": f1.hit_body_ids(sensor_names, f1.HIT_BODIES_WHOLE_BODY),
        "torso_head": f1.hit_body_ids(sensor_names, f1.HIT_BODIES),
        "arms": f1.hit_body_ids(sensor_names, f1.ARM_BODIES),
        "legs": f1.hit_body_ids(sensor_names, f1.LEG_BODIES),
    }
    fall_names = list(contact.body_names)
    fall_id = fall_names.index(f1.FALL_BODY) if f1.FALL_BODY in fall_names else None
    ball_fall_id = (sensor_names.index(f1.FALL_BODY) if f1.FALL_BODY in sensor_names else None)
    ground_names = list(ground_contact.body_names)      # 센서마다 순서를 따로 읽는다
    ground_fall_id = (ground_names.index(f1.FALL_BODY) if f1.FALL_BODY in ground_names
                      else None)
    step_dt = float(unwrapped.step_dt)
    n, dev = unwrapped.num_envs, unwrapped.device

    settle = int(round(SETTLE_S / step_dt))
    flight = f1.flight_time(speed)
    steps = settle + int(round((flight + OBSERVE_AFTER_S) / step_dt))
    start = settle - int(round(float(lead_s) / step_dt)) if action != "none" else None

    wrapped.reset()
    command = f1.dodge_command(action, bearing)
    head_idx = list(robot.body_names).index("head_link")

    hit = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in groups}
    hit_after_landing = torch.zeros(n, dtype=torch.bool, device=dev)   # 창 밖 접촉 (보조)
    grounded = torch.zeros(n, dtype=torch.bool, device=dev)            # 공이 착지했나 (D73)
    hit_boundary = torch.zeros(n, dtype=torch.bool, device=dev)   # 옛 표본화(진단용)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)           # 환경 기본 규칙 (공 포함)
    fell_no_ball = torch.zeros(n, dtype=torch.bool, device=dev)    # 공 이외 접촉만 (D78)
    fell_tilt = torch.zeros(n, dtype=torch.bool, device=dev)       # 기울기 45° (D78)
    fell_by_ground = torch.zeros(n, dtype=torch.bool, device=dev)  # 지면-몸통 접촉 (D82)
    contact_before_launch = torch.zeros(n, dtype=torch.bool, device=dev)   # 발사 전 torso 접촉
    ball_on_fall_body = torch.zeros(n, dtype=torch.bool, device=dev)       # 공이 torso를 때림
    hit_geom = torch.zeros(n, dtype=torch.bool, device=dev)        # 기하 판정 v1 (전신 AABB)
    hit_geom2 = torch.zeros(n, dtype=torch.bool, device=dev)       # 기하 판정 v2 (링크 구)
    hit_geom3 = torch.zeros(n, dtype=torch.bool, device=dev)       # 기하 판정 v3 (링크 박스)
    sphere_names = [b for b in list(robot.body_names) if b in f1.link_spheres()]
    sphere_ids = [list(robot.body_names).index(b) for b in sphere_names]
    prev_ball = None                                               # 직전 정책 경계의 공 위치
    best_gap = [1e9] * n                                           # 최근접 시점 기록용
    pass_local = [None] * n                                        # 그때의 공 위치(몸체 좌표)
    pass_height = [None] * n                                       # 그때의 공 높이(세계)
    rng = np.random.default_rng(20271101 + int(bearing) * 7 + int(speed) * 13)
    aim_dz, aim_dy = f1.aim_offsets(n, rng)
    aim_dz_t = torch.tensor(aim_dz, device=dev, dtype=torch.float32)
    aim_dy_t = torch.tensor(aim_dy, device=dev, dtype=torch.float32)
    min_gap = [1e9] * n
    moved_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    base_pos = None
    action_cmd = None

    obs = wrapped.get_observations()
    for step in range(steps):
        if step == settle:
            # [확실] 조준 높이는 **그 순간 실제 몸통 높이**다. 고정값(1.0 m)으로 쏘면 선 자세의
            # 몸통(약 0.61 m) 위로 지나간다 - 연기 시험에서 피격 0/16이 나온 원인이었다.
            # [확실] `pelvis`·`torso_link`·`logo_link`·`head_link`는 고정 관절로 묶여 있어
            # **네 바디가 모두 루트와 같은 원점**을 보고한다(측정으로 확인). 충돌체는 그
            # 공통 좌표계 안에서 각자 다른 위치에 있다: 몸통 중심 +0.147 m, 머리 중심
            # +0.409 m (D35의 USD 측정, 몸체 z축 기준).
            # 게다가 이 정책은 몸통을 22.6° 앞으로 숙이므로(D47), 오프셋을 **루트 회전으로
            # 돌려서** 더해야 한다. 세계 z축으로 더하면 상체 뒤쪽을 겨누게 된다.
            # D69: 선행(속도) 보정은 쓰지 않는다 - 조준 오차를 0.018 → 0.021 m로 키웠다.
            local = torch.stack([torch.zeros_like(aim_dz_t), aim_dy_t, aim_dz_t], dim=-1)
            quat = _as_torch(robot.data.root_quat_w)
            root_now = _as_torch(robot.data.root_pos_w)
            aim = root_now + quat_apply(quat, local)
            # 벡터 계산이 순수 구현과 어긋나지 않는지 매 발사마다 확인한다 (쿼터니언 순서 등)
            expected = f1.aim_point_now(root_now[0].tolist(), quat[0].tolist(),
                                        aim_dz[0], aim_dy[0])
            error = max(abs(float(aim[0, i]) - expected[i]) for i in range(3))
            if error > 1e-4:
                raise RuntimeError(f"조준점이 순수 구현과 어긋난다: {error:.2e} m")
            # D103: 공은 **머리 방향 기준**으로 배치한다 (리셋이 요를 ±π로 무작위화한다)
            head_quats = _as_torch(robot.data.body_quat_w)[:, head_idx].tolist()
            yaws = [f1.yaw_from_quat(q) for q in head_quats]
            offsets = [f1.launch_offset_world(bearing, y) for y in yaws]
            vels = [f1.launch_velocity_world(bearing, speed, y) for y in yaws]
            state = ball.data.default_root_state.clone()
            state[:, 0] = aim[:, 0] + torch.tensor([o[0] for o in offsets], device=dev)
            state[:, 1] = aim[:, 1] + torch.tensor([o[1] for o in offsets], device=dev)
            state[:, 2] = aim[:, 2]
            state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
            state[:, 7] = torch.tensor([v[0] for v in vels], device=dev)
            state[:, 8] = torch.tensor([v[1] for v in vels], device=dev)
            # 같은 높이에서 쏘아 같은 높이로 떨어지게 하는 포물선 (정답 발사)
            state[:, 9] = 0.5 * 9.81 * flight
            state[:, 10:13] = 0.0
            ball.write_root_state_to_sim(state)
        if start is not None and step == start:
            base_pos = robot.data.root_pos_w[:, :2].clone()

        # 이동 명령은 하위 제어기의 명령 항에 직접 쓴다 (상위 판단층의 자리)
        term = unwrapped.command_manager.get_term("base_velocity")
        if start is not None and step >= start:
            term.vel_command_b[:, 0] = command["vx"]
            term.vel_command_b[:, 1] = command["vy"]
            term.vel_command_b[:, 2] = command["yaw"]
        else:
            term.vel_command_b[:] = 0.0

        if recorder is not None:
            recorder(step)
        # D66: 물리 스텝마다 돌리되 **정책 판단은 50 Hz 그대로** (같은 동작을 hold 스텝 유지)
        if step % hold == 0:
            with torch.inference_mode():
                action_cmd = policy(obs)
        with torch.inference_mode():
            obs, _, _, _ = wrapped.step(action_cmd)

        if fall_id is not None and settle - int(round(1.0 / step_dt)) <= step < settle:
            # 공이 아직 50 m 밖에 있을 때의 torso 접촉 = 공과 무관한 접촉(자기 접촉·지면)
            pre_net = torch.linalg.norm(contact.data.net_forces_w, dim=-1)[:, fall_id]
            contact_before_launch |= pre_net > f1.FALL_FORCE_N
        if step >= settle:
            forces = ball_force_norms(ball_contact, torch).tolist()
            at_boundary = ((step - settle) % hold) == (hold - 1)
            # D73: 피격은 **공이 처음 땅에 닿기 전까지**만 센다. 떨어져 굴러온 공이 발에
            # 닿는 것은 투구에 맞은 것이 아니다 - 그 접촉은 보조 지표로 따로 적는다.
            ball_z = _as_torch(ball.data.root_pos_w)[:, 2].tolist()
            grounded |= torch.tensor([f1.ball_on_ground(z) for z in ball_z],
                                     device=dev, dtype=torch.bool)
            in_flight = ~grounded
            for key, index in groups.items():
                if not index:
                    continue
                any_touch = torch.tensor(f1.hit_from_ball_forces(forces, index),
                                         device=dev, dtype=torch.bool)
                hit[key] |= any_touch & in_flight
                if key == "whole_body":
                    hit_after_landing |= any_touch & grounded
                    if at_boundary:
                        hit_boundary |= any_touch & in_flight
            if fall_id is not None:
                # 넘어짐 세 정의 (D78): ① 환경 기본(접촉 상대를 가리지 않음 - **공도 센다**)
                # ② 공 이외 접촉만 ③ 기울기 45°
                net = torch.linalg.norm(contact.data.net_forces_w, dim=-1)[:, fall_id].tolist()
                ball_on_torso = ([forces[e][ball_fall_id] for e in range(n)]
                                 if ball_fall_id is not None else [0.0] * n)
                tilt = torch.rad2deg(torch.arccos(
                    (-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1.0, 1.0))).tolist()
                fell |= torch.tensor(
                    [f1.fell_by_contact(net[e], ball_on_torso[e], threshold=f1.FALL_FORCE_N)
                     for e in range(n)], device=dev, dtype=torch.bool)
                fell_no_ball |= torch.tensor(
                    [f1.fell_by_contact(net[e], ball_on_torso[e], exclude_ball=True,
                                        threshold=f1.FALL_FORCE_N)
                     for e in range(n)], device=dev, dtype=torch.bool)
                fell_tilt |= torch.tensor([f1.fell_by_tilt(tilt[e]) for e in range(n)],
                                          device=dev, dtype=torch.bool)
                ground_on_torso = torch.linalg.norm(
                    _as_torch(ground_contact.data.force_matrix_w), dim=-1).amax(dim=-1)
                if ground_fall_id is not None:
                    fell_by_ground |= ground_on_torso[:, ground_fall_id] > f1.FALL_FORCE_N
                ball_on_fall_body |= torch.tensor(
                    [ball_on_torso[e] > f1.FALL_FORCE_N for e in range(n)],
                    device=dev, dtype=torch.bool)
            # P1: 기하 판정 - 정책 경계 사이의 공 궤적 선분 vs **전신 경계 상자**(세계 좌표).
            # 접촉 센서를 쓰지 않으므로 decimation을 키운 학습 설정에서도 쓸 수 있다.
            if ((step - settle) % hold) == 0:
                ball_now_w = _as_torch(ball.data.root_pos_w).tolist()
                bodies = _as_torch(robot.data.body_pos_w).tolist()
                if prev_ball is not None:
                    airborne = (~grounded).tolist()
                    root_p = _as_torch(robot.data.root_pos_w).tolist()
                    root_q = _as_torch(robot.data.root_quat_w).tolist()
                    quats = _as_torch(robot.data.body_quat_w)[:, sphere_ids].tolist()
                    poses = _as_torch(robot.data.body_pos_w)[:, sphere_ids].tolist()
                    for e in range(n):
                        if not airborne[e]:
                            continue
                        if f1.geometric_hit(prev_ball[e], ball_now_w[e], bodies[e]):
                            hit_geom[e] = True
                        if not (bool(hit_geom2[e]) and bool(hit_geom3[e])):
                            body_poses = {name: (poses[e][i], quats[e][i])
                                          for i, name in enumerate(sphere_names)}
                            if not bool(hit_geom2[e]) and f1.geometric_hit_v2(
                                    prev_ball[e], ball_now_w[e], root_p[e], root_q[e],
                                    body_poses):
                                hit_geom2[e] = True
                            if not bool(hit_geom3[e]) and f1.geometric_hit_v3(
                                    prev_ball[e], ball_now_w[e], root_p[e], root_q[e],
                                    body_poses):
                                hit_geom3[e] = True
                prev_ball = ball_now_w
            # D68: 접근거리는 몸체 좌표에서 충돌체 **박스 표면**까지 (공 반지름을 뺀다)
            root_pos = _as_torch(robot.data.root_pos_w).tolist()
            root_quat = _as_torch(robot.data.root_quat_w).tolist()
            ball_pos = _as_torch(ball.data.root_pos_w).tolist()
            for e in range(n):
                local_pt = f1.to_body_frame(root_pos[e], root_quat[e], ball_pos[e])
                gap = max(f1.hit_collider_gap(local_pt) - f1.BALL_RADIUS_M, 0.0)
                min_gap[e] = min(min_gap[e], gap)
                # 최근접 시점의 공 위치를 남겨 "어디로 지나갔나"를 분류한다 (D78)
                raw = f1.hit_collider_gap(local_pt)
                if raw < best_gap[e]:
                    best_gap[e] = raw
                    pass_local[e] = [round(v, 4) for v in local_pt]
                    pass_height[e] = round(float(ball_pos[e][2]), 4)
        if base_pos is not None:
            moved = (torch.linalg.norm(robot.data.root_pos_w[:, :2] - base_pos, dim=-1) > 0.02)
            new = moved & (moved_step < 0)
            moved_step[new] = step

    latency = moved_step[moved_step >= 0]
    n_hit = int(hit["whole_body"].sum())
    return {
        "bearing_deg": float(bearing), "speed_m_s": float(speed), "action": action,
        "lead_s": None if action == "none" else float(lead_s),
        "n_envs": n, "n_hit": n_hit,
        "hit_definition": "전신(공과의 접촉, D65)",
        "n_hit_by_group": {k: int(v.sum()) for k, v in hit.items()},
        "hit_env_ids": sorted(int(i) for i in hit["whole_body"].nonzero().flatten().tolist()),
        "n_hit_policy_boundary_only": int(hit_boundary.sum()),
        "n_hit_after_landing": int(hit_after_landing.sum()),
        "n_hit_geometric": int(hit_geom.sum()),
        "hit_agreement": f1.hit_agreement(hit["whole_body"].tolist(), hit_geom.tolist()),
        "n_hit_geometric_v2": int(hit_geom2.sum()),
        "hit_agreement_v2": f1.hit_agreement(hit["whole_body"].tolist(), hit_geom2.tolist()),
        "n_hit_geometric_v3": int(hit_geom3.sum()),
        "hit_agreement_v3": f1.hit_agreement(hit["whole_body"].tolist(), hit_geom3.tolist()),
        "hit_window": "공 발사부터 **첫 착지 전**까지 (D73)",
        "n_fell": int(fell.sum()),
        "fell_by_definition": {
            "env_rule_includes_ball": int(fell.sum()),
            "excluding_ball": int(fell_no_ball.sum()),
            "ground_torso_contact": int(fell_by_ground.sum()),
            "tilt_45deg": int(fell_tilt.sum()),
            "torso_contact_before_launch": int(contact_before_launch.sum()),
            "note": "환경 기본 규칙은 접촉 상대를 가리지 않는다. 발사 전 접촉 수가 크면 "
                    "그 '넘어짐'은 공과 무관하다 (D78)",
        },
        "n_ball_on_fall_body": int(ball_on_fall_body.sum()),
        "pass_geometry": _pass_geometry(hit["whole_body"].tolist(), pass_local, pass_height, f1),
        "avoid_rate": 1 - n_hit / n,
        "fall_rate": int(fell.sum()) / n,
        "collider_gap_m": {"mean": round(sum(min_gap) / n, 4), "min": round(min(min_gap), 4),
                           "max": round(max(min_gap), 4)},
        "move_latency_s": (None if not len(latency)
                           else float((latency.float().mean() - (start or 0)) * step_dt)),
        "flight_s": flight, "momentum_ns": f1.momentum(speed),
        "steps": steps,
    }


def main(argv=None) -> int:
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.p1_env_check import POLICIES, _apply_common

    args = _parse(argv)
    speeds = [float(x) for x in args.speeds.split(",")] if args.speeds else list(f1.SPEEDS_M_S)
    bearings = ([float(x) for x in args.bearings.split(",")] if args.bearings
                else list(f1.BEARINGS_DEG))
    actions = [a for a in args.actions.split(",") if a]
    leads = [float(x) for x in args.leads.split(",")] if args.leads else list(f1.LEADS_S)

    task = POLICIES[args.policy]["task"]
    checkpoint = p1.resolve_checkpoint(args.checkpoint, POLICIES[args.policy]["checkpoint"])
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["ball"] = add_ball(env_cfg, f1, ghost=args.ghost_ball)
    # D64 ①: 전 링크 충돌체 자산으로 바꾼다 (주 지표가 피격률이므로)
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["asset"] = f1.ASSET
    setup["usd_path"] = usd_path            # 실제 사용 자산 (옛 요약은 교체 전 경로를 적었다)
    # D64 ④: 비행 중 리셋이 접촉 기록을 지우지 못하게 넘어짐 종료 항을 끈다.
    # 넘어짐은 같은 규칙(torso_link 접촉 > 1 N)으로 우리가 직접 센다.
    env_cfg.terminations.base_contact = None
    # [확실] 정지 환경 마스크가 켜져 있으면 명령이 스텝 끝에서 0으로 덮인다. 회피 명령을
    # 쓰려면 꺼야 한다. 재표집도 에피소드보다 길게 두어 명령이 바뀌지 않게 한다.
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    args.physics_dt = float(args.physics_dt or f1.PHYSICS_DT_S)     # D71
    if args.physics_dt:
        # 제어 주기(policy_dt)는 그대로 두고 물리 스텝만 줄인다
        env_cfg.sim.dt = float(args.physics_dt)
        env_cfg.decimation = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
        setup["physics_dt_s"] = float(env_cfg.sim.dt)
    # D66: 접촉을 물리 스텝마다 읽는다. 제어 주기는 그대로(같은 동작을 hold 스텝 유지).
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s),
                                   SETTLE_S + 4.0 + OBSERVE_AFTER_S)
    setup["physics_steps_per_decision"] = hold
    setup["contact_sampling"] = "물리 스텝마다 (decimation=1, 동작은 hold 스텝 유지)"
    setup["hit_definition"] = "전신 = 공과의 접촉 > 1 N (D65·D67)"
    setup["aim"] = "루트 + 회전된 국소 오프셋, 선행 보정 없음 (D69)"
    setup["bearing_frame"] = "머리 요 기준 (D103)"
    setup["checkpoint"] = str(p1.resolve_checkpoint(
        args.checkpoint, POLICIES[args.policy]["checkpoint"]))
    setup["pre_registration"] = "docs/plan_dodge.md 5절 (커밋 444354f)"

    out_path = Path(args.out or (PROJECT_ROOT / "reports" / "f1_dodge.json"))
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
        if not f1.contact_sampling_ok(float(wrapped.unwrapped.step_dt),
                                     float(wrapped.unwrapped.sim.cfg.dt)):
            raise RuntimeError("접촉 표본화가 물리 스텝보다 느리다 (D66)")

        rows = []
        for speed in speeds:
            for bearing in bearings:
                for action in actions:
                    for lead in ([None] if action == "none" else leads):
                        if lead is not None and not f1.usable_lead(lead, speed):
                            continue
                        row = one_condition(wrapped, policy, bearing, speed, action,
                                            lead or 0.0, f1, hold)
                        rows.append(row)
                        print(f"  {speed:>4.0f} m/s 방위 {bearing:+.0f}° {action:>4s} "
                              f"선행 {str(row['lead_s']):>4s} -> 피격 {row['n_hit']:>3d}/{row['n_envs']} "
                              f"회피 {row['avoid_rate']:.2f} 넘어짐 {row['fall_rate']:.2f} "
                              f"(옛 표본화 {row['n_hit_policy_boundary_only']})", flush=True)
                        payload = {"stage": "f1", "setup": setup, "rows": rows,
                                   "runtime_s": time.monotonic() - started}
                        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                                       default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[f1] {len(rows)}조건 -> {out_path}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
