"""D439 V2 - GF 카메라 경로에 R0clip 운동층(pose1 · 킥 OFF · 손 자르기 · URDF 2024 토크 한계)을 잇는다.

설정은 `configs/F4_gf_r0clip.yaml` 하나에서 읽는다(D403의 `F3_connectome.yaml`과 분리) `[확실]`.
기존 f3 경로는 이 모듈을 부르지 않으면 **그대로**다 - `f3_capture.py --profile f4_gf_r0clip`,
`DodgeVecEnv(post_reset_hook=...)`, `f4_e1_camera.py`만 이것을 쓴다.

순수 함수(설정 대조 · 한계 대응 · 보정각 선택 규칙)는 CPU 시험(`tests/test_f4_r0clip_profile.py`)으로 묶고,
Isaac 쪽 함수는 실행 중에만 부른다(`apply_env_cfg` · `runtime_checks` · `write_pose1`).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG = PROJECT_ROOT / "configs" / "F4_gf_r0clip.yaml"
FINAL_SEED = 20271119          # [확실] 최종 시드 - 이 경로에서 쓰지 않는다 (사용자 지시)
PROFILE_NAME = "f4_gf_r0clip"

#: [확실] unitree_ros 727e8f84 robots/g1_description/g1.urdf = g1.usd MaxForce (D436 · D437과 같은 표)
EFFORT_URDF2024 = {
    "legs": {".*_hip_yaw_joint": 88.0, ".*_hip_roll_joint": 88.0,
             ".*_hip_pitch_joint": 88.0, ".*_knee_joint": 139.0, "torso_joint": 88.0},
    "feet": {".*_ankle_pitch_joint": 40.0, ".*_ankle_roll_joint": 40.0},
    "arms": {".*_shoulder_pitch_joint": 21.0, ".*_shoulder_roll_joint": 21.0,
             ".*_shoulder_yaw_joint": 21.0, ".*_elbow_pitch_joint": 21.0,
             ".*_elbow_roll_joint": 21.0, ".*_five_joint": 0.7, ".*_three_joint": 0.7,
             ".*_six_joint": 0.7, ".*_four_joint": 0.7, ".*_zero_joint": 0.7,
             ".*_one_joint": 0.7, ".*_two_joint": 0.7},
}


# ------------------------------------------------------------------ 순수 함수 --- #
def load(path: Path = CONFIG) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_effort(name: str, plan: Mapping[str, Mapping[str, float]] = EFFORT_URDF2024) -> float | None:
    """관절 이름 → 한계. 여러 무리에 걸리면 Isaac Lab처럼 **나중** 것이 이긴다 (D437 대응과 같다)."""
    hit = None
    for grp in plan.values():
        for pat, lim in grp.items():
            if re.fullmatch(pat, name):
                hit = float(lim)
    return hit


def profile_problems(cfg: Mapping[str, Any], *, check_files: bool = True,
                     root: Path = PROJECT_ROOT) -> list[str]:
    """설정이 D438에서 고정한 운동층 인터페이스와 같은지 본다. 하나라도 걸리면 실행하지 않는다."""
    p: list[str] = []
    m = cfg.get("motor_layer") or {}
    want = {"controller": "r0clip", "obs_dim": 310, "action_dim": 37, "hand_clip": "on",
            "reset_kick": "off", "effort_limits": "urdf2024", "dodge_command_m_s": 2.0,
            "policy_dt_s": 0.02, "physics_dt_s": 0.00125,
            "checkpoint_sha256": "f7d9a189304af84465f1d500d32eba0cffe17ec98c8e0e11ef22813fd6adc9b9"}
    for k, v in want.items():
        if m.get(k) != v:
            p.append(f"motor_layer.{k} = {m.get(k)!r} (고정값 {v!r})")
    cam = cfg.get("camera") or {}
    if list(cam.get("offset_m") or []) != [0.08, 0.0, 0.05]:
        p.append(f"camera.offset_m = {cam.get('offset_m')!r} (D96 마운트와 다르다)")
    corr = cam.get("pitch_correction_deg")
    for old in (8.2, -3.4):
        if corr is not None and abs(float(corr) - old) < 1e-9 and not cam.get("pitch_correction_source"):
            p.append(f"camera.pitch_correction_deg = {corr} - 이전 제어기 값의 재사용은 금지(D438), "
                     "E1 측정 출처(`pitch_correction_source`)가 있어야 한다")
    if check_files:
        for key, sha_key in (("checkpoint", "checkpoint_sha256"), ("init_pose", "init_pose_sha256")):
            path = root / str(m.get(key))
            if not path.is_file():
                p.append(f"{key} 파일이 없다: {path}")
            elif sha256(path) != m.get(sha_key):
                p.append(f"{key} 해시가 설정과 다르다: {path}")
        jl = root / "reports/f4/f4_joint_limits.json"
        if not jl.is_file() or sha256(jl) != m.get("hand_clip_source_sha256"):
            p.append("손 자르기 경계 파일(reports/f4/f4_joint_limits.json)이 없거나 해시가 다르다")
    return p


def seed_problems(seed: int) -> list[str]:
    return [f"최종 시드 {FINAL_SEED}는 쓰지 않는다"] if int(seed) == FINAL_SEED else []


def correction_for_capture(cfg: Mapping[str, Any], cli_value: float | None) -> float:
    """캡처·폐루프가 쓸 보정각. 설정이 비어 있으면(E1 전) **멈춘다** - 옛 값으로 떨어지지 않는다."""
    if cli_value is not None:
        return float(cli_value)
    corr = (cfg.get("camera") or {}).get("pitch_correction_deg")
    if corr is None:
        raise SystemExit("F4_gf_r0clip.yaml의 camera.pitch_correction_deg가 비어 있다 - E1(D439) 측정 전에는 "
                         "캡처할 수 없다. 쓸기는 scripts/f4_e1_camera.py로 한다 (v1·v5 값으로 떨어지지 않는다)")
    return float(corr)


def single_reset_problems_light(post_joint: Sequence[Sequence[float]], want: Sequence[float],
                                tol: float = 1e-4) -> list[int]:
    """쓴 관절각이 대표 자세와 다른 환경 번호 (가벼운 대조; 전체 관문은 f4_init_pose.single_reset_problems)."""
    return [e for e, row in enumerate(post_joint)
            if max(abs(float(a) - float(b)) for a, b in zip(row, want)) > tol]


def axis_elevation_from_edge(v_edge: float, cam_height_m: float, *, fy: float, cy: float,
                             far_m: float) -> float:
    """바닥 끝(먼 자르기 면 깊이 `far_m`)이 보이는 행 → 광축 고도(도, 위 +).

    카메라 좌표(x 오른쪽, y 아래, z 앞)에서 광축이 고도 e이고 기울기(roll)가 없으면 바닥(높이 0) 점은
    y = (h + z·sin e)/cos e 이고 그 행은 v = cy + fy·(h/z + sin e)/cos e 이다. z = far_m에서 e를 푼다.
    `[확실: 기하]` - 단, 회전(roll)이 없다는 가정은 `[추정]`(행을 가운데 열에서 읽어 영향을 줄인다).
    """
    k = (float(v_edge) - float(cy)) / float(fy)
    a = float(cam_height_m) / float(far_m)
    # k·cos e − sin e = a  →  R·cos(e + φ) = a,  R = √(k²+1), φ = atan2(1, k)
    R = math.hypot(k, 1.0)
    phi = math.atan2(1.0, k)
    e = math.acos(max(-1.0, min(1.0, a / R))) - phi
    return math.degrees(e)


def edge_row_from_elevation(elev_deg: float, cam_height_m: float, *, fy: float, cy: float,
                            far_m: float) -> float:
    e = math.radians(float(elev_deg))
    return float(cy) + float(fy) * (float(cam_height_m) / float(far_m) + math.sin(e)) / math.cos(e)


def horizon_row(elev_deg: float, *, fy: float, cy: float) -> float:
    """참 지평선(무한 원점) 행 = cy + fy·tan(e)."""
    return float(cy) + float(fy) * math.tan(math.radians(float(elev_deg)))


# ------------------------------------------------------------ Isaac 쪽 (실행 중) - #
def apply_env_cfg(env_cfg, cfg: Mapping[str, Any], setup: dict) -> dict:
    """gym.make **전에** 킥 OFF · 손 자르기 · URDF 2024 토크 한계를 env_cfg에 건다 (f4_stand_dodge_eval과 같은 방식)."""
    m = cfg["motor_layer"]
    rec: dict = {"profile": cfg.get("profile"), "config": str(CONFIG.relative_to(PROJECT_ROOT))}
    # 킥 OFF (D428) - 속도 범위만 0으로, 추첨 순서는 그대로
    term = env_cfg.events.reset_base
    before = {k: tuple(v) for k, v in term.params["velocity_range"].items()}
    term.params["velocity_range"] = {k: (0.0, 0.0) for k in before}
    rec["reset_kick"] = {"mode": "off", "registered_default": {k: list(v) for k, v in before.items()}}
    # 손 자르기 (D418 §1)
    from scripts import f4_joint_limits as jl

    limits = jl.load()
    clip_cfg = {name: tuple(float(v) for v in bounds) for name, bounds in limits["hand_clip_cfg"].items()}
    if len(clip_cfg) != 14:
        raise SystemExit(f"자르기 경계가 손 14개가 아니다: {len(clip_cfg)}")
    bad = jl.rounded_bound_problems({k: list(v) for k, v in clip_cfg.items()}, limits["joints"])
    if bad:
        raise SystemExit("자르기 경계에 흠이 있다:\n  " + "\n  ".join(bad))
    env_cfg.actions.joint_pos.clip = clip_cfg
    rec["hand_clip"] = {"mode": "on", "joints": len(clip_cfg)}
    # URDF 2024 토크 한계 (D437)
    acts = env_cfg.scene.robot.actuators
    rec["effort_limits"] = {"mode": "urdf2024",
                            "before": {g: (v if not isinstance(v, dict) else dict(v))
                                       for g, v in ((g, acts[g].joint_effort_limit) for g in acts)},
                            "after": EFFORT_URDF2024}
    for g, lim in EFFORT_URDF2024.items():
        acts[g].joint_effort_limit = dict(lim)
    setup["r0clip_profile"] = rec
    return rec


def runtime_checks(u, robot, cfg: Mapping[str, Any], checkpoint_path: Path) -> dict:
    """gym.make 뒤 · 첫 스텝 전 관문: 관측·행동 차원 · 체크포인트 해시 · 손 자르기 · 솔버 토크 한계."""
    import torch
    import warp as wp
    from isaaclab_newton.physics.newton_manager import NewtonManager

    from scripts.f1_dodge import _as_torch

    m = cfg["motor_layer"]
    p: list[str] = []
    obs_dim = int(sum(u.observation_manager.group_obs_dim["policy"]))
    act_dim = int(u.action_manager.total_action_dim)
    if obs_dim != int(m["obs_dim"]):
        p.append(f"관측 {obs_dim} ≠ {m['obs_dim']}")
    if act_dim != int(m["action_dim"]):
        p.append(f"행동 {act_dim} ≠ {m['action_dim']}")
    if sha256(checkpoint_path) != m["checkpoint_sha256"]:
        p.append("체크포인트 해시가 다르다")
    term = u.action_manager.get_term("joint_pos")
    nclip = 0 if getattr(term.cfg, "clip", None) is None else len(term.cfg.clip)
    if nclip != 14:
        p.append(f"손 자르기 관절 {nclip} ≠ 14")
    names = list(robot.joint_names)
    solver = NewtonManager._solver
    nmodel = solver.model
    j2d = wp.to_torch(solver.mjc_jnt_to_newton_dof)
    j2d = j2d if j2d.dim() == 2 else j2d.unsqueeze(0)
    qd_start = nmodel.joint_qd_start.numpy()
    labels = list(nmodel.joint_label)
    dof_to_name = {int(qd_start[j]): labels[j].rsplit("/", 1)[-1] for j in range(len(labels))}
    mj_name = {}
    for k in range(j2d.shape[1]):
        d = int(j2d[0, k])
        if d >= 0 and d in dof_to_name:
            mj_name[dof_to_name[d]] = k
    missing = [nm for nm in names if nm not in mj_name]
    solver_lim = {}
    if missing:
        p.append(f"솔버 관절 대응 실패: {missing[:5]}")
    else:
        afr = wp.to_torch(solver.mjw_model.jnt_actfrcrange)
        afr = afr if afr.dim() == 3 else afr.unsqueeze(0)
        idx = torch.tensor([mj_name[nm] for nm in names], device=afr.device).long()
        lim = afr[:, idx, 1]
        lab = _as_torch(robot.data.joint_effort_limits)
        lab = lab if lab.dim() == 2 else lab.unsqueeze(0)
        if float((lim - lab[: lim.shape[0]].to(lim.device)).abs().max()) > 1e-3:
            p.append("솔버 actfrcrange ≠ Isaac Lab 한계")
        want = torch.tensor([expected_effort(nm) for nm in names], device=lim.device)
        if float((lim - want).abs().max()) > 1e-4:
            p.append("솔버 한계 ≠ urdf2024 표")
        solver_lim = {nm: float(lim[0, j]) for j, nm in enumerate(names)}
    rec = {"obs_dim": obs_dim, "action_dim": act_dim, "hand_clip_joints": nclip,
           "solver_effort_limits": solver_lim, "problems": p}
    if p:
        raise SystemExit("R0clip 프로필 관문 실패 - 스텝 전에 멈춘다:\n  " + "\n  ".join(p))
    return rec


def capture_light(u, robot, feet_body_ids: Sequence[int]) -> dict:
    """`f4_init_pose.single_reset_problems`가 읽는 칸만 담은 상태 스냅숏."""
    import torch

    from scripts.f1_dodge import _as_torch

    def rows(t):
        return [[float(v) for v in r] for r in t.tolist()]
    tilt = torch.rad2deg(torch.arccos((-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1, 1)))
    fpos = _as_torch(robot.data.body_pos_w)[:, list(feet_body_ids)]
    last = getattr(u.action_manager, "action", None)
    return {"joint_names": list(robot.joint_names),
            "joint_pos": rows(_as_torch(robot.data.joint_pos)),
            "joint_vel": rows(_as_torch(robot.data.joint_vel)),
            "root": [{"pos": p, "quat": q, "lin_vel": lv, "ang_vel": av, "tilt_deg": float(t)}
                     for p, q, lv, av, t in zip(rows(_as_torch(robot.data.root_pos_w)),
                                                rows(_as_torch(robot.data.root_quat_w)),
                                                rows(_as_torch(robot.data.root_lin_vel_w)),
                                                rows(_as_torch(robot.data.root_ang_vel_w)),
                                                tilt.tolist())],
            "feet": [{"height_m": [float(f[2]) for f in row]} for row in fpos.tolist()],
            "action": None if last is None else rows(_as_torch(last))}


def write_pose1(u, robot, env_cfg, cfg: Mapping[str, Any], physics_dt: float) -> dict:
    """리셋 **직후 · 첫 스텝 전**에 pose1(D427 single_reset)을 모든 환경에 쓰고 관문을 건다."""
    import torch

    from scripts import f4_init_pose as ipm

    pose_file = json.loads((PROJECT_ROOT / cfg["motor_layer"]["init_pose"]).read_text(encoding="utf-8"))
    if pose_file.get("mode") != "single_reset":
        raise SystemExit("pose1 파일이 single_reset이 아니다")
    pose, ref = pose_file["pose"], [float(v) for v in pose_file["foot_height_ref_m"]]
    body = list(robot.body_names)
    feet_ids = [body.index(b) for b in body if b.endswith("ankle_roll_link")]
    pre = capture_light(u, robot, feet_ids)
    kick = ipm.kick_off_problems(pre["root"])
    if kick:
        raise SystemExit("킥 OFF인데 리셋 직후 몸통 속도가 0이 아니다:\n  " + "\n  ".join(kick))
    default_z = float(env_cfg.scene.robot.init_state.pos[2])
    w = ipm.single_reset_rows(pose, pre["joint_names"], pre["root"], default_z)
    n, dev = u.num_envs, u.device
    ids = torch.arange(n, device=dev, dtype=torch.long)
    robot.write_root_pose_to_sim_index(root_pose=torch.tensor(w["root_pose"], device=dev), env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.tensor(w["root_vel"], device=dev), env_ids=ids)
    robot.write_joint_position_to_sim_index(position=torch.tensor(w["joint_pos"], device=dev), env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.tensor(w["joint_vel"], device=dev), env_ids=ids)
    u.scene.update(physics_dt)
    post = capture_light(u, robot, feet_ids)
    problems = ipm.single_reset_problems(pre, post, pose, ref, default_z)
    if problems:
        raise SystemExit("pose1 쓰기 관문 실패 - 스텝 전에 멈춘다:\n  " + "\n  ".join(problems))
    return {"n_envs": n, "gate_problems": problems, "pose_name": pose_file.get("name"),
            "foot_height_ref_m": ref,
            "min_foot_height_m": min(min(r["height_m"]) for r in post["feet"])}
