"""F-1 조준 검증: **로봇 없이** 고정 상자 하나만 두고 공을 쏜다.

로봇의 흔들림·팔 가림을 빼고 **발사 기하와 중력 보정만** 본다.
상자는 `g1.usd`의 몸통 충돌체와 같은 크기(0.170 x 0.256 x 0.347)이고, 서 있는 로봇의
몸통 충돌체 중심과 같은 높이에 둔다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_static_target.py --gravity off
    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_static_target.py --gravity on
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 서 있는 로봇의 몸통 충돌체 중심 높이 (루트 0.603 + 국소 0.147을 22.6° 기울인 값에 가깝다)
TARGET_HEIGHT_M = 0.74


def main(argv=None) -> int:
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="고정 상자 조준 검증 (로봇 없음)")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--speeds", default="5,10,15")
    parser.add_argument("--gravity", choices=("on", "off"), default="off")
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg

    from scripts import f1_logic as f1

    @sim_utils.configclass if False else (lambda c: c)
    class _unused:  # noqa: D401 - configclass 데코레이터를 쓰지 않기 위한 자리
        pass

    from isaaclab.utils import configclass

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
        light = AssetBaseCfg(prim_path="/World/light",
                             spawn=sim_utils.DomeLightCfg(intensity=2000.0))
        # 접촉 센서는 **강체 + 접촉 리포터**가 있어야 붙는다. 움직이지 않게 kinematic으로 둔다.
        target = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Target",
            spawn=sim_utils.CuboidCfg(
                size=f1.HIT_COLLIDERS[0]["size"],
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                activate_contact_sensors=True,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.5, 0.9)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, TARGET_HEIGHT_M)),
        )
        ball = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Ball",
            spawn=sim_utils.SphereCfg(
                radius=f1.BALL_RADIUS_M,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=f1.BALL_MASS_KG),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.35, 0.1)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(50.0, 50.0, 1.0)),
        )
        contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Target", history_length=3)

    scene_cfg = SceneCfg(num_envs=args.num_envs, env_spacing=8.0)
    sim_cfg = sim_utils.SimulationCfg(dt=0.005)
    rows = []
    with launch_simulation(sim_cfg, args):
        import torch
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        ball, contact = scene["ball"], scene["contact"]
        gravity_on = args.gravity == "on"
        dt = float(sim_cfg.dt)

        for speed in [float(x) for x in args.speeds.split(",")]:
            flight = f1.flight_time(speed)
            steps = int(round((flight + 0.5) / dt))
            origins = scene.env_origins
            aim = origins.clone()
            aim[:, 2] = TARGET_HEIGHT_M
            state = ball.data.default_root_state.clone()
            state[:, 0] = aim[:, 0] + f1.LAUNCH_DISTANCE_M
            state[:, 1] = aim[:, 1]
            state[:, 2] = aim[:, 2]
            state[:, 3] = 1.0
            state[:, 4:7] = 0.0
            state[:, 7] = -float(speed)
            state[:, 8] = 0.0
            state[:, 9] = 0.5 * 9.81 * flight if gravity_on else 0.0
            state[:, 10:13] = 0.0
            ball.write_root_state_to_sim(state)
            ball.reset()
            hit = torch.zeros(args.num_envs, dtype=torch.bool, device=sim.device)
            closest = torch.full((args.num_envs,), 1e9, device=sim.device)
            for step in range(steps):
                if not gravity_on:
                    # 중력을 끄는 대신 매 스텝 수직 속도를 0으로 유지한다
                    vel = ball.data.root_vel_w.clone()
                    vel[:, 2] = 0.0
                    ball.write_root_velocity_to_sim(vel)
                scene.write_data_to_sim()
                sim.step()
                scene.update(dt)
                force = torch.linalg.norm(contact.data.net_forces_w, dim=-1).squeeze(-1)
                hit |= force > 1.0
                closest = torch.minimum(closest, torch.linalg.norm(
                    ball.data.root_pos_w - aim, dim=-1))
            rows.append({"speed_m_s": speed, "gravity": args.gravity,
                         "n_envs": args.num_envs, "n_hit": int(hit.sum()),
                         "closest_to_aim_m": {"mean": float(closest.mean()),
                                              "min": float(closest.min())},
                         "flight_s": flight})
            print(f"  {speed:>5.1f} m/s 중력 {args.gravity} -> 피격 {int(hit.sum())}/{args.num_envs} "
                  f"| 조준까지 최소 {float(closest.min()):.3f} m", flush=True)

    out = Path(args.out or (PROJECT_ROOT / "reports" / f"f1_static_{args.gravity}.json"))
    out.write_text(json.dumps({"stage": "f1_static", "rows": rows,
                               "target_size_m": list(f1.HIT_COLLIDERS[0]["size"]),
                               "target_height_m": TARGET_HEIGHT_M,
                               "note": "[확실] 로봇 없이 고정 상자만. 기대값은 전 환경 피격."},
                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[static] -> {out}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
