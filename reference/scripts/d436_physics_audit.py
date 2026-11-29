"""D436 - G1 물리 정확도 감사 (CPU · 읽기 전용). 자산·정책·결과를 바꾸지 않는다.

읽는 것
  data/raw/isaac/g1/Robots/Unitree/G1/{g1,g1_minimal}.usd  - USD 물리 스키마(질량·관성·관절·구동·충돌·재질)
  Newton `ModelBuilder.add_usd` (device="cpu")             - Newton이 실제로 해석한 질량·관성·관절·형상
  Isaac Lab `G1_CFG`(isaaclab_assets/robots/unitree.py)     - 구동기 덮어쓰기(Kp·Kd·토크 한계·armature)
  reports/*                                                  - 기존 실행이 적은 토크·한계 기록

    CUDA_VISIBLE_DEVICES= env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python \
        scripts/d436_physics_audit.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = ROOT / "data/raw/isaac/g1/Robots/Unitree/G1"
OUT = ROOT / "reports/d436"


def usd_audit(path: Path) -> dict:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    st = Usd.Stage.Open(str(path))
    rng = list(st.Traverse(Usd.TraverseInstanceProxies()))
    links, joints, colliders, materials = {}, [], [], {}
    for p in rng:
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            m = UsdPhysics.MassAPI(p)
            g = lambda a: (a.Get() if a and a.HasAuthoredValue() else None)  # noqa: E731
            com = g(m.GetCenterOfMassAttr())
            dia = g(m.GetDiagonalInertiaAttr())
            pax = g(m.GetPrincipalAxesAttr())
            links[p.GetName()] = {
                "mass_kg": g(m.GetMassAttr()), "density": g(m.GetDensityAttr()),
                "com_m": None if com is None else [float(v) for v in com],
                "diag_inertia_kgm2": None if dia is None else [float(v) for v in dia],
                "principal_axes_wxyz": None if pax is None else
                [float(pax.GetReal())] + [float(v) for v in pax.GetImaginary()],
                "has_mass_api": p.HasAPI(UsdPhysics.MassAPI)}
    for p in rng:
        if not p.IsA(UsdPhysics.Joint):
            continue
        row = {"name": p.GetName(), "type": p.GetTypeName()}
        if p.IsA(UsdPhysics.RevoluteJoint):
            J = UsdPhysics.RevoluteJoint(p)
            row["lower_deg"], row["upper_deg"] = J.GetLowerLimitAttr().Get(), J.GetUpperLimitAttr().Get()
            row["axis"] = J.GetAxisAttr().Get()
            d = UsdPhysics.DriveAPI.Get(p, "angular")
            if d:
                row["usd_drive"] = {k: (getattr(d, f"Get{k}Attr")().Get()
                                        if getattr(d, f"Get{k}Attr")() else None)
                                    for k in ("Stiffness", "Damping", "MaxForce", "Type")}
            for a in p.GetAttributes():
                n = a.GetName()
                if any(k in n.lower() for k in ("maxjointvelocity", "armature", "friction",
                                                 "jointvelocity")) and a.HasAuthoredValue():
                    row[n] = a.Get()
        joints.append(row)
    for p in rng:
        if p.HasAPI(UsdPhysics.CollisionAPI):
            approx = None
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                approx = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
            mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
            colliders.append({"path": str(p.GetPath()), "type": p.GetTypeName(),
                              "approximation": approx,
                              "physics_material": str(mat.GetPath()) if mat else None})
        if p.HasAPI(UsdPhysics.MaterialAPI):
            M = UsdPhysics.MaterialAPI(p)
            materials[str(p.GetPath())] = {
                "static_friction": M.GetStaticFrictionAttr().Get(),
                "dynamic_friction": M.GetDynamicFrictionAttr().Get(),
                "restitution": M.GetRestitutionAttr().Get()}
    art = [str(p.GetPath()) for p in rng if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    self_col = {}
    for p in rng:
        for a in p.GetAttributes():
            if "selfcollision" in a.GetName().lower() and a.HasAuthoredValue():
                self_col[str(p.GetPath()) + "." + a.GetName()] = a.Get()
    masses = [v["mass_kg"] for v in links.values() if v["mass_kg"] is not None]
    return {"file": str(path.relative_to(ROOT)), "links": links, "n_links": len(links),
            "links_with_mass": len(masses), "total_mass_kg": float(sum(masses)),
            "joints": joints, "n_revolute": sum(j["type"] == "PhysicsRevoluteJoint"
                                                for j in joints),
            "colliders": colliders, "n_colliders": len(colliders),
            "colliders_by_link": _by_link(colliders), "physics_materials": materials,
            "articulation_roots": art, "self_collision_attrs": self_col,
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(st),
            "kg_per_unit": UsdPhysics.GetStageKilogramsPerUnit(st)}


def _by_link(cols):
    out = {}
    for c in cols:
        link = c["path"].split("/")[2]
        out.setdefault(link, []).append(c["type"] + ("" if not c["approximation"]
                                                     else f"({c['approximation']})"))
    return out


def newton_audit(path: Path) -> dict:
    import warp as wp

    wp.config.quiet = True
    import newton

    b = newton.ModelBuilder()
    b.add_usd(str(path))
    m = b.finalize(device="cpu")
    labels = list(m.body_label)
    mass = m.body_mass.numpy()
    com = m.body_com.numpy()
    inertia = m.body_inertia.numpy()
    jl = list(m.joint_label)
    jt = m.joint_type.numpy()
    qd_start = m.joint_qd_start.numpy()
    out = {"bodies": {}, "joints": [], "shapes": {}}
    for i, lb in enumerate(labels):
        out["bodies"][lb.rsplit("/", 1)[-1]] = {
            "mass_kg": float(mass[i]), "com_m": [float(v) for v in com[i]],
            "inertia_kgm2": np.asarray(inertia[i]).reshape(3, 3).round(8).tolist()}
    arr = {k: getattr(m, k).numpy() for k in ("joint_armature", "joint_friction",
                                              "joint_effort_limit", "joint_velocity_limit",
                                              "joint_target_ke", "joint_target_kd",
                                              "joint_limit_lower", "joint_limit_upper")}
    for j, lb in enumerate(jl):
        if int(jt[j]) != int(newton.JointType.REVOLUTE):
            continue
        k = int(qd_start[j])
        out["joints"].append({"name": lb.rsplit("/", 1)[-1],
                              **{n: float(a[k]) for n, a in arr.items()}})
    mu = m.shape_material_mu.numpy()
    sb = m.shape_body.numpy()
    sl = list(m.shape_label)
    for s in range(m.shape_count):
        body = labels[sb[s]].rsplit("/", 1)[-1] if sb[s] >= 0 else "world"
        out["shapes"].setdefault(body, []).append({"label": sl[s].rsplit("/", 1)[-1],
                                                   "type": int(m.shape_type.numpy()[s]),
                                                   "mu": float(mu[s])})
    out["total_mass_kg"] = float(mass.sum())
    out["n_bodies"] = len(labels)
    return out


def lab_actuators() -> dict:
    """Isaac Lab G1_CFG 구동기 묶음(소스 그대로 정규식 → 값). 실행이 실제로 쓴 값이다."""
    from isaaclab_assets.robots.unitree import G1_CFG, G1_MINIMAL_CFG

    out = {}
    for name, act in G1_CFG.actuators.items():
        out[name] = {"joint_names_expr": list(act.joint_names_expr),
                     "joint_effort_limit": act.joint_effort_limit,
                     "velocity_limit": getattr(act, "velocity_limit", None),
                     "joint_velocity_limit": getattr(act, "joint_velocity_limit", None),
                     "stiffness": act.stiffness, "damping": act.damping,
                     "armature": act.armature, "friction": getattr(act, "friction", None),
                     "class": type(act).__name__}
    return {"actuators": out, "soft_joint_pos_limit_factor": G1_CFG.soft_joint_pos_limit_factor,
            "articulation_props": [str(x) for x in (G1_CFG.spawn.articulation_props or [])],
            "minimal_same_actuators": G1_MINIMAL_CFG.actuators.keys() == G1_CFG.actuators.keys()}


def resolve(value, joint):
    if isinstance(value, dict):
        for pat, v in value.items():
            if re.fullmatch(pat, joint):
                return v
        return None
    return value


def per_joint_table(lab, usd_joints, newton_joints):
    nj = {j["name"]: j for j in newton_joints}
    rows = []
    for j in usd_joints:
        if j["type"] != "PhysicsRevoluteJoint":
            continue
        name = j["name"]
        grp = next((g for g, a in lab["actuators"].items()
                    if any(re.fullmatch(p, name) for p in a["joint_names_expr"])), None)
        a = lab["actuators"].get(grp, {})
        rows.append({"joint": name, "group": grp,
                     "kp": resolve(a.get("stiffness"), name),
                     "kd": resolve(a.get("damping"), name),
                     "effort_limit_nm": resolve(a.get("joint_effort_limit"), name),
                     "armature": resolve(a.get("armature"), name),
                     "lower_deg": j.get("lower_deg"), "upper_deg": j.get("upper_deg"),
                     "usd_drive": j.get("usd_drive"),
                     "usd_extra": {k: v for k, v in j.items() if k.startswith("physx")},
                     "newton_import": nj.get(name)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"usd": {}, "newton": {}}
    for f in ("g1.usd", "g1_minimal.usd"):
        rep["usd"][f] = usd_audit(ASSET_DIR / f)
        try:
            rep["newton"][f] = newton_audit(ASSET_DIR / f)
        except Exception as e:          # noqa: BLE001
            rep["newton"][f] = {"error": repr(e)[:400]}
    rep["isaaclab_g1_cfg"] = lab_actuators()
    rep["per_joint"] = per_joint_table(rep["isaaclab_g1_cfg"], rep["usd"]["g1.usd"]["joints"],
                                       rep["newton"]["g1.usd"].get("joints", []))
    (OUT / "d436_physics_audit.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1,
                                                            default=str))
    u, n = rep["usd"]["g1.usd"], rep["newton"]["g1.usd"]
    print("g1.usd total mass", u["total_mass_kg"], "links", u["n_links"], "rev", u["n_revolute"],
          "colliders", u["n_colliders"], "| newton total", n.get("total_mass_kg"))
    um = rep["usd"]["g1_minimal.usd"]
    print("minimal total", um["total_mass_kg"], "colliders", um["n_colliders"],
          "| newton", rep["newton"]["g1_minimal.usd"].get("total_mass_kg"))


if __name__ == "__main__":
    main()
