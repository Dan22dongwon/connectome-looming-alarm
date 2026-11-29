"""D434 - G1 실제 외형(g1.usd 시각 메시 43개)을 D431 시뮬레이션 상태에 붙이는 방법 조사 (CPU만).

물리·자산·정책을 건드리지 않는다. 읽는 것:
  data/raw/isaac/g1/Robots/Unitree/G1/g1.usd      (관절 정의·시각/충돌 메시, 읽기 전용)
  reports/video_d431/f4_video_d431_P.json         (D431 실행의 env 366 상태 스냅숏: 리셋 직후·34.5 s)

하는 일:
  1. USD 관절 정의(부모·자식·localPos/Rot·축)로 순운동학(FK)을 짠다.
  2. 스냅숏의 몸통 자세 + 관절각 37개로 링크 44개의 월드 자세를 계산하고,
     **시뮬레이터가 기록한 발 위치·자세**와 맞댄다 (본체·발 연결 검사).
  3. 저작(USD) 자세에서 FK가 USD 자체의 링크 변환을 재현하는지 본다 (손 포함 전 링크).
  4. 링크마다 시각 메시와 충돌 메시의 경계 상자 중심 차를 잰다 (외형이 물리 형상과 같은 곳에 있나).
  5. 정지 자세 미리보기 PNG를 CPU 래스터로 그린다 (GPU 쓰지 않음).

    env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/d434_g1_visual_check.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
USD = ROOT / "data/raw/isaac/g1/Robots/Unitree/G1/g1.usd"
RUN = ROOT / "reports/video_d431/f4_video_d431_P.json"
OUT = ROOT / "reports/video_d434"
ENV = 366
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


# ---------------------------------------------------------------- 수학 -------- #
def quat_wxyz_to_R(w, x, y, z):
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def T(R=None, p=None):
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    if p is not None:
        M[:3, 3] = p
    return M


def axis_angle(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# ---------------------------------------------------------------- USD 읽기 ---- #
def load_usd():
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    st = Usd.Stage.Open(str(USD))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    def world(prim):
        m = cache.GetLocalToWorldTransform(prim)
        return np.array(m).T          # Gf는 행벡터 규약 → 열벡터로 바꾼다

    links = {}
    for p in st.Traverse(Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            links[p.GetName()] = {"path": str(p.GetPath()), "authored_w": world(p)}
    joints = []
    for p in st.Traverse(Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdPhysics.Joint):
            continue
        J = UsdPhysics.Joint(p)
        b0 = J.GetBody0Rel().GetTargets()
        b1 = J.GetBody1Rel().GetTargets()
        if not b0 or not b1:
            continue

        def frame(pos, rot):
            q = rot if rot is not None else Gf.Quatf(1, 0, 0, 0)
            im = q.GetImaginary()
            return T(quat_wxyz_to_R(q.GetReal(), im[0], im[1], im[2]),
                     np.array(pos if pos is not None else (0, 0, 0), float))

        kind = p.GetTypeName()
        axis = None
        if kind == "PhysicsRevoluteJoint":
            ax = UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get()
            axis = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[ax]
        joints.append({"name": p.GetName(), "kind": kind,
                       "parent": b0[0].name, "child": b1[0].name, "axis": axis,
                       "F0": frame(J.GetLocalPos0Attr().Get(), J.GetLocalRot0Attr().Get()),
                       "F1": frame(J.GetLocalPos1Attr().Get(), J.GetLocalRot1Attr().Get())})

    def meshes(kind):
        out = {}
        for p in st.Traverse(Usd.TraverseInstanceProxies()):
            path = str(p.GetPath())
            if p.GetTypeName() != "Mesh":
                continue
            # 발 충돌체는 `/collisions/` 밑이 아니라 `/g1/*_ankle_roll_link/Cube`(Mesh,
            # CollisionAPI, 보이지 않음)다 - 충돌 쪽은 CollisionAPI로도 고른다
            is_col = "/collisions/" in path or p.HasAPI(UsdPhysics.CollisionAPI)
            if (kind == "collisions") != is_col or (kind == "visuals"
                                                     and "/visuals/" not in path):
                continue
            a = p.GetParent()
            while a and a.GetName() not in links:
                a = a.GetParent()
            if not a:
                continue
            link = a.GetName()
            m = UsdGeom.Mesh(p)
            pts = np.array(m.GetPointsAttr().Get(), float)
            counts = np.array(m.GetFaceVertexCountsAttr().Get())
            idx = np.array(m.GetFaceVertexIndicesAttr().Get())
            tris, k = [], 0
            for c in counts:            # 다각형 → 삼각형 부채꼴
                for j in range(1, c - 1):
                    tris.append((idx[k], idx[k + j], idx[k + j + 1]))
                k += c
            Mw = world(p)
            rel = np.linalg.inv(links[link]["authored_w"]) @ Mw   # 링크 기준 메시 변환
            color = (0.7, 0.7, 0.7)
            mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
            if mat:
                for sh in mat.GetPrim().GetChildren():
                    for name in ("diffuse_color_constant", "diffuseColor"):
                        a = sh.GetAttribute(f"inputs:{name}")
                        if a and a.Get() is not None:
                            color = tuple(float(v) for v in a.Get())
            dc = m.GetDisplayColorAttr().Get()
            if dc and color == (0.7, 0.7, 0.7):
                color = tuple(float(v) for v in dc[0])
            out.setdefault(link, []).append({"pts": pts, "tris": np.array(tris),
                                             "rel": rel, "color": color})
        return out

    return links, joints, meshes("visuals"), meshes("collisions")


# ---------------------------------------------------------------- FK ---------- #
def fk(links, joints, root_w, qmap, root="pelvis"):
    pose = {root: root_w}
    pending = list(joints)
    while pending:
        rest = []
        for j in pending:
            if j["parent"] not in pose:
                rest.append(j)
                continue
            Rq = np.eye(4)
            if j["axis"] is not None:
                Rq = T(axis_angle(j["axis"], qmap.get(j["name"], 0.0)))
            pose[j["child"]] = pose[j["parent"]] @ j["F0"] @ Rq @ np.linalg.inv(j["F1"])
        if len(rest) == len(pending):
            raise SystemExit(f"FK가 닿지 않는 관절: {[j['name'] for j in rest]}")
        pending = rest
    return pose


def world_tris(meshes, pose):
    V, F, C = [], [], []
    off = 0
    for link, items in meshes.items():
        for it in items:
            M = pose[link] @ it["rel"]
            p = (M[:3, :3] @ it["pts"].T).T + M[:3, 3]
            V.append(p)
            F.append(it["tris"] + off)
            C.append(np.repeat([it["color"]], len(it["tris"]), axis=0))
            off += len(p)
    return np.vstack(V), np.vstack(F), np.vstack(C)


def centroid(meshes, link, pose):
    pts = []
    for it in meshes.get(link, []):
        M = pose[link] @ it["rel"]
        pts.append((M[:3, :3] @ it["pts"].T).T + M[:3, 3])
    if not pts:
        return None
    p = np.vstack(pts)
    return (p.min(0) + p.max(0)) / 2


# ---------------------------------------------------------------- 래스터 ------ #
def render(V, F, C, eye, target, w=640, h=720, fov_deg=32.0, title=""):
    """CPU 평면 음영 래스터 (깊이 정렬 화가 알고리즘). 물리와 무관한 그림일 뿐이다."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = V - eye
    x, y, z = rel @ right, rel @ up, rel @ fwd
    f = (h / 2) / np.tan(np.radians(fov_deg) / 2)
    u, v = w / 2 + f * x / z, h / 2 - f * y / z
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    nn = np.linalg.norm(n, axis=1) + 1e-12
    n /= nn[:, None]
    light = -fwd + 0.6 * up
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    depth = z[F].mean(1)
    order = np.argsort(-depth)
    img = Image.new("RGB", (w, h), (226, 230, 236))
    d = ImageDraw.Draw(img)
    # 바닥 격자 (z = 0)
    for gx in np.arange(-3, 3.01, 0.25):
        for seg in (((gx, -3, 0), (gx, 3, 0)), ((-3, gx, 0), (3, gx, 0))):
            P = np.array(seg) + np.array([target[0], target[1], 0]) * [1, 1, 0]
            r = P - eye
            zz = r @ fwd
            if (zz <= 0.05).any():
                continue
            d.line([(w / 2 + f * (r[k] @ right) / zz[k], h / 2 - f * (r[k] @ up) / zz[k])
                    for k in range(2)], fill=(200, 205, 212))
    uu, vv = u[F], v[F]
    for t in order:
        if z[F[t]].min() <= 0.05:
            continue
        col = tuple(int(255 * min(1.0, C[t][k] * shade[t])) for k in range(3))
        d.polygon([(uu[t, 0], vv[t, 0]), (uu[t, 1], vv[t, 1]), (uu[t, 2], vv[t, 2])], fill=col)
    if title:
        d.rectangle((0, 0, w, 34), fill=(0, 0, 0))
        d.text((10, 5), title, font=ImageFont.truetype(FONT, 18, index=1), fill=(255, 255, 255))
    return img


# ---------------------------------------------------------------- main -------- #
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    links, joints, vis, col = load_usd()
    run = json.loads(RUN.read_text(encoding="utf-8"))
    report = {"usd": str(USD.relative_to(ROOT)), "env": ENV, "links": len(links),
              "joints_revolute": sum(j["axis"] is not None for j in joints),
              "joints_fixed": sum(j["axis"] is None for j in joints),
              "visual_links": len(vis), "collision_links": len(col),
              "visual_triangles": int(sum(len(i["tris"]) for v in vis.values() for i in v))}

    # (3) 저작 자세 재현: pelvis 저작 변환에서 시작해 관절각 0으로 FK → USD 링크 변환과 맞댄다
    pose0 = fk(links, joints, links["pelvis"]["authored_w"], {})
    errs = {k: (float(np.linalg.norm(pose0[k][:3, 3] - links[k]["authored_w"][:3, 3])),
                rot_angle_deg(pose0[k][:3, :3], links[k]["authored_w"][:3, :3]))
            for k in links if k in pose0}
    report["authored_pose_fk"] = {
        "links_reached": len(errs), "links_total": len(links),
        "max_pos_err_m": max(e[0] for e in errs.values()),
        "max_rot_err_deg": max(e[1] for e in errs.values()),
        "unreached": sorted(set(links) - set(pose0))}

    # (4) 시각 대 충돌 경계 상자 중심 차 (저작 자세)
    diffs = {}
    for link in sorted(set(vis) & set(col)):
        a, b = centroid(vis, link, pose0), centroid(col, link, pose0)
        diffs[link] = float(np.linalg.norm(a - b))
    report["visual_vs_collision_bbox_center_m"] = {
        "links_compared": len(diffs), "median": float(np.median(list(diffs.values()))),
        "max": max(diffs.values()), "max_link": max(diffs, key=diffs.get),
        "links_visual_only": sorted(set(vis) - set(col)),
        "note": ("충돌 형상은 단순화돼 있어 0이 아니다 - 큰 값(> 5 cm)만 '어긋남' 후보로 본다"),
        "per_link": {k: round(v, 4) for k, v in diffs.items()}}

    # (2) D431 스냅숏으로 FK → 시뮬레이터가 기록한 발 자세와 맞댄다
    snaps = {}
    for side in ("left", "right"):
        sn = run["sds"][side]["snapshot"]
        for tag in ("post_reset", "end"):
            s = sn[tag]
            names = s["joint_names"]
            q = dict(zip(names, s["joint_pos"][ENV]))
            r = s["root"][ENV]
            qx, qy, qz, qw = r["quat"]            # 규약 xyzw (스냅숏에 적힌 대로)
            root_w = T(quat_wxyz_to_R(qw, qx, qy, qz), np.array(r["pos"], float))
            pose = fk(links, joints, root_w, q)
            feet = s["feet"][ENV]["pos_w"]
            fq = s["foot_quat_w"][ENV]
            rows = []
            for k, link in enumerate(("left_ankle_roll_link", "right_ankle_roll_link")):
                fx, fy, fz, fw = fq[k]
                rows.append({"link": link,
                             "pos_err_m": float(np.linalg.norm(pose[link][:3, 3]
                                                               - np.array(feet[k]))),
                             "rot_err_deg": rot_angle_deg(pose[link][:3, :3],
                                                          quat_wxyz_to_R(fw, fx, fy, fz))})
            # 시각 메시 최저점 (바닥 관통/부유 확인)
            Vw, Fw, Cw = world_tris(vis, pose)
            foot_min = []
            for link in ("left_ankle_roll_link", "right_ankle_roll_link"):
                Vl, _, _ = world_tris({link: vis[link]}, pose)
                foot_min.append(float(Vl[:, 2].min()))
            Vc, _, _ = world_tris({k: col[k] for k in ("left_ankle_roll_link",
                                                      "right_ankle_roll_link") if k in col},
                                  pose)
            snaps[f"{side}_{tag}"] = {
                "t_s": s["t_s"], "feet_vs_sim": rows,
                "visual_foot_min_z_m": foot_min,
                "collision_foot_min_z_m": float(Vc[:, 2].min()) if len(Vc) else None,
                "hand_joints_q": {n: round(q[n], 4) for n in names
                                  if any(k in n for k in ("_zero_", "_one_", "_two_",
                                                          "_three_", "_four_", "_five_",
                                                          "_six_"))}}
            if tag == "post_reset" and side == "left" or tag == "end":
                yaw = np.arctan2(root_w[1, 0], root_w[0, 0])
                c = root_w[:3, 3]
                fwd = np.array([np.cos(yaw), np.sin(yaw), 0])
                left = np.array([-np.sin(yaw), np.cos(yaw), 0])
                tgt = c + np.array([0, 0, -0.15])
                views = {"front": tgt + 3.0 * fwd + [0, 0, 0.35],
                         "side": tgt + 3.0 * left + [0, 0, 0.35],
                         "feet": c + 0.9 * fwd + 0.6 * left + np.array([0, 0, -0.45])}
                panels = []
                for vname, eye in views.items():
                    tg = tgt if vname != "feet" else np.array([c[0], c[1], 0.08])
                    panels.append(render(Vw, Fw, Cw, eye, tg,
                                         fov_deg=32 if vname != "feet" else 40,
                                         title=f"{side} · t={s['t_s']} s · {vname}"))
                sheet = Image.new("RGB", (640 * 3, 720))
                for i, pnl in enumerate(panels):
                    sheet.paste(pnl, (640 * i, 0))
                sheet.save(OUT / f"preview_{side}_{tag}.png")
    report["d431_snapshot_fk"] = snaps
    report["cpu_seconds"] = round(time.monotonic() - t0, 1)
    (OUT / "d434_visual_check.json").write_text(json.dumps(report, ensure_ascii=False,
                                                           indent=1), encoding="utf-8")
    brief = {k: v for k, v in report.items() if k != "visual_vs_collision_bbox_center_m"}
    brief["bbox"] = {k: v for k, v in report["visual_vs_collision_bbox_center_m"].items()
                     if k != "per_link"}
    print(json.dumps(brief, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
