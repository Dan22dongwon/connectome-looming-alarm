"""링크별 충돌체 치수를 재서 **구 근사 표**를 만든다 (P1 선택지 ②, D98).

USD에서 각 링크 충돌체의 축 정렬 경계(안정 자세)를 읽고, 같은 자세의 **링크 원점**을
시뮬레이터에서 읽어, 링크 원점 기준 **구 반지름 = 원점→충돌체 중심 거리 + 충돌체 외접
반지름**을 계산한다. 보수적(과다 근사)이지만 전신 AABB보다 훨씬 좁다.

몸통·머리·골반·로고 네 링크는 **정확한 박스**(D35)를 그대로 쓰므로 구 표에서 제외한다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_link_geometry.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

USD = PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1/g1.usd"


def collider_bounds() -> dict:
    """USD에서 링크별 충돌체 경계를 읽고 **그 링크 좌표계**로 변환한다.

    `{링크명: {offset(링크 좌표 중심), radius(외접 반지름), size}}`.
    링크의 안정 자세 변환을 USD에서 직접 읽으므로 시뮬레이터 자세와 섞이지 않는다.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(USD))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                              [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    boxes: dict[str, dict] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        path = prim.GetPath().pathString
        if not path.startswith("/g1/") or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        link = path.split("/")[2]
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo = [rng.GetMin()[i] for i in range(3)]
        hi = [rng.GetMax()[i] for i in range(3)]
        if link in boxes:
            lo = [min(lo[i], boxes[link]["lo"][i]) for i in range(3)]
            hi = [max(hi[i], boxes[link]["hi"][i]) for i in range(3)]
        boxes[link] = {"lo": lo, "hi": hi}

    out: dict[str, dict] = {}
    for link, box in boxes.items():
        link_prim = stage.GetPrimAtPath(f"/g1/{link}")
        if not link_prim or not link_prim.IsValid():
            continue
        xform = UsdGeom.Xformable(link_prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())
        inv = xform.GetInverse()
        centre_w = Gf.Vec3d(*[(box["hi"][i] + box["lo"][i]) / 2 for i in range(3)])
        centre_l = inv.Transform(centre_w)
        size = [box["hi"][i] - box["lo"][i] for i in range(3)]
        circum = 0.5 * math.dist([0.0, 0.0, 0.0], size)
        out[link] = {"offset_m": [round(float(centre_l[i]), 4) for i in range(3)],
                     "radius_m": round(circum, 4),
                     "collider_size_m": [round(v, 4) for v in size]}
    return out


def main(argv=None) -> int:
    from scripts import f1_logic as f1

    bounds = collider_bounds()
    exact = {b["name"] for b in f1.HIT_COLLIDERS} | {"pelvis", "logo_link"}
    spheres = {k: v for k, v in bounds.items() if k not in exact}
    payload = {
        "source_usd": str(USD), "n_spheres": len(spheres),
        "exact_box_links": sorted(exact),
        "spheres": spheres,
        "note": "offset_m은 **링크 좌표계**의 충돌체 중심(USD 안정 자세 변환으로 구함), "
                "radius_m은 충돌체 축정렬 경계의 외접 반지름이다. 회전된 충돌체에서는 "
                "외접 반지름이 과대평가되므로 보수적이다. 몸통·머리·골반·로고는 "
                "정확한 박스(D35)를 쓴다",
    }
    out = Path(PROJECT_ROOT / "configs" / "g1_link_spheres.json")
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    radii = sorted((v["radius_m"], k) for k, v in spheres.items())
    offsets = sorted((round(math.dist([0, 0, 0], v["offset_m"]), 4), k)
                     for k, v in spheres.items())
    print(f"구 {len(spheres)}개: 반지름 최소 {radii[0]} 최대 {radii[-1]}")
    print(f"  오프셋 크기 최소 {offsets[0]} 최대 {offsets[-1]}")
    print(f"박스로 두는 링크: {sorted(exact)}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
