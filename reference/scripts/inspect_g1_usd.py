"""받은 G1 USD를 열어 ① 의존 레이어 ② 바디별 충돌체·질량을 출력한다 (D35).

`pxr`만 쓰므로 시뮬레이터를 띄우지 않는다. 받은 파일은 외부 자료이므로 이 스크립트는
저장소의 `scripts/`에 두고 경로를 **인자로** 받으며, `python -I`로 돌린다.

출력은 JSON 한 덩어리다. 판정은 하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils


def dependencies(path: Path) -> dict:
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    root = str(Path(path).resolve())
    return {
        "layers": [str(layer.identifier) for layer in layers
                   if str(layer.identifier) != root],
        "assets": [str(a) for a in assets],
        "unresolved": [str(u) for u in unresolved],
    }


def _all_prims(stage: Usd.Stage):
    """인스턴스 프록시까지 내려간다 - 참조 안에 든 충돌체를 놓치지 않기 위해."""
    return stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate))


def collision_prims(path: Path) -> list[dict]:
    """스테이지 전체의 CollisionAPI prim (바디 밑에 없는 것까지)."""
    stage = Usd.Stage.Open(str(path))
    out = []
    for prim in _all_prims(stage):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
        approximation = prim.GetAttribute("physics:approximation")
        extent = None
        if prim.IsA(UsdGeom.Boundable):
            box = UsdGeom.Boundable(prim).ComputeExtentFromPlugins(
                UsdGeom.Boundable(prim), Usd.TimeCode.Default())
            if box is not None and len(box) == 2:
                lo, hi = box[0], box[1]
                extent = [round(float(hi[i]) - float(lo[i]), 4) for i in range(3)]
        points = prim.GetAttribute("points")
        out.append({"prim": prim.GetPath().pathString, "type": str(prim.GetTypeName()),
                    "enabled": (None if not enabled or not enabled.HasAuthoredValue()
                                else bool(enabled.Get())),
                    "is_mesh": bool(prim.IsA(UsdGeom.Mesh)),
                    "approximation": (None if not approximation or not approximation.IsValid()
                                      else str(approximation.Get())),
                    "n_points": (None if not points or not points.IsValid() or points.Get() is None
                                 else len(points.Get())),
                    "size_xyz": extent,
                    "instance_proxy": bool(prim.IsInstanceProxy())})
    return out


def bodies(path: Path) -> list[dict]:
    stage = Usd.Stage.Open(str(path))
    out = []
    for prim in _all_prims(stage):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        mass_api = UsdPhysics.MassAPI(prim)
        mass_attr = mass_api.GetMassAttr()
        collisions = []
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
            if child.HasAPI(UsdPhysics.CollisionAPI):
                enabled = UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr()
                collisions.append({
                    "prim": child.GetPath().pathString,
                    "type": child.GetTypeName(),
                    "enabled": (None if not enabled or not enabled.HasAuthoredValue()
                                else bool(enabled.Get())),
                    "is_mesh": bool(child.IsA(UsdGeom.Mesh)),
                })
        out.append({
            "body": prim.GetPath().pathString,
            "mass": (None if not mass_attr or not mass_attr.HasAuthoredValue()
                     else float(mass_attr.Get())),
            "n_collision_prims": len(collisions),
            "collisions": collisions,
        })
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="G1 USD 점검 (읽기 전용)")
    parser.add_argument("usd", nargs="+", help="받은 .usd 경로")
    parser.add_argument("--out", default="-")
    args = parser.parse_args(argv)
    report = {}
    for raw in args.usd:
        path = Path(raw)
        report[path.name] = {"path": str(path), "dependencies": dependencies(path),
                             "collision_prims": collision_prims(path),
                             "bodies": bodies(path)}
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    if args.out == "-":
        sys.stdout.write(text)
    else:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
