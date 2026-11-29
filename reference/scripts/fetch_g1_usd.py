"""G1 USD를 로컬로 받아 해시를 기록한다 (승인 D35).

- 대상은 승인받은 두 파일과, USD가 참조하는 **의존 레이어**다(발견되면 `--extra`로 추가).
- `data/raw/`는 불변(CLAUDE.md 규칙 4)이므로 **이미 있는 파일은 다시 받지 않는다**.
- 사용자 지시: **전송 합계가 100 MB를 넘으면 멈추고 묻는다**. 그래서 받기 전에 HEAD로
  합계를 먼저 재고, 넘으면 아무것도 받지 않고 `BudgetExceeded`를 올린다.
- 기본 모드는 계획(HEAD만). 실제 전송은 `--execute`가 있어야 한다.

이용 조건: G1 로봇 모델은 BSD 3-Clause(Unitree), 호스팅은 NVIDIA Omniverse EULA.
문서 위치는 `docs/step8_env.md` 3-2절. 사용자가 읽고 동의했다(2026-10-19).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

#: `isaaclab.utils.assets`가 해석한 자산 루트 (docs/step8_env.md 1절) `[확실]`
ASSET_ROOT = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com"
              "/Assets/Isaac/6.1")

#: `ISAACLAB_NUCLEUS_DIR = {ASSET_ROOT}/Isaac/IsaacLab` (assets.py:204-213)
ISAACLAB_PREFIX = "Isaac/IsaacLab"

#: 승인받은 대상 (D35). 순서는 보고 순서와 같다.
TARGETS: tuple[str, ...] = ("Robots/Unitree/G1/g1_minimal.usd", "Robots/Unitree/G1/g1.usd")

#: 사용자가 정한 전송 상한. 넘으면 멈추고 묻는다.
BUDGET_BYTES = 100_000_000

TIMEOUT_S = 60.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class BudgetExceeded(RuntimeError):
    """전송 합계가 상한을 넘었다. 아무것도 받지 않는다."""


def url_for(relative: str) -> str:
    return f"{ASSET_ROOT}/{ISAACLAB_PREFIX}/{relative.lstrip('/')}"


def check_budget(total_bytes: int, limit: int = BUDGET_BYTES) -> int:
    if int(total_bytes) > int(limit):
        raise BudgetExceeded(
            f"전송 합계 {int(total_bytes):,} B가 상한 {int(limit):,} B(100 MB)를 넘는다 - 멈춘다")
    return int(total_bytes)


def head(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        length = response.headers.get("Content-Length")
        return {"url": url, "status": int(response.status),
                "bytes": None if length is None else int(length),
                "last_modified": response.headers.get("Last-Modified"),
                "etag": response.headers.get("ETag")}


def download(url: str, dest: Path) -> int:
    """받은 바이트 수. 받다가 끊기면 부분 파일을 남기지 않는다."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response, partial.open("wb") as out:
        written = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            written += len(chunk)
    partial.replace(dest)
    return written


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def record_for_file(path: Path, head_info: dict[str, Any], *, relative: str) -> dict[str, Any]:
    size = Path(path).stat().st_size
    return {
        "path": relative,
        "local": str(Path(path)),
        "url": head_info.get("url"),
        "bytes": int(size),
        "head_bytes": head_info.get("bytes"),
        "size_matches_head": (head_info.get("bytes") is None
                              or int(head_info["bytes"]) == int(size)),
        "sha256": sha256_of(path),
        "last_modified": head_info.get("last_modified"),
        "etag": head_info.get("etag"),
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def run(relatives: Sequence[str], out_dir: Path | str, *, execute: bool = False,
        limit: int = BUDGET_BYTES) -> dict[str, Any]:
    out = Path(out_dir)
    plan = []
    to_transfer = 0
    for relative in relatives:
        info = head(url_for(relative))
        dest = out / relative
        exists = dest.exists()
        plan.append({"path": relative, "head": info, "dest": dest, "exists": exists})
        if not exists and info.get("bytes"):
            to_transfer += int(info["bytes"])
    check_budget(to_transfer, limit)                 # 받기 **전에** 본다

    payload: dict[str, Any] = {
        "asset_root": ASSET_ROOT,
        "isaaclab_prefix": ISAACLAB_PREFIX,
        "budget_bytes": int(limit),
        "planned_transfer_bytes": int(to_transfer),
        "executed": bool(execute),
        "files": [],
        "note": ("[확실] HEAD로 합계를 먼저 재고 상한을 넘으면 아무것도 받지 않는다. "
                 "이미 있는 파일은 다시 받지 않는다(규칙 4)."),
    }
    if not execute:
        payload["files"] = [{"path": p["path"], "url": p["head"]["url"],
                             "head_bytes": p["head"].get("bytes"),
                             "last_modified": p["head"].get("last_modified"),
                             "already_local": p["exists"]} for p in plan]
        return payload

    total = 0
    for entry in plan:
        dest = entry["dest"]
        reused = bool(entry["exists"])
        if not reused:
            download(entry["head"]["url"], dest)
        row = record_for_file(dest, entry["head"], relative=entry["path"])
        row["reused_existing"] = reused
        total += 0 if reused else int(row["bytes"])
        payload["files"].append(row)
    payload["total_bytes"] = int(total)
    # 앞선 실행이 기록한 파일을 지우지 않는다 - MANIFEST는 받은 것 **전부**의 출처 기록이다.
    manifest_path = out / "MANIFEST.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", [])
        fresh = {row["path"] for row in payload["files"]}
        payload["files"] = ([row for row in previous if row["path"] not in fresh]
                            + payload["files"])
        payload["files"].sort(key=lambda row: row["path"])
    payload["total_local_bytes"] = int(sum(r["bytes"] for r in payload["files"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="G1 USD 수집 (기본은 계획만)")
    parser.add_argument("--out", default="data/raw/isaac/g1")
    parser.add_argument("--extra", action="append", default=[],
                        help="추가로 받을 상대 경로 (의존 레이어)")
    parser.add_argument("--execute", action="store_true", help="실제로 받는다")
    args = parser.parse_args(argv)
    payload = run(list(TARGETS) + list(args.extra), args.out, execute=args.execute)
    for row in payload["files"]:
        if payload["executed"]:
            print(f"{row['path']}: {row['bytes']:,} B  sha256 {row['sha256'][:16]}…  "
                  f"{'재사용' if row['reused_existing'] else '받음'}")
        else:
            print(f"{row['path']}: {row['head_bytes']:,} B (계획)")
    print(f"계획 전송 {payload['planned_transfer_bytes']:,} B / 상한 {payload['budget_bytes']:,} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
