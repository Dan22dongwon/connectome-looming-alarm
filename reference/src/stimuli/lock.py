"""test 분할 잠금 v2 (규칙 4·11).

`test_manifest.json`은 클립 목록과 분할 해시만 잠갔다. 자극 v2에서 EgoPacket을 다시
썼으므로(결정 D18) **프레임 파일과 패킷 파일의 해시**까지 잠그는 파일을 따로 둔다.
기존 manifest는 고치지 않는다 - 그 해시도 여기에 함께 적어, 둘 중 하나라도 바뀌면
드러나게 한다.

[확실] 여기서 하는 일은 파일 바이트의 해시 계산뿐이다. 프레임을 디코딩하지 않고,
어떤 값도 설정·임계값 선택에 쓰지 않는다. test 분할은 동결 전까지 열지 않는다.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src import manifest as mf

LOCK_FILE = "test_lock_v2.json"
TEST_SPLIT = "test"


def _paths(clips_dir: Path, clip_id: str) -> tuple[Path, Path]:
    base = Path(clips_dir) / TEST_SPLIT
    return base / f"{clip_id}.npz", base / f"{clip_id}.ego.json"


def build_test_lock(clips_dir: Path | str) -> dict[str, Any]:
    """현재 test 분할 파일들의 해시를 새 잠금 파일에 적는다."""
    clips_dir = Path(clips_dir)
    locked = json.loads((clips_dir / "test_manifest.json").read_text(encoding="utf-8"))
    ego_manifest = json.loads((clips_dir / "ego_manifest.json").read_text(encoding="utf-8"))

    entries: dict[str, Any] = {}
    for clip_id in sorted(locked["clip_ids"]):
        frame_path, ego_path = _paths(clips_dir, clip_id)
        entries[clip_id] = {
            "frame_sha256": mf.sha256_file(frame_path),
            "frame_bytes": int(frame_path.stat().st_size),
            "ego_sha256": mf.sha256_file(ego_path),
        }

    record = {
        "lock_version": "test_lock_v2",
        "note": ("[확실] 프레임과 EgoPacket의 파일 해시를 잠근다. 기존 test_manifest.json은 "
                 "수정하지 않았다. 동결 전까지 test 분할은 열지 않는다 (규칙 11)."),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ego_version": ego_manifest["ego_version"],
        "n_clips": len(entries),
        "test_manifest_sha256": mf.sha256_file(clips_dir / "test_manifest.json"),
        "split_manifest_sha256": mf.sha256_file(clips_dir / "split_manifest.json"),
        "ego_manifest_sha256": mf.sha256_file(clips_dir / "ego_manifest.json"),
        "clips": entries,
    }
    record["sha256"] = mf.sha256_obj({k: v for k, v in record.items() if k != "sha256"})
    (clips_dir / LOCK_FILE).write_text(
        json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def verify_test_lock(clips_dir: Path | str,
                     record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """잠금 이후 프레임이나 패킷이 바뀌었는지 센다. 규칙 5: 없는 파일도 센다."""
    clips_dir = Path(clips_dir)
    if record is None:
        record = json.loads((clips_dir / LOCK_FILE).read_text(encoding="utf-8"))

    changed_frames, changed_ego, missing = [], [], []
    for clip_id, entry in record["clips"].items():
        frame_path, ego_path = _paths(clips_dir, clip_id)
        if not frame_path.exists() or not ego_path.exists():
            missing.append(clip_id)
            continue
        if mf.sha256_file(frame_path) != entry["frame_sha256"]:
            changed_frames.append(clip_id)
        if mf.sha256_file(ego_path) != entry["ego_sha256"]:
            changed_ego.append(clip_id)

    manifest_changed = (record["test_manifest_sha256"]
                        != mf.sha256_file(clips_dir / "test_manifest.json"))
    return {
        "n_checked": len(record["clips"]),
        "changed_frames": sorted(changed_frames),
        "changed_ego": sorted(changed_ego),
        "missing": sorted(missing),
        "test_manifest_changed": manifest_changed,
        "ok": not (changed_frames or changed_ego or missing or manifest_changed),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="test 분할 잠금 v2 (해시만 센다)")
    parser.add_argument("--clips-dir", default=str(Path(__file__).resolve().parents[2] / "stimuli"))
    parser.add_argument("--build", action="store_true", help="잠금 파일을 새로 쓴다")
    args = parser.parse_args(argv)

    if args.build:
        record = build_test_lock(args.clips_dir)
        print(f"[lock] {LOCK_FILE}: {record['n_clips']} clips, ego {record['ego_version']}, "
              f"sha256 {record['sha256'][:16]}…")
        return 0
    result = verify_test_lock(args.clips_dir)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
