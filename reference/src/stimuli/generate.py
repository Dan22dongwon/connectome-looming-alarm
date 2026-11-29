"""Generate the E0 pilot clips: 6 stimuli x 4 timescales x 3 positions x 10 variants.

[확실] Separation of concerns enforced here:
  * clips and CameraInfo and EgoPacket go to `stimuli/` - a detector may read
    these;
  * OracleTruth (collision time, object pose, mask) goes to `oracle/`, a
    different top-level directory. Only `src/eval/` may read it
    (implementation_spec.md ch.3, CLAUDE.md rule 3).

[추정] The geometry is a deliberately simple pinhole model: an object of fixed
real size on a frontal or lateral path. Angular size is
`2*atan((l/2)/d)`, and the timescale parameter is `l/v` in seconds, so
`v = l / (l_over_v_s)` and the no-stop collision time is `d0 / v`.

CLI:
    python -m src.stimuli.generate --plan-only
    python -m src.stimuli.generate --render-sample 1 --format mp4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src import manifest as mf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "E0_stimuli.yaml"

#: 카메라가 실제로 도는 자극
EGO_ROTATION_STIMULI = ("ego_rotation", "rotation_with_approach")

#: EgoPacket 버전. v1은 pre-roll에도 회전을 보고했다 (docs/step7_prelim_diagnosis.md C2).
EGO_PACKET_VERSION = "e0_ego_v2"

#: group_key parts. `texture` is deliberately absent: the same trajectory with
#: only the texture changed must land in the same group (spec ch.8).
GROUP_KEY_FIELDS = ("stimulus", "timescale", "position", "shape", "background",
                    "polarity", "stop_after_approach")


@dataclass(frozen=True)
class CameraInfo:
    width: int
    height: int
    fps: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_name: str

    @property
    def K(self) -> list[list[float]]:
        return [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "K": self.K, "resolution": [self.width, self.height]}


@dataclass(frozen=True)
class ClipSpec:
    """One planned clip. Rendering is a separate step."""

    clip_id: str
    stimulus: str
    timescale: str
    l_over_v_s: float
    position: str
    azimuth_deg: float
    elevation_deg: float
    variant: str
    shape: str
    background: str
    texture: str
    polarity: str
    stop_after_approach: bool

    @property
    def group_key(self) -> str:
        values = [str(getattr(self, field)) for field in GROUP_KEY_FIELDS]
        return "|".join(values)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "group_key": self.group_key}


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return mf.load_config(path)


def camera_info(config: Mapping[str, Any]) -> CameraInfo:
    section = config["camera"]
    return CameraInfo(
        width=int(section["width"]),
        height=int(section["height"]),
        fps=int(section["fps"]),
        fx=float(section["fx"]),
        fy=float(section["fy"]),
        cx=float(section["cx"]),
        cy=float(section["cy"]),
        frame_name=str(section["frame_name"]),
    )


# --------------------------------------------------------------------------- #
# renderable size limits
# --------------------------------------------------------------------------- #
def frame_fill_radius_px(cam: CameraInfo) -> float:
    """[확실] 광축 중심의 물체가 네 꼭짓점을 모두 덮는 최소 반경(px).

    이 반경부터는 화면 전체가 물체 내부여서 공간 대비가 사라진다.
    """
    corners = (
        (0.0, 0.0),
        (cam.width - 1.0, 0.0),
        (0.0, cam.height - 1.0),
        (cam.width - 1.0, cam.height - 1.0),
    )
    return max(math.hypot(cam.cx - u, cam.cy - v) for u, v in corners)


def frame_fill_angular_size_deg(cam: CameraInfo) -> float:
    """[확실] 화면을 가득 덮기 시작하는 각크기(deg); radius_px = fx*tan(theta/2)의 역산."""
    return math.degrees(2.0 * math.atan(frame_fill_radius_px(cam) / cam.fx))


def renderable_angular_size_deg(cam: CameraInfo, margin: float) -> float:
    """[추정] 배경 화소가 반드시 남도록 둔 각크기 상한. 반경에 `margin`을 곱한다."""
    return math.degrees(2.0 * math.atan(margin * frame_fill_radius_px(cam) / cam.fx))


def assert_sizes_renderable(config: Mapping[str, Any]) -> dict[str, float]:
    """설정된 각크기 상한이 화면 포화 각도 아래인지 검사한다.

    물체가 프레임을 가득 덮으면 공간 대비가 0이 되어(밝기 변화가 없으면 클립
    전체가 상수) 입력이 비어 버린다. 2026-10-18 전체 렌더에서 720클립 중 40개가
    포화, 1개가 완전 상수로 나와 상한을 카메라 기하에서 유도하도록 바꿨다.
    """
    cam = camera_info(config)
    clip = config["clip"]
    margin = float(clip.get("size_margin", 0.9))
    limit = renderable_angular_size_deg(cam, margin)
    fill = frame_fill_angular_size_deg(cam)
    offenders = {}
    for key in ("static_angular_size_deg_range", "max_angular_size_deg_range"):
        rng = clip.get(key)
        if rng and float(rng[1]) > limit:
            offenders[key] = float(rng[1])
    single = clip.get("static_angular_size_deg")
    if not clip.get("static_angular_size_deg_range") and single and float(single) > limit:
        offenders["static_angular_size_deg"] = float(single)
    if offenders:
        detail = ", ".join(f"{k}={v:.1f}deg" for k, v in sorted(offenders.items()))
        raise ValueError(
            f"angular size above the renderable limit {limit:.1f}deg "
            f"(frame fills at {fill:.1f}deg, margin {margin}): {detail}"
        )
    return {"limit_deg": limit, "frame_fill_deg": fill, "margin": margin,
            "frame_fill_radius_px": frame_fill_radius_px(cam)}


def plan_clips(config: Mapping[str, Any]) -> list[ClipSpec]:
    """The full 720-clip plan, in a deterministic order."""
    assert_sizes_renderable(config)  # 포화 클립을 계획 단계에서 막는다
    clips: list[ClipSpec] = []
    for stimulus in config["stimuli"]:
        for ts in config["timescales"]:
            for pos in config["positions"]:
                for var in config["variants"]:
                    clip_id = f"{stimulus}_{ts['name']}_{pos['name']}_{var['name']}"
                    clips.append(
                        ClipSpec(
                            clip_id=clip_id,
                            stimulus=str(stimulus),
                            timescale=str(ts["name"]),
                            l_over_v_s=float(ts["l_over_v_s"]),
                            position=str(pos["name"]),
                            azimuth_deg=float(pos["azimuth_deg"]),
                            elevation_deg=float(pos["elevation_deg"]),
                            variant=str(var["name"]),
                            shape=str(var["shape"]),
                            background=str(var["background"]),
                            texture=str(var["texture"]),
                            polarity=str(var["polarity"]),
                            stop_after_approach=bool(var["stop_after_approach"]),
                        )
                    )
    return clips


# --------------------------------------------------------------------------- #
# trajectory
# --------------------------------------------------------------------------- #
def trajectory(spec: ClipSpec, config: Mapping[str, Any]) -> dict[str, Any]:
    """Per-frame object state and the collision time, in simulation time.

    Returns distances, angular sizes, image centres and the collision time
    (None when the object never reaches the camera - a receding object, a
    crossing object, or an approach that stops).
    """
    clip = config["clip"]
    cam = camera_info(config)
    n_frames = max(2, int(round(float(clip["duration_s"]) * cam.fps)))
    dt = 1.0 / cam.fps
    l = float(clip["object_size_m"])
    speed = l / float(spec.l_over_v_s)  # m/s, from the l/v timescale
    times = np.arange(n_frames) * dt
    draw = geometry_draw(spec, config)
    pre_roll = float(draw["pre_roll_s"])
    approaching = spec.stimulus in ("looming", "rotation_with_approach")
    duration = float(clip["duration_s"])
    fraction = clip.get("collision_fraction")

    # the approach only starts after the per-clip pre-roll, so the collision
    # time moves with that draw instead of sitting at one fixed value
    motion_time = np.maximum(times - pre_roll, 0.0)
    approach_window = max(duration - pre_roll, dt)
    stop_time = pre_roll + approach_window * 0.6 if spec.stop_after_approach else None

    target_collision = draw.get("target_collision_time_s")
    if approaching and target_collision is not None:
        # the drawn collision time fixes the start distance
        d0 = speed * max(float(target_collision) - pre_roll, dt)
    elif approaching and fraction is not None:
        d0 = speed * approach_window * float(fraction)
    elif not approaching:
        # the static size is drawn per clip from a range that overlaps the
        # sizes an approaching object passes through
        d0 = (l / 2.0) / math.tan(math.radians(float(draw["static_angular_size_deg"])) / 2.0)
    else:
        d0 = float(clip["start_distance_m"])

    if approaching:
        effective = (np.minimum(motion_time, stop_time - pre_roll)
                     if stop_time is not None else motion_time)
        distances = np.maximum(d0 - speed * effective, 0.05)
    elif spec.stimulus == "receding":
        distances = d0 + speed * motion_time
    else:  # translating, luminance, ego_rotation keep the object at d0
        distances = np.full(n_frames, d0)

    angular_size = 2.0 * np.arctan((l / 2.0) / distances)
    cap_deg = draw.get("max_angular_size_deg") if approaching else None
    if cap_deg is not None:
        # [추정] rendering clamp: the drawn ceiling spreads the maximum size
        # so that "largest size seen" is not a label in itself
        angular_size = np.minimum(angular_size, math.radians(float(cap_deg)))

    azimuth = np.full(n_frames, math.radians(spec.azimuth_deg))
    elevation = np.full(n_frames, math.radians(spec.elevation_deg))
    if spec.stimulus == "translating":
        # crossing path: constant distance, azimuth sweeps through the view.
        # The sweep starts after the same pre-roll, so motion onset time is
        # not itself a cue for the stimulus class.
        sweep = math.radians(40.0)
        progress = motion_time / max(float(approach_window), dt)
        azimuth = -sweep / 2 + sweep * np.clip(progress, 0.0, 1.0) + math.radians(spec.azimuth_deg)
    if spec.stimulus in ("ego_rotation", "rotation_with_approach"):
        yaw_rate = math.radians(float(config["ego"]["yaw_rate_deg_s"]))
        # the camera turns, so a static object drifts the other way
        azimuth = azimuth - yaw_rate * motion_time

    collision_time: float | None = None
    if approaching and stop_time is None:
        t_collide = pre_roll + d0 / speed
        if t_collide <= times[-1]:
            collision_time = float(t_collide)

    u = cam.cx + cam.fx * np.tan(azimuth)
    v = cam.cy + cam.fy * np.tan(elevation)
    radius_px = cam.fx * np.tan(angular_size / 2.0)

    luminance = np.full(n_frames, float(config["clip"]["object_luminance"]))
    if spec.stimulus == "luminance":
        # brightness ramp instead of a size change, starting after the pre-roll
        progress = np.clip(motion_time / max(float(approach_window), dt), 0.0, 1.0)
        start, end = float(clip["background_luminance"]) - 0.02, 0.05
        luminance = start + (end - start) * progress

    return {
        "n_frames": n_frames,
        "fps": cam.fps,
        "pre_roll_s": pre_roll,
        "static_angular_size_deg": draw["static_angular_size_deg"],
        "max_angular_size_deg": draw.get("max_angular_size_deg"),
        "is_approaching": approaching,
        "times_s": times,
        "distance_m": distances,
        "angular_size_rad": angular_size,
        "azimuth_rad": azimuth,
        "elevation_rad": elevation,
        "center_px": np.stack([u, v], axis=1),
        "radius_px": radius_px,
        "object_luminance": luminance,
        "speed_m_s": speed,
        "collision_time_s": collision_time,
        "stop_time_s": stop_time,
    }


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _background(spec: ClipSpec, cam: CameraInfo, level: float) -> np.ndarray:
    h, w = cam.height, cam.width
    if spec.background == "gradient":
        ramp = np.linspace(level - 0.15, level + 0.15, w)
        return np.tile(ramp, (h, 1))
    if spec.background == "two_tone":
        field = np.full((h, w), level - 0.1)
        field[:, w // 2:] = level + 0.1
        return field
    return np.full((h, w), level)


def _shape_mask(spec: ClipSpec, cam: CameraInfo, center: Sequence[float], radius: float) -> np.ndarray:
    ys, xs = np.mgrid[0:cam.height, 0:cam.width]
    dx, dy = xs - center[0], ys - center[1]
    radius = max(radius, 0.5)
    if spec.shape == "square":
        return (np.abs(dx) <= radius) & (np.abs(dy) <= radius)
    if spec.shape == "bar":
        return (np.abs(dx) <= radius) & (np.abs(dy) <= max(radius * 0.35, 0.5))
    return (dx * dx + dy * dy) <= radius * radius


def render_clip(
    spec: ClipSpec,
    config: Mapping[str, Any],
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Render one clip to RGB uint8 frames plus its OracleTruth."""
    cam = camera_info(config)
    traj = trajectory(spec, config)
    rng = rng if rng is not None else clip_rng(spec, config)

    frames = np.zeros((traj["n_frames"], cam.height, cam.width, 3), dtype=np.uint8)
    masks = np.zeros((traj["n_frames"], cam.height, cam.width), dtype=bool)
    bg_level = float(config["clip"]["background_luminance"])

    for i in range(traj["n_frames"]):
        field = _background(spec, cam, bg_level)
        if spec.texture == "speckle":
            field = field + rng.normal(0.0, 0.03, field.shape)
        mask = _shape_mask(spec, cam, traj["center_px"][i], float(traj["radius_px"][i]))
        object_level = float(traj["object_luminance"][i])
        if spec.polarity == "light_on_dark":
            field = 1.0 - field
            object_level = 1.0 - object_level
        field[mask] = object_level
        masks[i] = mask
        frames[i] = (np.clip(field, 0.0, 1.0) * 255).astype(np.uint8)[..., None].repeat(3, axis=2)

    oracle = {
        "clip_id": spec.clip_id,
        "collision_time_s": traj["collision_time_s"],
        "stop_time_s": traj["stop_time_s"],
        "pre_roll_s": traj["pre_roll_s"],
        "speed_m_s": traj["speed_m_s"],
        "object_pose": [
            {
                "frame": i,
                "time_s": float(traj["times_s"][i]),
                "distance_m": float(traj["distance_m"][i]),
                "azimuth_rad": float(traj["azimuth_rad"][i]),
                "elevation_rad": float(traj["elevation_rad"][i]),
                "angular_size_rad": float(traj["angular_size_rad"][i]),
            }
            for i in range(traj["n_frames"])
        ],
        "note": "[확실] OracleTruth. 감지기 입력에 사용 금지, eval/만 읽는다.",
    }
    # 패킷은 렌더와 무관한 자기 스트림을 쓴다: 프레임을 다시 그리지 않고도 같은 값이 나온다.
    ego = ego_packets(spec, config, traj, clip_rng(spec, config, stream="ego"))

    return {"frames": frames, "masks": masks, "oracle": oracle, "ego": ego, "trajectory": traj}


def clip_rng(
    spec: ClipSpec,
    config: Mapping[str, Any],
    stream: str = "texture",
) -> np.random.Generator:
    """One deterministic generator per clip and per stream.

    Separate streams keep the geometry (pre-roll, static size) independent of
    the pixel texture, so changing one does not reshuffle the other.
    """
    digest = mf.sha256_obj({"seed": config.get("seed", 0), "clip_id": spec.clip_id, "stream": stream})
    return np.random.default_rng(int(digest[:16], 16))


def geometry_draw(spec: ClipSpec, config: Mapping[str, Any]) -> dict[str, float]:
    """Per-clip pre-roll and static angular size, drawn deterministically.

    [추정] Both exist to break single-cue leakage: the pre-roll spreads the
    collision time, and the static size overlaps the range an approaching
    object passes through.
    """
    clip = config["clip"]
    cam = camera_info(config)
    rng = clip_rng(spec, config, stream="geometry")

    collision_time = None
    collision_range = clip.get("collision_time_s_range")
    if collision_range:
        low, high = float(collision_range[0]), float(collision_range[1])
        collision_time = int(round(rng.uniform(low, high) * cam.fps)) / cam.fps

    pre_roll = 0.0
    pre_range = clip.get("pre_roll_s_range")
    if pre_range:
        low, high = float(pre_range[0]), float(pre_range[1])
        frames = int(round(rng.uniform(low, high) * cam.fps))
        pre_roll = frames / cam.fps
        if collision_time is not None:
            # the object has to move before it can arrive
            pre_roll = min(pre_roll, 0.5 * collision_time)
            pre_roll = int(round(pre_roll * cam.fps)) / cam.fps

    cap_range = clip.get("max_angular_size_deg_range")
    max_deg = None
    if cap_range:
        low, high = math.log(float(cap_range[0])), math.log(float(cap_range[1]))
        max_deg = float(math.exp(rng.uniform(low, high)))

    size_range = clip.get("static_angular_size_deg_range")
    if size_range:
        low, high = math.log(float(size_range[0])), math.log(float(size_range[1]))
        static_deg = float(math.exp(rng.uniform(low, high)))
    else:
        static_deg = float(clip.get("static_angular_size_deg", 12.0))
    return {
        "pre_roll_s": pre_roll,
        "static_angular_size_deg": static_deg,
        "target_collision_time_s": collision_time,
        "max_angular_size_deg": max_deg,
    }


def ego_packets(
    spec: ClipSpec,
    config: Mapping[str, Any],
    traj: Mapping[str, Any],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """EgoPacket per frame: commanded rotation plus a simulated IMU reading.

    [추정] The IMU is the commanded rate plus a bias and white noise, and the
    command is timestamped ahead of the measurement by `command_lead_ms`, so
    IMU_ONLY and COMMAND_ONLY see genuinely different numbers (spec ch.3).

    [확실] v2 (2026-10-18): the rate follows the same `motion_time` the render
    uses, so the pre-roll reports no rotation. v1 stamped the full yaw rate on
    every frame while the image was still, and compensation then injected
    motion that was never there (`docs/step7_prelim_diagnosis.md`, cause C2).
    Every clip gets packets now, including the ones whose camera never moves:
    a real robot always has an IMU, and a missing stream is not the same fact
    as a still camera.
    """
    ego_cfg = config["ego"]
    rotating = spec.stimulus in EGO_ROTATION_STIMULI
    rate = float(ego_cfg["yaw_rate_deg_s"]) if rotating else 0.0
    bias = float(ego_cfg["imu_bias_deg_s"])
    noise = float(ego_cfg["imu_noise_deg_s"])
    lead_ns = int(float(ego_cfg["command_lead_ms"]) * 1e6)
    pre_roll = float(traj["pre_roll_s"])

    packets = []
    for i, t in enumerate(traj["times_s"]):
        capture_ns = int(float(t) * 1e9)
        moving = float(t) >= pre_roll
        commanded = rate if moving else 0.0
        packets.append(
            {
                "frame": i,
                "command_ns": capture_ns - lead_ns,
                "capture_ns": capture_ns,
                "commanded_yaw_rate_deg_s": commanded,
                "imu_yaw_rate_deg_s": float(commanded + bias + rng.normal(0.0, noise)),
                "joints": mf.NOT_APPLICABLE,   # no robot in E0
                "validity": True,
                "ego_version": EGO_PACKET_VERSION,
            }
        )
    return packets


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def write_clip(
    spec: ClipSpec,
    rendered: Mapping[str, Any],
    clips_dir: Path,
    oracle_dir: Path,
    fmt: str = "npz",
) -> dict[str, str]:
    """Write the clip (and ego packets) and its oracle, into separate trees."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    if fmt == "npz":
        clip_path = clips_dir / f"{spec.clip_id}.npz"
        np.savez_compressed(clip_path, frames=rendered["frames"])
    elif fmt == "mp4":
        import cv2

        clip_path = clips_dir / f"{spec.clip_id}.mp4"
        frames = rendered["frames"]
        writer = cv2.VideoWriter(
            str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"),
            rendered["trajectory"]["fps"], (frames.shape[2], frames.shape[1]),
        )
        for frame in frames:
            writer.write(frame[:, :, ::-1])  # RGB -> BGR
        writer.release()
    else:
        raise ValueError(f"format must be npz|mp4, got {fmt!r}")
    written["clip"] = str(clip_path)

    if rendered.get("ego") is not None:
        ego_path = clips_dir / f"{spec.clip_id}.ego.json"
        ego_path.write_text(json.dumps(rendered["ego"], indent=1), encoding="utf-8")
        written["ego"] = str(ego_path)

    oracle_path = oracle_dir / f"{spec.clip_id}.oracle.json"
    oracle_path.write_text(json.dumps(rendered["oracle"], indent=1, ensure_ascii=False), encoding="utf-8")
    mask_path = oracle_dir / f"{spec.clip_id}.mask.npz"
    np.savez_compressed(mask_path, masks=rendered["masks"])
    written["oracle"] = str(oracle_path)
    written["mask"] = str(mask_path)
    return written


def write_ego_packets_only(
    config: Mapping[str, Any],
    clips_dir: Path,
    *,
    clips: Sequence[ClipSpec] | None = None,
) -> dict[str, Any]:
    """프레임은 그대로 두고 EgoPacket만 다시 쓴다 (자극 v2, 재렌더 없음).

    [확실] 궤적은 spec과 설정만으로 결정되므로 클립 파일을 열 필요가 없다. test
    분할의 패킷도 같은 규칙으로 쓰되, **잠긴 `test_manifest.json`은 건드리지 않고**
    새 `ego_manifest.json`에 해시를 남긴다 (규칙 4·11).
    """
    clips_dir = Path(clips_dir)
    record = json.loads((clips_dir / "split_manifest.json").read_text(encoding="utf-8"))
    split_of = record["clip_split"]
    specs = list(clips if clips is not None else plan_clips(config))

    entries: dict[str, Any] = {}
    for spec in specs:
        traj = trajectory(spec, config)
        packets = ego_packets(spec, config, traj, clip_rng(spec, config, stream="ego"))
        split = str(split_of[spec.clip_id])
        path = clips_dir / split / f"{spec.clip_id}.ego.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(packets, indent=1)
        path.write_text(text, encoding="utf-8")
        entries[spec.clip_id] = {
            "split": split,
            "n_packets": len(packets),
            "rotating": spec.stimulus in EGO_ROTATION_STIMULI,
            "pre_roll_s": float(traj["pre_roll_s"]),
            "sha256": mf.sha256_file(path),
        }

    by_split: dict[str, int] = {}
    for entry in entries.values():
        by_split[entry["split"]] = by_split.get(entry["split"], 0) + 1
    manifest = {
        "ego_version": EGO_PACKET_VERSION,
        "note": ("[확실] v1은 pre-roll에도 회전을 보고했다 (docs/step7_prelim_diagnosis.md C2). "
                 "v2는 렌더와 같은 motion_time을 쓰고 모든 클립에 패킷을 만든다. "
                 "프레임은 재렌더하지 않았다."),
        "n_clips": len(entries),
        "by_split": by_split,
        "split_manifest_sha256": mf.sha256_file(clips_dir / "split_manifest.json"),
        "test_manifest_sha256": mf.sha256_file(clips_dir / "test_manifest.json"),
        "clips": entries,
    }
    manifest["sha256"] = mf.sha256_obj({k: v for k, v in manifest.items() if k != "sha256"})
    (clips_dir / "ego_manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def write_plan(clips: Sequence[ClipSpec], config: Mapping[str, Any], clips_dir: Path) -> Path:
    """Write the clip plan and CameraInfo next to the clips."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    cam = camera_info(config)
    (clips_dir / "camera_info.json").write_text(
        json.dumps(cam.to_dict(), indent=2), encoding="utf-8")
    plan_path = clips_dir / "clip_plan.json"
    payload = {
        "schema_version": config.get("schema_version", mf.UNKNOWN),
        "doc_reference": config.get("doc_reference", mf.UNKNOWN),
        "seed": config.get("seed", mf.UNKNOWN),
        "n_clips": len(clips),
        "group_key_fields": list(GROUP_KEY_FIELDS),
        "n_groups": len({c.group_key for c in clips}),
        "clips": [c.to_dict() for c in clips],
    }
    plan_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return plan_path


HUMAN_REVIEW_SPLIT = "dev"


def sample_specs(
    clips: Sequence[ClipSpec],
    per_stimulus: int,
    config: Mapping[str, Any],
    split: str = HUMAN_REVIEW_SPLIT,
) -> list[ClipSpec]:
    """`per_stimulus` clips of each stimulus type, **from the dev split only**.

    [확실] Human review never looks at val or test clips: the test split stays
    shut until the configuration is frozen (CLAUDE.md rule 11) and val is kept
    for comparison, so this function refuses any other split.
    """
    if split != HUMAN_REVIEW_SPLIT:
        raise ValueError(
            f"human-review samples come from {HUMAN_REVIEW_SPLIT!r} only, got {split!r}"
        )
    from src.stimuli.split import build_split  # local import avoids a cycle

    record = build_split(clips, config)
    allowed = {cid for cid, assigned in record["clip_split"].items() if assigned == split}

    out: list[ClipSpec] = []
    for stimulus in dict.fromkeys(c.stimulus for c in clips):
        picked = [c for c in clips if c.stimulus == stimulus and c.clip_id in allowed]
        out.extend(picked[:per_stimulus])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="generate E0 stimulus clips")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--plan-only", action="store_true", help="write the plan, render nothing")
    parser.add_argument("--render-sample", type=int, default=0,
                        help="render N clips per stimulus type (human review)")
    parser.add_argument("--render-all", action="store_true", help="render all 720 clips")
    parser.add_argument("--write-ego-only", action="store_true",
                        help="EgoPacket만 다시 쓴다 (프레임 재렌더 없음)")
    parser.add_argument("--format", default=None, choices=["npz", "mp4"])
    parser.add_argument("--clips-dir", default=None)
    parser.add_argument("--oracle-dir", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    clips = plan_clips(config)
    out = config["output"]
    clips_dir = Path(args.clips_dir or (PROJECT_ROOT / out["clips_dir"]))
    oracle_dir = Path(args.oracle_dir or (PROJECT_ROOT / out["oracle_dir"]))
    fmt = args.format or str(out.get("format", "npz"))

    plan_path = write_plan(clips, config, clips_dir)
    print(f"[stimuli] plan: {plan_path} ({len(clips)} clips, "
          f"{len({c.group_key for c in clips})} groups)")

    if args.plan_only:
        return 0

    if args.write_ego_only:
        manifest = write_ego_packets_only(config, clips_dir, clips=clips)
        print(f"[stimuli] ego packets: {manifest['n_clips']} clips "
              f"({manifest['by_split']}), version {manifest['ego_version']}")
        print(f"[stimuli] ego_manifest.json sha256 {manifest['sha256'][:16]}…  "
              f"test_manifest unchanged: {manifest['test_manifest_sha256'][:16]}…")
        return 0

    todo = clips if args.render_all else sample_specs(clips, max(args.render_sample, 0), config)
    for spec in todo:
        rendered = render_clip(spec, config)
        written = write_clip(spec, rendered, clips_dir / "_unsplit", oracle_dir / "_unsplit", fmt=fmt)
        collision = rendered["oracle"]["collision_time_s"]
        print(f"[stimuli] {spec.clip_id:48s} collision={collision} -> {written['clip']}")
    if todo:
        print(f"[stimuli] rendered {len(todo)} clip(s); oracle under {oracle_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
