#!/usr/bin/env python3
"""공개용 사본을 만든다 - 원본은 **읽기만** 한다 (D366).

왜 있는가 `[확실]`: 저장소를 공개하려면 사용자 홈 경로·머신 이름을 빼야 하고, 라이선스가
`[모름]`인 파일은 넣지 않아야 한다. 그 일을 **손으로 하면 빠뜨린다** - 이 스크립트가
사본을 만들고 **원본 ↔ 사본 해시 대응표**를 남긴다.

원칙 `[확실]`:

1. **원본을 고치지 않는다.** `git ls-files`로 목록만 읽고 사본은 `--out` 폴더에 쓴다.
   444로 잠긴 결과도 읽기만 한다.
2. **치환은 사본에서만**: `.` → `<REPO_ROOT>` ·
   `<LOCAL_HOME>` → `<HOME>` · `<HOST>` → `<HOST>` · `<ACCOUNT>` → `<ACCOUNT>` ·
   `<CONTACT_WITHHELD>` → `<EMAIL_REDACTED>`.
3. **빠지는 것**: 라이선스가 `[모름]`인 자료(`*.parquet` - FlyWire 주석 유래 열이 섞여
   있다) · 체크포인트 · `data/raw/` · `backups/`. 목록을 보고서에 적는다.
4. **영상은 메타데이터를 떼고** 섹션별 zip으로 묶는다(`-map_metadata -1`).
5. **README의 숫자는 `paper/numbers.csv`에서 꺼낸다** - 손으로 적지 않는다(규칙 6).
6. **치환이 없으면 해시가 같아야 한다** - 다르면 **멈춘다**. 글자로 읽어 쓰다가 줄 끝이
   바뀌는 일을 이 규칙이 잡았다.

쓰기: `python scripts/export_release.py --out <LOCAL_HOME>/connectome_release/release_export`
      `[--skip-videos]`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: 사용자 지시(D366)대로 **한 규칙**이다 - `<LOCAL_HOME>`을 통째로 바꾼다. 두 규칙으로
#: 나누면 적용 순서에 따라 `<REPO_ROOT>`와 `<HOME>/connectome_pilot`이 섞인다
#: (`git filter-repo`와 이 스크립트의 순서가 달라 실제로 어긋났다) `[확실: 실측]`.
REPLACEMENTS = [
    ("<LOCAL_HOME>", "<REPO_ROOT>"),
    ("<HOST>", "<HOST>"),
    ("<ACCOUNT>", "<ACCOUNT>"),
    ("<CONTACT_WITHHELD>", "<EMAIL_REDACTED>"),
    # 아이디만 적힌 자리도 지운다 - 점검 문장 안에 백틱으로 적혀 있어서 전체 주소 규칙에
    # 걸리지 않고 한 건이 남았다 `[확실: 실측]`.
    ("<PRIVATE_ACCOUNT>", "<EMAIL_LOCAL_REDACTED>"),
]
#: 라이선스가 `[모름]`이거나 공개 대상이 아닌 것
EXCLUDE_SUFFIX = (".parquet", ".pt", ".pth")
#: `data/raw/`는 추적되는 것이 `.gitkeep` 하나뿐이고(원본 자료는 git 제외) `backups/`는
#: 보고서 sha256 목록이다 - 둘 다 라이선스 문제가 없고 **공개본 클론에 이미 들어 있으므로**
#: 사본에서도 빼지 않는다(두 쪽을 같게 둔다) `[확실]`. 라이선스가 `[모름]`인 자료
#: (`*.parquet` 등)는 애초에 git이 추적하지 않는다.
EXCLUDE_PREFIX: tuple[str, ...] = ()
#: (더 이상 쓰지 않는다 - 바이트 치환이라 확장자를 가릴 필요가 없다)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "-C", str(PROJECT_ROOT), "ls-files"],
                         capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def substitute(text: str) -> tuple[str, list[str]]:
    fired = []
    for old, new in REPLACEMENTS:
        if old in text:
            text = text.replace(old, new)
            fired.append(RULE_LABEL[old])
    return text, fired


#: 규칙 이름 - 보고서에 **원문 대신 이 이름**을 적는다. 원문을 적으면 보고서 자체가
#: 검사에 걸린다 `[확실: 실측]`(`RELEASE_HASHES.csv`의 `rules` 칸이 그래서 걸렸다).
RULE_LABEL = {old: new.strip("<>") for old, new in REPLACEMENTS}


def substitute_bytes(blob: bytes) -> tuple[bytes, list[str]]:
    """**바이트에서** 치환한다 `[확실]`.

    글자로 읽어 다시 쓰면 줄 끝이 바뀐다 - `csv` 모듈이 쓴 파일은 `\r\n`이고
    `read_text`/`write_text`를 거치면 `\n`이 되어 **치환이 없어도 해시가 달라졌다**
    (`results/MANIFEST.csv` 238줄 전부가 그렇게 어긋났다). 이제 바이트만 만진다.
    """
    fired = []
    for old, new in REPLACEMENTS:
        raw = old.encode("utf-8")
        if raw in blob:
            blob = blob.replace(raw, new.encode("utf-8"))
            fired.append(RULE_LABEL[old])
    return blob, fired


def copy_snapshot(out: Path) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    skipped: list[str] = []
    snapshot = out / "snapshot"
    for relative in tracked_files():
        if relative.endswith(EXCLUDE_SUFFIX) or relative.startswith(EXCLUDE_PREFIX):
            skipped.append(relative)
            continue
        source = PROJECT_ROOT / relative
        if not source.is_file():
            skipped.append(relative + " (없음)")
            continue
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        original = sha256(source)
        blob, fired = substitute_bytes(source.read_bytes())
        target.write_bytes(blob)
        release = sha256(target)
        if not fired and release != original:
            raise SystemExit(f"[export] 치환이 없는데 해시가 달라졌다: {relative}")
        if fired and release == original:
            raise SystemExit(f"[export] 치환했는데 해시가 같다: {relative}")
        rows.append({"path": relative, "original_sha256": original,
                     "release_sha256": release,
                     "changed": "yes" if fired else "no",
                     "rules": " ".join(fired)})
    return rows, skipped


def numbers() -> dict[str, str]:
    with (PROJECT_ROOT / "paper" / "numbers.csv").open(encoding="utf-8") as fh:
        return {row["번호"]: row["값"].strip() for row in csv.DictReader(fh)}


def video_rows() -> list[dict]:
    """영상 색인 - 녹화 보고서의 `recordings`에서 읽는다(사람이 적지 않는다)."""
    bundles = {
        "08_second_study": [("reports/f3_d336_video_wiring_d6p4.json", "6.4"),
                            ("reports/f3_d336_video_near_d5p4.json", "5.4"),
                            ("reports/f3_d336_video_far_d7p4.json", "7.4")],
        "09_second_study_all_envs": [("reports/f3_d341_video_wiring_d6p4_env8.json", "6.4"),
                                     ("reports/f3_d341_video_near_d5p4_env8.json", "5.4"),
                                     ("reports/f3_d341_video_far_d7p4_env8.json", "7.4")],
    }
    out: list[dict] = []
    for section, runs in bundles.items():
        for relative, distance in runs:
            path = PROJECT_ROOT / relative
            if not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for recording in payload.get("recordings", []):
                for written in recording.get("written", []):
                    cell = written.get("cell") or "||"
                    parts = cell.split("|")
                    out.append({
                        "section": section,
                        "file": Path(written["file"]).name,
                        "detector": recording.get("detector", ""),
                        "distance_m": distance,
                        "outcome": parts[1] if len(parts) > 1 else "",
                        "bearing": parts[2] if len(parts) > 2 else "",
                        "env_id": written.get("env_id", ""),
                        "bytes": written.get("bytes", ""),
                    })
    return out


def media_sections() -> dict[str, tuple[int, int]]:
    """`media` 브랜치의 섹션별 (파일 수, 바이트)."""
    out = subprocess.run(["git", "-C", str(PROJECT_ROOT), "ls-tree", "-r", "--long", "media"],
                         capture_output=True, text=True).stdout
    sections: dict[str, tuple[int, int]] = {}
    for line in out.splitlines():
        head, _, name = line.partition("\t")
        fields = head.split()
        if len(fields) < 4 or not name.startswith("media/"):
            continue
        size = int(fields[3])
        section = name.split("/")[1]
        count, total = sections.get(section, (0, 0))
        sections[section] = (count + 1, total + size)
    return sections


def write_videos(out: Path) -> dict:
    """`media` 브랜치의 영상을 메타데이터 없이 꺼내 섹션별 zip으로 묶는다."""
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    work = out / ".video_work"
    names = subprocess.run(["git", "-C", str(PROJECT_ROOT), "ls-tree", "-r", "--name-only", "media"],
                           capture_output=True, text=True).stdout.splitlines()
    groups = {"08_second_study": [], "09_second_study_all_envs": [], "other": []}
    for name in names:
        if not name.startswith("media/"):
            continue
        section = name.split("/")[1]
        groups.get(section, groups["other"]).append(name)
    summary = {}
    for group, members in groups.items():
        if not members:
            continue
        archive = assets / f"videos_{group}.zip"
        stripped = 0
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in members:
                blob = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"media:{name}"],
                                      capture_output=True, check=True).stdout
                temp = work / name
                temp.parent.mkdir(parents=True, exist_ok=True)
                temp.write_bytes(blob)
                if temp.suffix == ".mp4":
                    clean = temp.with_suffix(".clean.mp4")
                    done = subprocess.run(
                        # `-bitexact`까지 주어야 ffmpeg가 자기 `encoder` 태그도 남기지 않는다.
                        ["ffmpeg", "-v", "error", "-y", "-i", str(temp),
                         "-map_metadata", "-1", "-bitexact", "-c", "copy", str(clean)],
                        capture_output=True)
                    if done.returncode == 0 and clean.is_file():
                        temp.unlink()
                        clean.rename(temp)
                        stripped += 1
                blob, _ = substitute_bytes(temp.read_bytes())
                zf.writestr(name, blob)
                temp.unlink()
        summary[group] = {"files": len(members), "stripped_mp4": stripped,
                          "zip_bytes": archive.stat().st_size, "zip": archive.name}
    shutil.rmtree(work, ignore_errors=True)
    return summary


MIT_HEADER = """MIT License

Copyright (c) 2026 Dongwon Park

"""


def write_release_docs(out: Path, mit_body: str) -> None:
    """LICENSE · LICENSE-DATA · NOTICE · README.md를 만든다 (숫자는 색인표에서)."""
    n = numbers()
    head = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    public = ""
    table = out / "RELEASE_COMMIT_MAP.csv"
    if table.is_file():
        with table.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["original_sha"] == head:
                    public = row["public_sha"]
    (out / "LICENSE").write_text(MIT_HEADER + mit_body.split("Copyright (c) [year] [fullname]", 1)[1].lstrip("\n"),
                                 encoding="utf-8")
    (out / "LICENSE-DATA").write_text("""Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)

The data, result files, figures and videos in this repository -- that is,
everything except the source code, which is under the MIT License in LICENSE --
are released under CC BY-NC 4.0.

Why NonCommercial: this material is derived from the FlyWire v783 public
release, which the FlyWire citation guidelines place under CC BY-NC 4.0. We
pass that condition on rather than relax it. See NOTICE for both of the licence
statements we found.

  Full legal text: https://creativecommons.org/licenses/by-nc/4.0/legalcode
  Human-readable summary: https://creativecommons.org/licenses/by-nc/4.0/

Attribution: Dongwon Park, EMSYS Robotics, "What part of fly connectome wiring
helps a humanoid dodge? A pre-registered, readout-fixed closed-loop
comparison" (2026).

Third-party material keeps its own terms; see NOTICE.
""", encoding="utf-8")
    (out / "NOTICE").write_text(f"""NOTICE -- third-party material and what is not included

This repository contains work derived from the following sources.

1. FlyWire connectome, release v783 (connectivity data)
   Zenodo record 10676866, DOI 10.5281/zenodo.10676866
   Licence: FlyWire v783 public release: CC BY-NC 4.0 per the FlyWire citation
   guidelines (the Zenodo deposit lists `cc-by-4.0`).  [both verified
   2026-11-10; the two statements differ and we follow the stricter one]
     - https://flywire.ai/guidelines : "FlyWire's public release data is made
       available under license CC BY-NC 4.0", and the same page states that
       the latest public release is version 783.
     - https://zenodo.org/api/records/10676866 : metadata.license =
       {{"id": "cc-by-4.0"}}.
   Used to extract the LC4 / LPLC2 to descending-neuron circuit.
   Consequence for this release: everything in it that is derived from those
   data -- the circuit and wiring figures, the graph hash and the extraction
   outputs reported from it, every closed-loop result file computed with the
   circuit, and the recorded videos -- is distributed under CC BY-NC 4.0
   (LICENSE-DATA), not under a commercial-use-permitting licence. The source
   code stays under the MIT License (LICENSE).

2. FlyWire annotations, release v3.2.0
   https://github.com/flyconnectome/flywire_annotations
   Licence: NO LICENCE FILE in the repository; it states a citation
   requirement only.  [unknown]
   Consequence: our extracted tables that mix annotation-derived columns
   (data/derived/**/neurons.parquet, edges.parquet) are NOT redistributed here.
   Obtain the annotations from the link above and re-run the extraction.

3. Drosophila_brain_model (Shiu et al. 2024 computational model, public code)
   https://github.com/philshiu/Drosophila_brain_model
   Licence: MIT  [verified via the GitHub licence API]
   Pinned commit: 91bdd1e7dcf193f3e7ca5a8933497fcef63b7960
   The neural parameters of our circuit are taken unchanged from this code.

4. Unitree G1 robot model (simulation asset)
   Licence: BSD 3-Clause, (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD.
   The asset file itself is NOT included; it is distributed with Isaac Lab and
   hosted under the NVIDIA Omniverse EULA.

5. Isaac Lab and rsl_rl (simulator and learning code)
   Licence: BSD 3-Clause.  Not included; see the versions pinned in configs/.

NOT INCLUDED, and why
 - data/raw/            : immutable inputs, never redistributed (repository rule 4)
 - */*.parquet          : annotation-derived columns, licence unknown (see 2)
 - pretrained checkpoints: no licence document was found  [unknown]
 - detection `test` split: never opened (repository rule 11); no artefacts exist

PROVENANCE OF THIS COPY
 - Original commit: {head}
 - This public history: {public or "(see RELEASE_COMMIT_MAP.csv)"}
 - Hashes written inside documents and result files refer to the ORIGINAL
   history. Use RELEASE_COMMIT_MAP.csv to translate them.
""", encoding="utf-8")

    def v(key: str) -> str:
        return n[key]

    (out / "README.md").write_text(f"""# What part of fly connectome wiring helps a humanoid dodge?

A pre-registered, readout-fixed closed-loop comparison.
Author: Dongwon Park, EMSYS Robotics (<<CONTACT_WITHHELD>>).

## The question

A fly escapes a looming object in tens of milliseconds, and the wiring that
carries that decision is now available as a dense connectome. This study takes a
circuit *out* of that wiring by a mechanical rule -- the descending neurons that
receive at least {v("N05")} synapses from the seed cell types LC4 and LPLC2,
{v("N01")} cells of {v("N02")} types with {v("N03")} edges -- gives it to a
Unitree G1 humanoid in simulation, and asks whether it decides *when* and
*which way* to dodge a thrown ball as well as an engineered detector does. The
body, the frozen low-level controller, the reward and the tuning budget are held
fixed; only the signal reaching the upper layer changes. Every decision was
registered before the run that tested it, and results are reported whether they
favour the hypothesis or not.

## Main results (second study, controller v5, no learning in the upper layer)

Every value below is generated from `paper/numbers.csv`, which binds each number
to an archived result file; `make paper-check` re-verifies them.

| What was measured | Value | Note |
|---|---|---|
| Intact giant-fibre wiring minus global shuffles, primary readout | {v("N244")} to {v("N242")} | five shuffle realisations, all intervals exclude zero |
| Same, secondary readout | {v("N267")} to {v("N266")} | three of the five marked uncertain (decoder quality gate, lowest direction accuracy {v("N278")}) |
| Hemisphere-preserving shuffles minus intact, primary readout, all five | {v("N250")} to {v("N406")} | every interval excludes zero, so the shuffle dodges more; all five marked uncertain (false-alarm gaps {v("N412")} to {v("N413")}) |
| Same pair, secondary readout (s3) | {v("N271")} | opposite sign to the primary readout |
| Synaptic input sum at the giant fibre, shuffled / intact | {v("N262")}x, {v("N263")}x, up to {v("N264")}x | the shuffle controls do not hold this fixed |
| Capture-level direction accuracy, global shuffles | {v("N321")} to {v("N322")} | capture level, not a closed-loop verdict |
| Capture-level direction accuracy, hemisphere-preserving | {v("N323")}, {v("N324")} | as above |
| Circuit readout minus engineered detector, 5.4 m | {v("N281")} | all cells marked uncertain (false-alarm gap {v("N194")}) |
| Same, 7.4 m | {v("N283")} | sign turns over between 6.4 and 7.4 m |
| Same pair with the realised false alarms matched | {v("N421")} [{v("N422")}, {v("N423")}] | exploratory: only the circuit readout can be moved, so this is its lower bound. The overall ordering reverses; the distance dependence stays |
| Floor and ceiling in the same cells | {v("N395")} / {v("N397")} | no-detector lower bound (always or never alarming) against an oracle alarm at a 0.54 s lead |
| Same-cell-count structure pair (H2), first study (learned) | +{v("N130")} | |
| H2, second study primary readout | {v("N196")} | opposite sign to the first study |
| H2, second study secondary readout | {v("N200")} | opposite sign again |
| Hit-based body limit, offset aim / centre aim | {v("N213")} s / {v("N214")} s | oracle alarm, no detector |
| Circuit cost | {v("N38")} ms per frame | measured |

Reading, in the words of the paper: the intact wiring beats every global shuffle
of it in both readouts; we *hypothesize* that the structure doing the work is
mainly the left-right separation, and the hemisphere-preserving comparison
reverses sign with the readout; the same-cell-count structure claim reverses
with the controller, the alarm calibration and the decoder fit, so the measured
fact is that the difference exists in several conditions with different
directions. Marks of uncertainty are kept as they appear in the paper.

## Second-study conditions

Ball at 10 m/s; four clearance distances 4.4, 5.4, 6.4 and 7.4 m crossed with
two aims (offset 0.15 m, required displacement 0.22 m; centre aim, 0.37 m).
The robot must stand still before the throw (four-part test, settling length
1.8 s); the launch time is drawn uniformly from [L, L+2.0] s and is independent
of the robot's state. Upper-layer commands at 50 Hz, physics step 0.00125 s,
maximum lateral dodge command 2.0 m/s, camera pitch correction -3.4 deg.
Detectors are calibrated at a common false-alarm ceiling of 0.10 with one
threshold shared by the four distances; the realised false alarm differs between
detectors and is reported in every table. Two readouts are reported throughout
(decoder fitted on development clips; decoder fitted on the robot calibration
capture). The detection `test` split was not opened: all numbers come from the
development split. Detection development split: {v("N08")} clips, {v("N09")} of
them approaches.

## Reproducing

```bash
make test            # unit tests (strips PYTHONPATH; see the Makefile)
make paper-check     # re-verify every number against results/ and the references table
make refs-gate       # fail if a cited reference is unverified
python -m src.eval.e0 --split dev        # detection stage, path B
python -m src.eval.compare --split dev   # detector comparison under one budget
python -m src.eval.ablations --split dev # removal experiments
```

The closed-loop experiments need Isaac Lab and are driven by the chain scripts
in `scripts/` (`<D-number>_*.sh`), each of which writes its state to
`runs/<name>/state.log` and refuses to continue if an earlier step failed.
Result files in `results/` carry a `_provenance` block with the source path and
hash; `results/MANIFEST.csv` lists them.

## Videos

The videos are attached to the GitHub Release rather than committed, as
section-wise zip archives. `VIDEO_INDEX.csv` in this repository lists every
video with its detector, distance, outcome and bearing side; each bundle's
`INDEX.md` adds the remaining time after the alarm and the selection rule that
chose the scene. The scenes were drawn by a registered rule from a
recording-only random stream, not picked by eye, and empty cells are reported as
empty rather than filled with a substitute.

## Pre-registration evidence

`docs/decisions.md` holds one row per decision (D01 onwards), each registered
*before* the run that tested it, and `docs/progress.md` one row per step with
its commit. The commit dates are the evidence: a decision row appears in a
commit that precedes the commit carrying its result.

This public repository was produced from a private original by rewriting author
names and e-mail addresses and by redacting local paths and the machine name.
That rewrite changed every commit hash. `RELEASE_COMMIT_MAP.csv` maps each
original hash to its public hash with the author date and the decision numbers
mentioned in the subject, so hashes written inside the paper, the decision log
and the result files -- which refer to the original history -- can still be
located here.

## How to cite

Preprint: TechRxiv (IEEE). The DOI is added here once the preprint is posted;
it is deliberately not written into the manuscript.
Data and code: this repository; see LICENSE (code, MIT), LICENSE-DATA
(data, figures and videos, CC BY-NC 4.0) and NOTICE (third-party terms, and what is
not included and why).
""", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--mit-body", default=str(PROJECT_ROOT / "docs" / "mit_license_body.txt"),
                        help="MIT 본문 (GitHub licence API에서 받아 둔 파일)")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if PROJECT_ROOT in out.parents or out == PROJECT_ROOT:
        print(f"[export] 사본 폴더가 원본 안이다: {out}")
        return 1
    out.mkdir(parents=True, exist_ok=True)

    rows, skipped = copy_snapshot(out)
    with (out / "RELEASE_HASHES.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "original_sha256", "release_sha256",
                                                "changed", "rules"])
        writer.writeheader()
        writer.writerows(rows)
    changed = [r for r in rows if r["changed"] == "yes"]
    (out / "EXCLUDED.txt").write_text(
        "라이선스 [모름] 또는 공개 대상 아님 (D366)\n" + "\n".join(sorted(skipped)) + "\n",
        encoding="utf-8")

    mit = Path(args.mit_body)
    if mit.is_file():
        write_release_docs(out, mit.read_text(encoding="utf-8"))
    else:
        print(f"[export] MIT 본문 파일이 없다: {mit} - LICENSE를 만들지 않았다")

    video_summary = {}
    index = video_rows()
    if index:
        with (out / "VIDEO_INDEX.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(index[0]))
            writer.writeheader()
            writer.writerows(index)
    if not args.skip_videos:
        video_summary = write_videos(out)

    report = {
        "files_copied": len(rows),
        "files_changed": len(changed),
        "files_excluded": len(skipped),
        "bytes_copied": sum((out / "snapshot" / r["path"]).stat().st_size for r in rows),
        "video_index_rows": len(index),
        "media_sections": media_sections(),
        "video_zips": video_summary,
    }
    (out / "EXPORT_REPORT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[export] 사본 {len(rows)}개 · 치환 {len(changed)}개 · 제외 {len(skipped)}개 "
          f"· {report['bytes_copied'] / 1048576:.1f} MB -> {out}")
    for group, info in video_summary.items():
        print(f"[export] {group}: {info['files']}개(mp4 메타 제거 {info['stripped_mp4']}) "
              f"-> {info['zip']} {info['zip_bytes'] / 1048576:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
