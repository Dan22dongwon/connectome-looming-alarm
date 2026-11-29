# Interactive Lab: public release candidate (not published)

[확실] Prepared 2026-11-30 on branch `feature/interactive-lab`. **Nothing has been pushed or deployed.** Publishing
needs the approvals in §6.

## 1. Public state today (read-only check)

* Repository `Dan22dongwon/connectome-looming-alarm` is **public**. `origin/main` = `96b24f0`; tag `v1.0.0` = `909d879`.
* GitHub Pages is live (workflow build, `PUBLICATION_APPROVED=true`) and serves `96b24f0`. The live `app.js` is
  byte-identical to `96b24f0`, and `lab.js` returns 404 there: **the Interactive Lab is not public.**
* The candidate adds commits `d22253a`, `063c15f` and the final commit of this step on top of `96b24f0`. Nothing is rewritten.

## 2. What would become public

| Path | Files | Served on Pages? | Content | Licence / asset status |
|---|---|---|---|---|
| `web/lab.js`, `web/lab.css` (+ small edits to `web/app.js`, `web/index.html`) | 4 | yes | the `#lab` view | project code |
| `data/replay/d450/`, `data/replay/d452/` | 450 JSON (≈ 20 MB) | yes | per-step values copied from the already-public `data/recorded_npz/` and `data/d45x_episodes.csv` | derived simulation outputs, same status as the public npz; no robot model, mesh or checkpoint |
| `scripts/build_replay.py` | 1 | yes (scripts/ is copied) | deterministic builder; `--check` re-verifies byte for byte | project code |
| `lab/backend/*.py` | 4 | **no** (repository only) | local real-computation server, Isaac engine, CPU replay | project code; **runs only with non-distributed inputs** (§3) |
| `lab/tests/*.mjs`, `tests/test_lab.py`, `tests/web_dom.mjs` | 5 | no | tests | project code |
| `lab/*.md` (README, PAGES_FEASIBILITY, REMOTE_GPU_DESIGN, this file) | 4 | no | documentation | project docs |
| `README.md`, `README.ko.md`, `SHA256SUMS` | 3 | yes | one paragraph each; checksums regenerated from the tracked file list | — |

Never public: `output/lab_runs/` (local runs, git-ignored), the research repository, Isaac Sim, the Unitree G1 USD/meshes, and
the R0clip checkpoint. The branch diff contains **0** files of type usd/usda/usdc/pt/pth/onnx/ckpt/stl/obj/dae/urdf/mjcf
(checked by extension), and `tests/test_release.py::test_no_restricted_binaries_in_release` passes.

## 3. What a visitor can and cannot run

| Mode | GitHub Pages | Local clone |
|---|---|---|
| Recorded replay (D450 256 balls, D452 96 pairs) | **yes** | yes |
| Local real computation | disabled, labelled | only with Isaac Sim 6.1 / Isaac Lab, the frozen research checkout (`53c833f2`, not public), the G1 asset obtained through the upstream route and the R0clip checkpoint. The public repository alone **cannot** run it. |
| Remote real computation | disabled, labelled "planned" | — (design only) |

## 4. Size and hosting

* The built `dist/` is **311 MB in 3,342 files**; the replay data adds about 20 MB to the live 96b24f0 build. The largest file is
  7.2 MB (`provenance/local-artifact-inventory.json`). GitHub's documented limits `[확인 필요: verify current docs]`:
  a published Pages site ≤ 1 GB, a file ≤ 100 MB for push, soft bandwidth 100 GB/month. The candidate is within all three.
* Downloads used by the replay (`data/replay/...json`, `data/recorded_npz/...npz`) resolve under the site root. The link check
  (2,780 manifest paths) and the browser link sweep (374 links on 8 views) both found 0 failures.

## 5. Verification of the candidate

Results are listed in the final report and reproducible with the commands in `lab/README.md`:
`verify.py`, unit tests, `npm run test:web`, `check_site_links.py`, `security_scan.py --history`,
`sha256sum --check --strict SHA256SUMS`, `build_replay.py --check`, and real Chrome 149 runs of
`lab/tests/chrome_site_check.mjs` (desktop and 390 px) and `lab/tests/chrome_check.mjs --static --replay` (desktop and 390 px).

## 6. Approvals needed before publishing

1. **Push** `feature/interactive-lab` (and the merge target): a PR into `main`, or a direct merge.
2. **Pages redeploy** of the merged commit (manual `workflow_dispatch`).
3. *Decided:* the internal reproducibility audit stays local and is not part of the repository or its history.
4. Whether `lab/backend/` should be public at all, given that it cannot run without the non-public research checkout.
5. A tag or release for the candidate (for example `v1.1.0-rc1`), if wanted.
