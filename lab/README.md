# Interactive GF-to-G1 Robot Dodge Laboratory

[확실] The `#lab` view has four strictly separated modes:

| Mode | Where it works | What it shows |
|---|---|---|
| **Robot dodge** (orange, default) | any host, including GitHub Pages | 10 **precomputed real runs** of the full loop (local real computation below) with the GF circuit and the symmetric decoder **G1sym**, one per launch direction, under the D450 launch conditions. Each run was executed once on the authors' machine on 2026-11-30 and is played back as recorded: a **real G1 appearance video** rendered from the recorded joint angles, a skeleton from the recorded body positions, the camera crops fed to the worker, alarm, command and contact. Exploratory, not D450/D452 evidence. |
| **Recorded replay** (violet) | any host, including GitHub Pages | archived per-step episodes of the registered **D450** (256 balls) and **D452** (96 mirror pairs) runs, all three conditions on the same ball. Nothing is computed. A setting no recorded ball has is refused, never substituted or interpolated. |
| **Local real computation** (green) | your machine with the lab server | a new exploratory closed-loop episode per condition (below) |
| **Remote real computation** (grey) | nowhere yet | design only: [REMOTE_GPU_DESIGN.md](REMOTE_GPU_DESIGN.md) |

Robot-dodge data is published by `scripts/build_gallery.py` from the local run folders (`output/lab_runs/`, not public). It only
rounds values, moves the camera crops into a separate file loaded on demand, and replaces absolute local paths. `--verify`
checks every published file against the SHA-256 in `data/lab_gallery/index.json`. Grid: bearing ±3/±8/±13/±18/±23°, aim 0.15 m on
the approach side, distance 6 m, 10 m/s, launch 1.2 s, seed 20261130, condition G1sym (all inside the D450 envelope).
A first grid (±30/±15/0° × aim −0.3/0/+0.3 m, three conditions) lay outside that envelope, where the decoders were not
calibrated; it was replaced and is not published. Videos: `lab/backend/render_gallery_video.py` draws the g1.usd visual
meshes by forward kinematics from each step's recorded joint angles and root pose (research CPU renderer used for the
D435/D445 videos), after checking that the FK link positions reproduce the recorded body positions (max error in
`data/lab_gallery/render_check.json`). No physics is re-run.
Single runs are not reproducible outcome by outcome (RTX frames vary; see the history table of the local mode).

**Language.** A button in the header switches the whole site, including canvas labels, between English and Korean
(`web/i18n.js`, dictionary `web/i18n-ko.json` built by `scripts/build_i18n.py`; `--coverage` lists rendered text without a
translation, collected with `lab/tests/collect_strings.mjs`). Identifiers, numbers, file names and archived record fields stay as recorded.

Replay data is built from the archived records by `scripts/build_replay.py`. It is deterministic, and
`--check` verifies the committed copy byte for byte. Speed (10.00 m/s) and launch distance (6.00 m) are
measured from the recorded ball flights, not assumed. The per-condition avoid totals reproduce the registered numbers:
D450 G0 178 / G1sym 231 / TTC 169 of 256, and D452 135 / 187 / 138 of 192 (= the published left + right counts).
D450/D452 did not store camera crops, instantaneous GF spikes or limb positions, so replay shows score, latch, decoded
side, L4 command, robot root pose, ball and hit flag only. The robot is drawn as a neutral marker at the recorded root
position with a heading tick, and no limb motion is generated.

When no recorded ball has exactly the chosen setting, the nearest recorded balls are listed with their differences.
Loading one **moves the editor to that ball's own values** and states *"Shown: a recorded ball, not your setting"*, with
the differences. If the setting is changed afterwards, the shown replay is marked **stale** and dimmed, so a recorded
outcome is never displayed as the result of a setting nobody ran.
The other 439 manifest records are aggregate results, diagnostics or videos with no per-step episode state.
They cannot drive an interactive replay.

[확실] A local, working prototype. You place a ball in a 3D editor, fire it, and watch one real closed-loop
episode per condition:

```
RTX head camera → grey crop → encoder → LC4/LPLC2 input rates → GF circuit (brian2, 345 neurons, 1,160 edges)
  → condition's alarm decoder + threshold + 2-frame confirmation → direction decoder → L4 DodgeCommander
  → Unitree G1 R0clip policy (sha f7d9a189…) → PhysX → ball-contact hit judgment
```

Every box is **the frozen research code** (`~/connectome_pilot`, HEAD `53c833f2`), imported read-only.
Nothing in this folder re-implements a neural model, a decoder or a controller.

## Run it

Requirements: the frozen research checkout with its `.venv` (brian2, pandas), the Isaac Lab conda
environment, an NVIDIA RTX GPU. Paths can be overridden with `CONNECTOME_PILOT_ROOT`,
`LAB_ISAAC_PYTHON`, `LAB_RUNS_DIR`.

```bash
python3 scripts/build_site.py
python3 lab/backend/lab_server.py          # prints http://127.0.0.1:8768/connectome-looming-alarm/#lab
```

The server binds to 127.0.0.1 only and starts one single-environment Isaac Lab process. It was ready in
12–15 s with a warm shader cache; a cold cache takes minutes. It holds about 3 GB of GPU memory while
idle, and **exits by itself after 20 idle minutes** (`--idle-minutes`, 0 = never), freeing the GPU. The page then shows
*engine idle stopped* with a **Start engine** button (`POST api/lab/engine/start`). Ctrl-C or SIGTERM
on the server stops the engine gracefully (`_stop` file, then SIGTERM, then SIGKILL to its process group). A
condition that runs longer than 600 s is aborted and reported (`--run_wall_s`). Each condition costs about 38 s of physics plus about 22 s of CPU diagnostic replay.
Runs are written to `output/lab_runs/<run_id>/`, which is git-ignored. Ctrl-C stops the server and the engine.

## What is real, what is replayed, what is simplified

| Shown on the page | Kind | Source |
|---|---|---|
| Outcome, alarm time, decoded side, L4 command, robot body positions, ball, contact | **real computation, this run** | live Isaac episode + live research worker |
| Alarm score, latch, cumulative GF L/R feature | **real computation, this run** | live worker diagnostics (`last_diagnostics`) |
| Instantaneous LC4/LPLC2 rates and GF spikes per hemisphere | **diagnostic replay of this run** | `gf_replay.py` re-feeds the exact crops the worker received; shown only if the replay reproduces the live score (\|Δ\| ≤ 1e-4) and latch at every step, otherwise hidden |
| Robot figure | drawing of recorded state | skeleton through recorded body origins, not a mesh render |
| Static page without server | no computation | says so; launching is disabled |

Existing recordings stay in **Compare**. They are never presented as a new launch, and new launches are never
mixed into D450/D452 numbers. Each run is labelled *exploratory* and states whether its geometry lies
inside the D450 envelope (10 m/s, 6 m, |bearing| 0.25–26°, aim ±0.15 m on the approach side, launch 1.0–1.5 s).

## Conditions

| UI | Detector | Alarm decoder | Threshold file |
|---|---|---|---|
| G0 | `circuit_gf` | `reports/f3_alarm_decoders.json` (WorkerSignal default) | `reports/f3_alarm_timing_v5c_pooled_fa010.json` (0.210976) |
| G1sym | `circuit_gf` | `reports/d443/alarm_decoders_g1sym.json` | `reports/d443/alarm_timing_g1sym.json` |
| TTC ⑦-d321 | `ttc_integrator` | `reports/f3_alarm_decoders.json` | `reports/f3_alarm_timing_v5c_pooled_fa010_d321.json` (0.388309) |
| NO-DODGE | none | none | command 0 (contact reference) |

The engine refuses to start if these differ from `f4_d445_plan.ARMS` / `f4_d446_plan.TTC_ARM`, if
the R0clip profile check fails, if the TTC calibration gate fails, or if the research HEAD or any
closed-loop source file differs from the frozen commit. `config.json` of each run carries SHA-256
hashes of every decoder and threshold file used.

## Differences from the D450 runner (written into each run record)

* 1 environment instead of 32, and a fresh detector worker per run. This is the worker's first-episode RNG stream, so the same seed gives the same Poisson input noise.
* The ball plan comes from the user. `torch`/`numpy` are reseeded with the run seed before the reset.
* No gate/reset-check blocks and no budget logic. Body positions and the worker's crops are stored for display.
* Scene startup seed `20261130` (mass draw). The reserved final seed `20271119` is refused.

## Reproducibility (measured)

One setting (−12.5°, aim −0.15 m, 10 m/s, 6 m, launch 1.2 s, seed 20261130, G0/G1sym/TTC) was run **three
times**. A G0 seed-7 launch was also run twice.

| What | Across repeats with the same seed |
|---|---|
| Robot root and ball positions, the ball's projected image position | **identical** (ball 0.0 mm difference through launch + 15 steps) |
| Reset yaw, neural Poisson seed | identical |
| Neural side given the recorded frames | exact: the replay reproduces the live score to 1.5e-8 and the latch at every step |
| Camera frames | **differ** from the first frame: before launch max 6–20 grey levels (mean ≤ 0.011); in flight with identical physics max 10–51 (mean ≤ 0.039), mostly on and around the ball; no frame offset (renderer, DLSS active) |
| Alarm time (step index) | G0 72 / 73 / 67, G1sym 68 / 67 / 68, TTC 72 / 74 / 72 |
| Outcome | G1sym avoid ×3, TTC hit ×3, **G0 hit, hit, avoid**: an outcome changed |

Why: the geometry is identical, so the variation comes entirely from the RTX renderer's images of the moving ball
(plus a stale reset frame for the first condition of a job). G0 is the most sensitive. Its registered
decoder outputs discrete probability levels, and one level (0.21098) lies 0.000004 above the registered threshold
0.210976. A few changed pixels decide whether a frame crosses, and the 2-frame confirmation then moves the alarm
by several steps. The registered D450 data has the same exposure: in 34 of 256 G0 alarms a confirming frame
scored within 0.0005 of the threshold. D450 measured each ball once, with this renderer variability included.
This observation changes no registered result. It means **a single interactive run near the decision boundary is one
sample, not a deterministic answer.**

What can be improved without changing the scientific model:
* *Done:* every run stores the exact crops the detector saw, so any run's neural computation can be re-evaluated exactly.
  The history view groups runs with identical settings and shows outcomes and the alarm-time spread per condition. Result
  badges say that camera frames, and so single-run outcomes near the boundary, are not reproducible.
* *Possible, lab-only option:* render warm-up frames after reset. This removes only the stale-reset-frame part and changes the
  protocol relative to D450, so it would be labelled and off by default.
* *Not adopted:* deterministic renderer settings (anti-aliasing or denoiser off) would change the stimulus images the
  decoders and thresholds were calibrated on. That is a change of experimental conditions, not a fix.
* *Proposed (needs approval):* repeat one or a few settings 10× per condition (≈ 30 single-env episodes and ≈ 35 GPU-minutes per
  setting) and show outcome frequencies instead of a single outcome for interactive results.

## Tests

```bash
python3 scripts/build_replay.py --check                          # replay data = archived records, byte for byte
python3 -B -m unittest discover -s tests -p 'test_lab.py' -v     # geometry, validation, envelope, API refusals, replay totals
npm run test:web                                                  # includes static-mode Lab checks (jsdom)
node lab/tests/chrome_check.mjs --launch --out /tmp/lab-chrome    # real Chrome, real launch (needs the server)
node lab/tests/chrome_check.mjs --static --replay --url http://127.0.0.1:8767/connectome-looming-alarm/#lab
node lab/tests/chrome_site_check.mjs --url http://127.0.0.1:8767/connectome-looming-alarm/            # all 8 views, 110 videos, links, SHA-256 (add --width 390 --height 844)
```

See [PAGES_FEASIBILITY.md](PAGES_FEASIBILITY.md) for why GitHub Pages cannot run the same computation.
