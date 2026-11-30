# Can GitHub Pages run the Interactive Lab by itself?

[확실] **No, not the same computation.** GitHub Pages serves static files only: no server process, no GPU
access beyond what WebGL/WebGPU expose to page scripts, and no native code. Each stage of the loop:

| Stage | What the lab runs locally | In a static browser page | Verdict |
|---|---|---|---|
| Robot physics + contact | Isaac Lab / PhysX GPU, 1.25 ms physics step × 16 per policy step | No browser build of Isaac Sim, Omniverse Kit or PhysX GPU | **impossible** |
| Head camera image | RTX renderer, uniform dome light, plain floor (`f3_smoke.build`) | A WebGL camera could draw a similar scene, but different pixels change the encoder input and therefore the alarm. Even local RTX frames vary between repeats enough to move the alarm by several steps and flip a G0 outcome (README). | **not the same input** |
| R0clip G1 policy | PyTorch MLP, 310 → 37, 7.5 MB checkpoint | Could be exported to ONNX and run with onnxruntime-web | feasible, but it needs the same physics to mean anything |
| Encoder + input mapping | numpy (`src/encoder`) | Pyodide could run it; a JS port would need equivalence tests | feasible with work |
| GF circuit | brian2 LIF network, 345 neurons, 1,160 edges, dt 0.1 ms, about 70 ms per 20 ms step natively | brian2's code generation does not run in Pyodide. A JS/WASM port is a **re-implementation** and must be verified spike-for-spike against brian2 on recorded crops before it may carry the research name. | re-implementation only |
| Decoders, threshold, L4 | small numeric rules | trivially portable | feasible |

A browser-only version could replace PhysX with MuJoCo-WASM and a G1 MJCF model. That is a different simulator, with a
sim-to-sim gap, a policy not trained there, and a different camera. Its results would be a **simplified
demonstration**, not research results, and would have to be labelled that way everywhere.

## What the public site does instead (implemented)

* **Robot dodge** (precomputed real runs) works fully on a static host: 15 launch settings × 3 conditions, each one real execution done in advance on the authors' machine and played back as recorded (about 1 MB per setting plus 2 MB of camera crops loaded on demand). It covers only those 15 settings; any other setting still needs real computation.
* **Recorded replay** works fully on a static host. All 256 D450 balls and 96 D452 mirror pairs can be replayed,
  each with G0, G1sym and TTC on the same ball, using archived per-step data (`data/replay/`, built by
  `scripts/build_replay.py`). The 3D editor chooses which recorded ball to show. Exact or nearest matches are listed
  with their differences. A setting outside the recorded conditions is refused with the reasons, never substituted.
* *Local real computation* is visible but disabled on a static host. On a non-loopback host the page never probes for
  a server.
* *Remote real computation* is shown as planned and disabled (see [REMOTE_GPU_DESIGN.md](REMOTE_GPU_DESIGN.md)).
* Recorded simulator videos stay under **Compare**, labelled as recordings. Local run outputs are git-ignored and not
  part of any release.

## If a browser tier is wanted later

1. Port the encoder + GF circuit to WASM and pass an equivalence gate: spike counts per 20 ms step identical
   (or within a pre-registered tolerance) to brian2 on the recorded crops of local lab runs.
2. Feed it **recorded** camera crops from a local lab run (replay, labelled *replay*), never new launches.
3. Any new-launch browser mode with MuJoCo-WASM gets its own label *simplified demonstration*, separate
   colours, and no numbers placed next to D450/D452 values.
