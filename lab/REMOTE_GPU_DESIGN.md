# Remote real computation: design (not deployed)

[확실] Status: **design only.** No server, account, domain or paid resource has been created. The
website's *Remote real computation* tab is disabled and sends nothing. Deployment needs explicit approval
of the open decisions in §8.

The goal: a researcher anywhere opens the public atlas and launches a ball, and the **same frozen research
loop** that the local lab runs (Isaac Lab physics, RTX head camera, brian2 GF circuit or TTC, registered
decoders, R0clip G1 policy) computes it on a GPU we operate. Results come back labelled *remote real
computation · exploratory*, separate from recorded replay and from D450/D452.

## 1. Measured resource profile (this machine, 2026-11-30)

| Item | Measured | Notes |
|---|---|---|
| GPU | RTX 5090 32 GB, driver 580.159.04 | Isaac Sim 6.1.0, Isaac Lab 32.0.0, torch 2.12.0+cu130 |
| Engine VRAM, idle after start | 3.0 GB | single environment, 160×120 RTX camera |
| Engine start | 12–15 s with warm shader cache | the first start on a fresh cache takes minutes `[추정]`; bake the cache into the image |
| One condition (6 s simulated) | 36–39 s wall: physics + live GF/TTC worker | NO-DODGE alone: 14 s, so the brian2 worker (≈70 ms per 20 ms step, one CPU core) dominates |
| Diagnostic replay | about 22 s CPU per worker condition | can run on a CPU pool and overlap the next job's physics |
| Output per condition | about 1.4 MB (npz 0.21 MB + display JSON 1.16 MB + replay 0.02 MB) | a 3-condition run directory measured 7.7 MB |
| Software footprint | Isaac env 36 GB, research checkout 25 GB (most of it is data not needed at runtime), research venv 0.7 GB | a runtime image needs only the code, configs, decoders and the 7.5 MB checkpoint |
| Reproducibility | physics and neural noise identical for the same seed; RTX frames of the moving ball differ, so alarm steps vary (G0 72/73/67) and one G0 outcome flipped in 3 repeats | show outcome frequencies over repeats, see README "Reproducibility" |

**GPU class constraint** `[추정 — verify against the Isaac Sim 6.1 system requirements before buying]`: the head
camera uses Isaac Sim's RTX renderer, which needs RT cores. Data-center parts without RT cores (A100, H100)
are listed by NVIDIA as unsupported for Isaac Sim rendering. Candidates are RTX-class parts: L4, L40S, A10G,
RTX 6000 Ada, or consumer RTX 4090/5090 on bare metal.

## 2. Architecture

```mermaid
flowchart LR
  U[Researcher's browser<br/>GitHub Pages atlas] -- HTTPS, bearer token --> G[API gateway<br/>TLS, CORS = Pages origin,<br/>rate limit, auth]
  G --> A[Job API<br/>validate_request, quota check]
  A --> Q[(Queue + job DB<br/>Postgres)]
  W1[GPU worker 1<br/>isaac_engine.py, 1 job at a time] -- pull --> Q
  W2[GPU worker N] -- pull --> Q
  W1 --> C[CPU replay pool<br/>gf_replay.py]
  W1 --> O[(Object storage<br/>results, 14-day TTL)]
  C --> O
  A -- signed URLs --> U
  M[Metrics, logs, alerts] -.-> W1 & A & Q
```

* **Frontend:** the existing static atlas. The Remote tab calls the API origin. All result labels stay as now, with a third colour.
* **Job API:** reuses `research_link.validate_request` and `envelope()` unchanged. It accepts JSON only (≤ 4 KB) and returns a job id.
* **Queue:** Postgres table plus `SELECT … FOR UPDATE SKIP LOCKED` (no extra broker). One row per job: user, config, state, timestamps, worker, cost seconds.
* **GPU worker:** a container from a pinned image: Isaac Sim 6.1 + Isaac Lab 32.0.0 + the research checkout at `53c833f2`, read-only, with the closed-loop source hash checked at start (already in `research_status`). It runs the existing engine loop. One environment, one job, sequential conditions.
* **CPU replay pool:** move `gf_replay.py` off the GPU node, so a GPU serves the next job while the previous job's replay runs.
* **Storage:** results are written once to object storage and read through short-lived signed URLs. Raw npz downloads are optional.

## 3. Queue, limits and fairness (proposed defaults, adjustable)

| Control | Proposed default | Enforced where |
|---|---|---|
| Active jobs per user | 1 running + 2 queued | Job API |
| Launches per user per day | 20 | Job API (DB counter) |
| Conditions per launch | ≤ 4 (G0, G1sym, TTC, NO-DODGE) | `validate_request` |
| Episode length | ≤ 7.5 s simulated (`episode_seconds`) | engine |
| Wall time per condition | 600 s (`--run_wall_s`), then failed and reported | engine |
| Wall time per job | 30 min including queue wait, then cancelled | scheduler |
| Global queue length | 50; above it, new jobs get HTTP 429 with the expected wait | Job API |
| Concurrency | 1 job per GPU; N GPUs = N concurrent jobs | worker count |
| Idle GPU | engine exits after 20 idle minutes (implemented); node scales to zero after 30 min | engine + autoscaler |

Fairness: round-robin across users with queued jobs (pick the oldest job of the user with the fewest recent
GPU seconds), so no single user can fill the queue.

## 4. Throughput and cost model (inputs to fill in)

Per launch with *k* worker conditions (G0/G1sym/TTC) and *n* NO-DODGE:

* GPU occupancy ≈ 38 s × k + 14 s × n (replay offloaded), or + 22 s × k if the replay stays on the GPU node.
* A typical 3-condition launch holds the GPU for about 114 s. One GPU serves about **31 such launches per hour** at full utilisation (20 per hour with the replay on-node).

```
cost per launch      = P_gpu_hour × (occupancy_s / 3600) / utilisation
                     + P_cpu_hour × (22 s × k / 3600)
                     + storage_GB_month × 0.007 GB × retention_months + egress_GB × 0.0035 GB per view
monthly fixed (warm) = P_gpu_hour × 730 h      (one always-on GPU node)
monthly (scale-to-0) = P_gpu_hour × busy_hours + cold_starts × start_s / 3600 × P_gpu_hour
```

For every 1.00 of GPU price per hour, a 3-condition launch costs about 0.032 at full utilisation. At 25 %
utilisation it costs about 0.13. Fill in quotes for: GPU instance (RTX-class, ≥ 16 GB VRAM, ≥ 8 vCPU,
≥ 32 GB RAM, ≥ 100 GB disk for the image), CPU replay instances, object storage, egress, domain + TLS,
and log retention. No price is asserted here.

**Cheaper alternative for most visitors: expand the recorded replay.** The research batch runner simulates
32 environments in parallel. The whole D450 confirmation (256 balls × 3 conditions plus gates) took 47 GPU-minutes.
A registered grid of new conditions (other distances and speeds, NO-DODGE, more seeds) would cost about one GPU-hour
per 256-ball set on existing hardware, run once with approval. It would then publish as *recorded replay* on Pages with
no server. It could also record the camera crops and GF spikes that D450 did not store. A remote service is still
needed for truly arbitrary single launches.

## 5. Access control

* **Identity:** invite tokens for a closed beta. Later, OAuth (GitHub or ORCID) with an allow-list or an
  automatic tier. The API uses bearer tokens in the `Authorization` header and no cookies, so cross-site request
  forgery has nothing to ride on.
* **CORS:** allow only `https://dan22dongwon.github.io`. Preflight is required for `application/json` POSTs.
* **Roles:** `user` (launch within quota), `maintainer` (raise quotas, cancel jobs, see all logs). No anonymous launches.
* **Abuse:** per-IP and per-token rate limits at the gateway. The admin endpoints sit on a private network, not the public API.

## 6. Server security

* No user code runs. The only input is six numbers, a seed and a list of condition names, validated by the
  same code as locally (finite numbers, demo limits, reserved seed refused, known conditions only).
* GPU workers run without inbound ports and pull jobs from the database, with egress limited to the queue and storage.
  Containers run as non-root with a read-only root filesystem and image, a writable temporary directory only, dropped
  capabilities and a seccomp default profile. The NVIDIA container toolkit is the only device access.
* The research checkout and checkpoint are baked into the image and verified by hash at start. The engine refuses to run on any mismatch (already implemented).
* Secrets (database URL, storage keys, OAuth client) live in the platform's secret store, never in the repository.
* TLS at the gateway, HSTS, security headers. Results are served only through signed URLs that expire in 15 minutes.
* Logs: request id, user id, config, timings and outcome, kept for 90 days. No IP addresses beyond what the gateway needs for rate limiting.
* Patch cadence for the image, plus a dependency scan in CI. The existing `security_scan.py` keeps guarding the repository.

## 7. Labelling on the page (implemented for the local and replay tiers)

| Tier | Colour | Banner | Computes? |
|---|---|---|---|
| Recorded replay | violet | RECORDED REPLAY · NO COMPUTATION | no, archived registered episodes |
| Local real computation | green | LOCAL REAL COMPUTATION · engine … | yes, on the visitor's own machine |
| Remote real computation | grey, dashed | REMOTE REAL COMPUTATION · NOT AVAILABLE | planned; would compute on our GPU |

Remote results would carry the same exploratory label as local ones and never appear in D450/D452 tables or figures.

## 8. Open decisions before any deployment

1. Approval to create paid resources, plus a budget ceiling and an automatic shutdown at that ceiling.
2. Licence review for hosted operation: the Isaac Sim licence terms for providing simulation as a remote service, Unitree
   asset attribution, and the research code and data licences for derived outputs served to third parties.
3. Who may launch (closed beta list or public sign-in) and the quota numbers in §3.
4. Retention and privacy statement for user ids and results.
5. Whether to first fund the cheaper *expanded recorded replay* (§4), which needs no server at all.
