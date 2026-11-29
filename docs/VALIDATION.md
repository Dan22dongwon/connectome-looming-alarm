# Validation record

[확실] Executed locally on the frozen source baseline 53c833f23ec958aae718705f0c674b6f70a342a6. No scientific manuscript, preregistration, existing result or raw input was edited.

| Check | Actual result |
|---|---|
| Fresh Python 3.12.15 venv, no analysis packages | D450 reaggregation PASS using the standard library |
| Fresh venv + pinned full dependency closure | D450/D452 reaggregation PASS against archived values |
| scripts/verify.py | 2,807 original/release export hashes and 988 paper-number bindings PASS |
| scripts/verify_raw.py | 2,112 episode outcomes vs 66 original NPZ files PASS; numeric arrays only, safe member metadata |
| scripts/extract_trajectories.py | All 96 displayed traces reproduced byte-identically |
| Python regression suite | 18 tests PASS; includes wrong/missing/duplicate outcome failures, overwrite refusal, credential/gzip failure checks |
| npm run test:web | DOM/code tests PASS for routes, search/detail/pagination, report archive, trajectory controls, narrow-screen canvas stacking, video play requests, figures and links; final count recorded in web-dom.json |
| Video codec/frame probe | 110/110 recordings PASS; original frame counts retained |
| Image/video metadata | 27 images and 111 video files (110 originals plus featured alias) PASS |
| Original preservation | 1,396 tracked hashes, 3,145 unique export/frozen source hashes and 29,104 auxiliary file size/mtime checks PASS; original Git status clean |
| HTTP preview | Local static index returned 200; full relative-file check recorded below |
| Rendered browser / mobile inspection | NOT TESTED: no browser is connected to the UI tool. DOM tests do not substitute for pixel/layout or browser codec playback inspection. |
| GitHub Actions / public CDN | NOT TESTED: no publication or push performed; approval pending |
| Neural / GPU / robot / PPO runs | NOT RUN |

[확실] The mobile trajectory canvas stacks its three conditions vertically below 700 px and was exercised at a 390 px DOM viewport. CSS layout uses responsive grids, wrapping navigation, scrollable tables and relative paths. Actual rendered layout remains a manual browser check. Sample plot and real-video poster artifacts were visually inspected separately.

[확실] L2 coverage is intentionally PARTIAL at record level because not every mechanism/sensitivity field was recomputed. The registered endpoint outputs that were tested match. First-study/rewiring/factorial plots retain archived aggregation rather than implying new neural/physics measurements.

[확실] Final linked-file check: 2,775 required relative artifact paths exist in the built site. Eight representative HTTP HEAD requests (index, JS, CSS, manifest, CSV, video, graph, README) returned 200. Final DOM check count: 17. See validation/site-links.json and validation/web-dom.json.
