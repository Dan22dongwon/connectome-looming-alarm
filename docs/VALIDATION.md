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

## Resume verification — 2026-11-29

[확실] Repeated the complete 18-test Python suite and 17-check web DOM suite, 2,807 export hashes, 988 paper-number bindings, all 2,112 episode outcomes against 66 NPZ files, D450/D452 registered reaggregation and byte-identical regeneration of 96 trajectories. All passed. The original research HEAD remains 53c833f23ec958aae718705f0c674b6f70a342a6 with a clean working tree. Evidence: [resume-20261129.json](../validation/resume-20261129.json).

[확실] Fresh public Git history at c34ea462f492559fec771d7551495f730288ccdf was scanned: 2,870 blobs/commits, one commit, no findings. The file scan covered 2,893 files and found no file larger than 10 MB. Evidence: [security-history-c34ea46.json](../validation/security-history-c34ea46.json). This attests the named snapshot; rerun `python scripts/security_scan.py --history` on the exact release HEAD immediately before publication.

[확실] SHA256SUMS covers the release's tracked files except itself. Run `sha256sum --check --strict SHA256SUMS` from the repository root. Both workflows now require checksums, full-history scanning and built-site artifact links to pass. Cloud workflow execution and rendered PC/mobile video playback remain untested until the required services are available; local DOM tests are not a substitute.

[확실] After the final workflow/download changes, both regression suites passed again; 2,778 built-site artifact paths and eight representative local HTTP responses passed. Evidence: [final-local-20261129.json](../validation/final-local-20261129.json). The full-tree checksum list is regenerated together with this report.

[확실] Final local browser recheck used actual Chromium at 1440, 768 and 390 px. The seven routes retained their URL and moved focus to the main landmark when the skip link was pressed. Keyboard navigation, experiment filters, video controls, 26 graph images and 10 downloaded files were verified. The loopback preview implements HTTP byte ranges. All 110 MP4 metadata atoms follow their media payload and all six desktop sample clips passed seeking under this server without changing the media bytes. Public Pages, Actions and actual device browser checks remain pending.
