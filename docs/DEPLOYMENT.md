# Deployment after explicit approval

[확실] The approved snapshot is maintained in the separate [public repository](https://github.com/Dan22dongwon/connectome-looming-alarm) and [GitHub Pages site](https://dan22dongwon.github.io/connectome-looming-alarm/). These instructions apply to that repository.

The GitHub connector verified the account but exposes no repository-creation or Pages-configuration tool. The local GitHub CLI successfully authenticated; observed scopes include repo and workflow. Personal-repository creation is expected to be available, but no creation mutation was used to test it. Organization permissions were not established. Authentication evidence is recorded without tokens or private email.

After the user approves this concrete audited snapshot:

1. Create a new repository with gh repo create OWNER/connectome-looming-alarm --public --source . --remote origin; never target the private research repository.
2. Push only this repository's fresh reviewed commits. Do not fetch/copy private branches, tags or objects.
3. Enable GitHub Pages with build_type=workflow and set repository variable PUBLICATION_APPROVED=true only after approval.
4. Run the Publish approved research atlas workflow manually. CPU tests run independently; no workflow contains neural/GPU execution.
5. Obtain the actual Pages URL from GitHub. Update README, release metadata and site with that returned URL, then verify HTTP access, playback, downloads and narrow/mobile layout publicly.
6. Tag the approved release and attach SHA256SUMS plus the review/validation report. No large asset binary is included; individual compressed report files are small enough for this snapshot. If moving data to Releases, preserve hashes and update links before deployment.

Workflow actions are pinned to resolved upstream commit SHAs. The Pages layout follows the official custom-workflow documentation:
https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages

[확실] Local preparation does not prove public CDN access or cloud Actions success. Those checks are pending publication, not silently marked PASS.

[확실] Before every push or manual deployment, run `sha256sum --check --strict SHA256SUMS`, `python scripts/security_scan.py --history`, and `python scripts/check_site_links.py` after building. Both workflows enforce these gates with full public history available. SHA256SUMS describes the repository tree, not a dist-only download; use it in a full clone. Whenever files change, regenerate it from the tracked file list (excluding SHA256SUMS itself), review the diff and commit it together with those changes.

[확실] For local deployment rehearsal, run `python3 scripts/build_site.py` followed by `python3 scripts/preview_site.py`. Open `http://127.0.0.1:8767/connectome-looming-alarm/`. The preview binds to loopback and supports byte ranges. Verify the deployed origin returns 206 and a correct Content-Range for an MP4 byte request, then repeat desktop and mobile play, pause, seek, and restart. Record the confirmed Pages URL, a CPU workflow run, the deployed commit, and a downloaded SHA256 sample.
