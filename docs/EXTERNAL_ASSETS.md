# External inputs, licenses and access

[확실] Reviewed against primary sources on 2026-11-29. This package ships research outputs and project code, not upstream asset binaries. The public artifact is scoped to noncommercial research.

| Input | Recorded source / access | Treatment |
|---|---|---|
| FlyWire connectivity v783 | https://zenodo.org/records/10676866 and https://flywire.ai/guidelines | Obtain directly. FlyWire guidelines state CC BY-NC 4.0; the deposit has used CC BY 4.0. Release policy retains the stricter NC restriction. Raw connectivity is excluded. |
| FlyWire annotations | https://github.com/flyconnectome/flywire_annotations , recorded v3.2.0 | Extracted annotation-mixed parquet tables are excluded. The repository's separate licensing was not resolved. New FlyWire guidelines also describe release annotations; no blanket permission for every locally used table is inferred. |
| Shiu / Spiller model code | https://github.com/philshiu/Drosophila_brain_model , commit 91bdd1e7dcf193f3e7ca5a8933497fcef63b7960 | MIT; copyright notice in NOTICE. Obtain the pinned checkout under third_party/Drosophila_brain_model in a separate rerun workspace. |
| Isaac Lab | https://github.com/isaac-sim/IsaacLab , recorded commit 9f95f70efba082d2ccc7d94d3e58f68bd0126e99 | Source is upstream BSD-3-Clause; exact recorded environment not installed or rerun here. |
| Unitree G1 model | https://github.com/isaac-sim/IsaacLab/blob/main/docs/licenses/assets/unitree-license.txt | BSD-3-Clause attribution retained in NOTICE. USD/URDF/meshes/textures excluded; obtain through the documented upstream asset route and applicable hosting terms. |
| NVIDIA simulator / hosting | https://docs.omniverse.nvidia.com/utilities/latest/common/NVIDIA_Omniverse_License_Agreement.html | NVIDIA software/product terms apply. No NVIDIA binary, texture library or simulator redistributed. |
| Exact low-level policies | reference/configs and each result's setup/run.provenance hashes | Redistribution license unresolved; checkpoint binaries excluded. A different checkpoint is not an exact rerun. Access must be resolved with the author/upstream provider. |
| Development clips and detector caches | reference/stimuli references, archive reports, source generators | Full clips/features are not part of the quick CPU package. Obtain/generate according to archived configs; generation was not performed here. |

[불확실] The exact checkpoint redistribution terms remain unresolved. This blocks a turnkey Level-4 public rerun, not verification of stored endpoints. Recorded video outputs are project-generated captures; the robot-model BSD attribution is retained. No third-party stock imagery or externally sourced video is included. The publication checklist requires confirmation of the named release and recorded-video distribution before any upload.

[확실] Separate local-input configuration avoids developer-account paths in supported commands. Copy external-inputs.example.json to an untracked local configuration, fill actual locations, run the preparation script's default dry-run, and inspect missing inputs. The script prepares only a new workspace when explicitly requested; it never starts a simulator or downloads restricted data.

## Noncommercial research publication scope

[확실] The FlyWire [public release guidelines](https://flywire.ai/guidelines) identify version 783 and CC BY-NC 4.0. The [Zenodo 783.0 connectivity record](https://zenodo.org/records/10676866) lists CC BY 4.0 for that deposit. This snapshot applies the stricter terms and excludes raw connectivity and annotation-derived tables. Keep the source, required attribution and applicable notices with any covered research material. See the [CC BY-NC 4.0 legal code](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en) for the scope and attribution conditions.

[추정] A research site may identify the author's company as an affiliation. Use that primarily seeks commercial advantage, including marketing a company, selling a product or generating sales leads, requires a separate permission assessment. Free access and an academic label alone do not establish noncommercial use. The release is prepared for research and independent verification. Obtain written permission from the applicable rights holders before reusing covered material for company promotion.

[확실] The 110 indexed D336/D341 clips are existing project-generated Isaac Sim recordings. They include a rendered Unitree robot. The Unitree [BSD-3-Clause notice](https://github.com/isaac-sim/IsaacLab/blob/main/docs/licenses/assets/unitree-license.txt) is retained and does not permit implying endorsement. The [NVIDIA Isaac Sim license FAQ](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/license-faq.html) distinguishes distribution of simulation outputs such as videos from redistribution of the simulator and additional assets. Only the captured outputs are in the local candidate. Runtime, robot models and policy checkpoints stay outside this release. The research release includes all 110 recordings under the approved noncommercial publication scope.
