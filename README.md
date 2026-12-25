<a href="https://raidiology.lunarwerx.com/"><img src="site/img/readme.webp" alt="rAidiology: look inside a real scan, in your browser. CT, MRI, X-ray and mammogram pictures" width="100%"></a>

# rAidiology

A free scan viewer that runs in your browser. Open your own CT, MRI, X-ray or mammogram and look through it, or explore a sample in 3D.

**[Open the viewer](https://raidiology.lunarwerx.com/)** · [Research results](#research-results) · [Run it yourself](#run-it-on-your-own-computer) · [Commercial licence](#commercial-licence)

[![Stars](https://img.shields.io/github/stars/LunarWerxs/rAidiology?color=f6b02e)](https://github.com/LunarWerxs/rAidiology/stargazers) [![Discord](https://img.shields.io/badge/Discord-join_the_community-5865F2?logo=discord&logoColor=white)](https://discord.gg/PsWpeNUzhk)

## TL;DR

- **Nothing is uploaded.** Your scan stays on your computer.
- **CT, MRI, X-ray and mammograms**, with a sample scan in 3D.
- **Seven research models of our own**, each with a card saying how it was tested and what it cannot do.
- **For education and research.** It is not a medical device.
- **The viewer is free.** The models are licensed by subscription. [Prices](#commercial-licence)

<img src="site/img/screenshot-home.png" alt="The rAidiology home page" width="100%">

## Scans it covers

<table>
<tr><td align="center" width="25%"><img src="site/img/scans/ct-organs.webp" alt="CT, organs and bones coloured" width="200"><br><sub>CT, organs and bones coloured</sub></td><td align="center" width="25%"><img src="site/img/scans/mri-spine.webp" alt="MRI of the lumbar spine, vertebrae and discs coloured" width="200"><br><sub>MRI of the lumbar spine, vertebrae and discs coloured</sub></td><td align="center" width="25%"><img src="site/img/scans/xray-wrist.webp" alt="X-ray of a child's wrist" width="200"><br><sub>X-ray of a child's wrist</sub></td><td align="center" width="25%"><img src="site/img/scans/xray-chest.webp" alt="Chest X-ray" width="200"><br><sub>Chest X-ray</sub></td></tr>
<tr><td align="center" width="25%"><img src="site/img/scans/ct-lungs.webp" alt="CT of the chest, lung window" width="200"><br><sub>CT of the chest, lung window</sub></td><td align="center" width="25%"><img src="site/img/scans/mammogram.webp" alt="Mammogram" width="200"><br><sub>Mammogram</sub></td><td align="center" width="25%"><img src="site/img/scans/xray-spine.webp" alt="Side X-ray of the lower spine" width="200"><br><sub>Side X-ray of the lower spine</sub></td></tr>
</table>

Pictures are from public datasets, shown with anatomy colours only. Dataset, licence and citation for each: [site/data/scan-pictures.json](site/data/scan-pictures.json).

## Research results

Each row is the headline result of one research model, with its 95% interval and the test set it was scored on. The full cards are in [release/cards/](release/cards/).

<!-- results:start -->
| Model | Scan | Measure | Result | Test set | Held-out or development |
|---|---|---|---|---|---|
| Chest X-ray research model | X-ray | AUROC: Agreement with ChestX-ray14's labels, mean over its 14 label types | 0.8175 (95% interval 0.811 to 0.8231) | NIH's official test list: 25,596 pictures of 2,797 patients; 901 of them were also in pre-training, without labels (0.8187 without those 901) | held-out |
| CT organ outliner | CT | Dice: Mean over 115 structures | 0.8668 (95% interval 0.8538 to 0.8781) | Held-out test: 89 CT scans | held-out |
| Disc grading research model (MRI) | MRI | kappa: Agreement with SPIDER's Pfirrmann grades, held-out test | 0.773 (95% interval 0.664 to 0.853) | SPIDER held-out test: 44 patients, 264 discs, opened once | held-out |
| Fracture research model (X-ray) | X-ray | AUROC: Agreement with GRAZPEDWRI-DX's fracture labels, children's wrists | 0.979 (95% interval 0.974 to 0.984) | GRAZPEDWRI-DX held-out test: 4,067 pictures of 1,176 patients with a certain label | held-out |
| Lung nodule research model (CT) | CT | share matched: Share of LUNA16's marked nodules matched, averaged over seven false-alarm allowances | 88.0% (95% interval 86.0 to 89.6%) | LUNA16: 888 thin-slice LIDC-IDRI scans, five folds, each read by a model that never trained on it | development |
| Mammogram research model | Mammogram | AUROC: Agreement with CMMD's benign/malignant labels, per breast | 0.8147 (95% interval 0.7945 to 0.8346) | CMMD: 1,872 breasts, five folds split by patient | development |
| Lumbar spine X-ray corner reader | X-ray | share matched: Share of BUU-LSPINE's marked vertebrae matched, side view (IoU 0.5) | 97.9% (95% interval 97.3 to 98.4%) | All 2,000 BUU-LSPINE patients, out of fold | development |
<!-- results:end -->

Research results on public test data. Not a medical device. For education and research.

## Run it on your own computer

You do not need to be technical, and you do not run any file.

Install the app from **[raidiology.lunarwerx.com](https://raidiology.lunarwerx.com/)** (also linked in this repository's About box). Chrome and Edge show an Install button; on a Mac with Safari use File > Add to Dock; on iPhone and iPad use Share > Add to Home Screen; on Android use Install app. After the first visit it works offline, and nothing is uploaded.

For researchers: run `python reading/local/launcher.py` from the repository root. It serves the site on 127.0.0.1 and lists the research models.

### For developers

```sh
git clone https://github.com/LunarWerxs/rAidiology.git
cd rAidiology
python reading/local/launcher.py   # the launcher
python serve.py                    # or just the bare site, caching off
```

The site in `site/` is static: no build step, no npm. Opening a page straight from disk does not work, because browsers block module loading from `file://`. Model weights go in `models/<key>/`. The MCP server in [mcp/](mcp/README.md) lets your own AI assistant run the research models on your own machine; the viewer opens only the anatomy outlines it leaves behind.

## What it is

<details>
<summary>More about the viewer and the models</summary>

rAidiology is a scan viewer that runs in your browser at **[raidiology.lunarwerx.com](https://raidiology.lunarwerx.com/)**. Open the pictures from your own scan and look through them, including a sample in 3D. Nothing is uploaded.

It also documents seven proprietary research models, built for education and research. Each has a card that says what it was trained on, how it was tested and what it does not do. Model weights are not publicly downloadable and require an active paid subscription ([pricing](https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md)).

</details>

## The research models

<details>
<summary>What each model reads</summary>

All seven AI models are **proprietary** and are **no longer available for free download on Hugging Face or GitHub**. Access requires an active paid recurring subscription at [https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md](https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md). No perpetual licence is offered, and weight redistribution or distillation is prohibited.

| Model | Scan | Card |
|---|---|---|
| Fracture research model (X-ray) | X-ray of a wrist, hand, leg, hip or shoulder | [card](release/cards/fracture-detector.md) |
| Disc grading research model (MRI) | Lumbar spine MRI | [card](release/cards/disc-grader.md) |
| CT segmenter | 3D CT scan | [card](release/cards/ct-segmenter.md) |
| Chest X-ray research model | Frontal chest X-ray | [card](release/cards/chest-xray.md) |
| Lung nodule research model (CT) | Chest CT | [card](release/cards/lung-nodules.md) |
| Mammogram research model | Mammogram | [card](release/cards/mammography.md) |
| Spine X-ray corner reader | Lumbar spine X-ray | [card](release/cards/spine-xray-corners.md) |

</details>

## Repository layout

<details>
<summary>Where everything lives</summary>

| Folder | What it holds |
|---|---|
| `site/` | the website, the in-browser scan opener and the 3D viewer; the data format is in `site/data/CONTRACT.md` |
| `reading/` | the local launcher and the reading tools |
| `core/` | parts every scan type shares: DICOM handling, image tools, paths |
| `modalities/` | one folder per scan type, with its pipeline, scorecard and model cards ([how one plugs in](modalities/README.md)) |
| `mcp/` | the MCP server ([mcp/README.md](mcp/README.md)) |
| `tools/` | repository tooling |

Datasets and trained weights sit beside the repository, never in it. The repository holds no patient data: `site/data/` has only a made-up sample. Anything you make from your own scan stays on your computer, and `.gitignore` keeps it out of commits.

</details>

## How the site is built

<details>
<summary>How the site is made</summary>

The pages in `site/` are plain HTML, CSS and ES modules. The charts and the results table above are generated from `site/data/stats.json` by `release/site/build_charts.py` and `release/site/build_readme_table.py` (`--check` tells you if the table is out of date).

</details>

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). You sign the [CLA](CLA.md) once, by a comment on your pull request.

## Support the research

Training runs today on one home graphics card. Rented data-centre GPUs train bigger models faster: at RunPod's listed prices (October 2026) an A100 80GB is $1.59 an hour, so $5 is about 3 hours, $15 about 9 hours and $50 about 31 hours. You can give once, [pay what you want from $3](https://buy.stripe.com/7sY9ATagDbjq5yC95l9Zm01), or monthly as a [Backer, $5](https://buy.stripe.com/dRm14nbkHfzG8KOftJ9Zm00), a [Supporter, $15](https://buy.stripe.com/bJeeVdewTgDK6CG95l9Zm02) or a [Sponsor, $50](https://buy.stripe.com/fZu9AT60n9bi6CGftJ9Zm03). The app stays free either way.

LunarWerx LLC is a for-profit company. Payments are not charitable donations and are not tax-deductible. Checkout is run by Connections Global LLC, LunarWerx LLC's authorised reseller, and Link is the merchant of record.

### Sponsors

No sponsors yet.

## Commercial licence

The local browser DICOM viewer (`site/`) is free for personal non-commercial viewing of your own scan. All seven AI research models require an active paid recurring subscription under [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md). There is no free downloadable model-weight tier and no perpetual licence.

| Tier | Price | Allowance |
|---|---|---|
| Practice | $79 a month or $790 a year | 250 studies a month; 1 location or seat; solo practices, chiropractors, educators and researchers |
| Clinic / Team | $249 a month or $2,490 a year | 1,500 studies a month; up to 5 seats; 1 internal tool or product |
| Growth | $1,250 a month or $12,500 a year | 15,000 studies a month; up to 3 products or internal tools |
| Hospital & Health System | $3,500 a month or $35,000 a year | 75,000 studies a month; unlimited internal sites and users; PO/invoice available |
| Enterprise / OEM | from $60,000 a year, by agreement | higher volumes and distribution inside a product or device |

Start online at [https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md](https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md). Cancel before your next renewal if you no longer need access. Full terms are in [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

Not for diagnosis or treatment. Not cleared by the FDA or any regulator.

Invoices, purchase orders, W-9, NDA pilots and Enterprise/OEM: contact@lunarwerx.com

## Licence

[rAidiology Software License (Proprietary - All Rights Reserved)](LICENSE). Browser viewer free for personal non-commercial viewing only. All seven AI research models require a paid recurring subscription ([Commercial licence](#commercial-licence)). Third-party notices: [LICENSING.md](LICENSING.md).

Required Notice: Copyright (c) 2026 LunarWerx LLC. All Rights Reserved.

## Credits

- [TotalSpineSeg](https://github.com/neuropoly/totalspineseg) and [SpineReport](https://github.com/ivadomed/SpineReport) (NeuroPoly; LGPL-3.0): spine labels and measurements.
- [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/) (DBCLS, CC BY 4.0): the reference skeleton, modified.
- [three.js](https://threejs.org/), pydicom, SimpleITK, nibabel, scikit-image, trimesh.
- The datasets behind each model, with the credit each asks for, are listed in its card.
