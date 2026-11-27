---
license: apache-2.0
library_name: pytorch
tags:
  - bioacoustics
  - audio
  - pytorch
  - marine-acoustics
  - dolphins
  - whales
  - bats
  - physics-informed
  - apache-2.0
---

# WAVE-AUDIT Open Weights (`v6_open`, `v5_open`, `v3_open` + `BioTaxonHierarchy`)

**WAVE-AUDIT ("Subtract-and-Prove Bioacoustics")** pairs lightweight neural contour proposers with a closed-form physical waveform verifier (`wave_audit/core.py`) that reconstructs every candidate call as an explicit wave model — competing smooth harmonic whistles (<em>H</em><sub>T</sub>), periodic pulse trains (<em>H</em><sub>P</sub>), and broadband impulses (<em>H</em><sub>I</sub>) — subtracts it from the recording, and proves detections against recording-internal phase-scrambled (`M = 1`) or channel-shifted (`M >= 2`) surrogate nulls.

> **Early Preview / Preprints in Preparation:** Two accompanying manuscripts (Paper 1: Ambracian Gulf *Tursiops truncatus* field study with **Falk Viczian**; Paper 2: WAVE-AUDIT methods paper) are currently in preparation and have not yet undergone peer review.

---

## Included Open Apache-2.0 Artifacts

This repository contains **ONLY 100% Apache-2.0 commercial-safe weights and metadata** — **ZERO restricted NOAA DCLDE 2011 non-commercial audio** (`v2.5`/`v3.0` research-only weights are intentionally excluded) and **ZERO raw field audio**:

| File | Size | Architecture & Parameters | Training Provenance | Recommended Operating Role |
| --- | --- | --- | --- | --- |
| `wave_audit_proposer_v6_open.pt` | `22.0 MB` | `WaveAuditResUNetV5` (`in_ch=9` triple-res `4+12+32 ms`, `out_ch=4`, SE + Axial Attn, `5.49M` params) | Clean-room physics synthesis + **Loop-1 AlphaZero Physics-Certified Self-Distillation & Causal Subtract-and-Remix** over `840 s` of strictly disjoint Public Domain (NOAA SanctSound `GR01`) & CC-BY-4.0 (Orcasound `train-00001/00002`) audio (`19/19` sealed benchmark vaults hard-blocked; see `NOTICE`) | **Unified Coastal + Oceanic Flagship:** Best all-around dolphin/cetacean model (`DCLDE F1 = 0.807`, `4-Species Zero-Shot F1 = 0.790`, `SRKW P_pulse p95 = 0.817`, `002.wav` Type B `80.0%`, `0.00%` surrogate FPR). |
| `wave_audit_proposer_v5_open.pt` | `22.0 MB` | `WaveAuditResUNetV5` (`in_ch=9`, `out_ch=4`, `5.49M` params) | **`71,680` 100% clean-room synthetic physics waveforms** (ZERO real audio of any kind!) | **Pure-Synthetic Cross-Taxon Specialist:** Best for ultra-short `5.8 ms` ultrasonic bat FM sweeps (`scale_factor=0.125`), humpback song (`37.5%` TPR tying Google Humpback CNN), and strict zero-real-audio provenance. |
| `wave_audit_proposer_v3_open.pt` | `7.9 MB` | `WaveAuditResUNet` (`in_ch=6` dual-res `8+32 ms`, `out_ch=3`, `1.98M` params) | **100% clean-room synthetic dolphin waveforms** (ZERO real audio!) | **Lightweight Shallow-Bay Specialist:** Smallest footprint (`7.9 MB`), ultra-high recall in dense snapping-shrimp coastal bays (`002.wav` `96.9%` catalog recall, `96.0%` Type B, `0.159%` `M=4` FDR). |
| `taxon_v6_open.json` | `4.4 KB` | `BioTaxonHierarchy` (Stage-2 3-Level Physics Classifier) | Background-free physics invariants only (`H_T + H_P + H_I`; never touches raw spectrograms or ambient noise) | **Modular Species & Guild ID:** Level-1 4-way physics -> Level-2 9 acoustic guilds (`89.6%`) -> Level-3 encounter species + diagonal-Mahalanobis open-set `"Uncertain / Novel Species"` abstention (`100%` OOD). |

Exact cryptographic digests for all 4 artifacts are provided in `SHA256SUMS.txt`. Full attribution for the `840 s` disjoint Public Domain / CC-BY-4.0 self-play pool is documented in `NOTICE`.

---

## Verified Benchmarks

### 1. AlphaZero Physics-Certified Self-Distillation Ablation (`v6a -> v6b -> v6c`, Sealed Benchmark Vaults 1–5)

All `19/19` Sealed Benchmark Vault files were hard-blocked in code (`assert_sealed_vault_exclusion`). Loop-1 (`v6b`, shipped as `v6_open`) won honestly on composite score while Loop-2 (`v6c`) empirically revealed self-play saturation:

| Stage | Self-Play Pool | Vault Composite | DCLDE *Tursiops* F1 (P / Surr FP) | 4-Species Zero-Shot F1 (Surr FP) | Humpback S6 TPR (Ship FP) | SRKW `P_pulse` p95 | Garraf 3-min Coastal (`<3.5k` / Surr) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v6a` (Pure Synth) | `0%` (`35,840` clips) | `0.4391` | `0.7606` (`99.2%` / `0`) | `0.3506` (`0`) | `20.8%` (`0.0%`) | `0.000` | `14` (`4` / `5.0%`) |
| **`v6b` (`v6_open`, Winner)** | **Loop 1 (`50%` Remix, `121` calls + `36` BGs)** | **`0.7788`** | **`0.8071`** (`98.4%` / `0`) | **`0.7898`** (`0`) | **`45.8%`** (`0.0%`) | **`0.817`** | **`119`** (`33` / **`0.0%`**) |
| `v6c` (Loop 2) | Loop 1+2 (`50%` Remix, `218` calls) | `0.7093` | **`0.8175`** (`98.4%` / `0`) | `0.7749` (`0`) | `29.2%` (`0.0%`) | `0.577` | `98` (`15` / `5.0%`) |

- **Zero-Shot Ambracian Gulf `002.wav` Coastal Recovery:** `v6_open` lifts `120–140 s` active-chorus certified whistles `2.42×` over `v5_open@0.42` (`36 -> 87`, `0.00%` surrogate FPR), lifts all-25 *Type B* (`0.8–2.1 kHz`) catalog recall `10×` (`8.0% -> 80.0%`), and achieves `25/25 = 100.0%` on stratified HSBK whistles.
- **Stage-2 `BioTaxonHierarchy`:** Level-2 9-guild accuracy **`89.6% [88.3, 90.8]`** (`n = 2,288` real calls); Level-3 strict Leave-One-Site-Out encounter accuracy **`57.1%` (`8/14` unseen sites, `100%` across distinct orders/families)** with **`100%` (`2/2`) open-set OOD abstention**; **zero-shot blind *Tursiops truncatus* #1 prediction (`p = 0.4753`, `d = 0.798`)** on unseen Ambracian Gulf `002.wav` (`n = 316` events).

![WAVE-AUDIT v6.0 AlphaZero Ablation & BioTaxonHierarchy](figures/wave_audit_v6_ablation_and_taxon.png)

### 2. Live Head-to-Head Published External Specialist Benchmarks (+ Matched `0.5 s` Surrogates)

Evaluated on the **exact same clean human-annotated files** and **exact same `0.5 s` phase-scrambled surrogate nulls** (`10_external_specialist_baselines.py`, NVIDIA L4):

| Suite & Clean Human-Annotated Dataset | Published External Specialist Baseline | WAVE-AUDIT Zero-Shot (`v5_open` / `v6_open`) | Honest Takeaway |
| --- | --- | --- | --- |
| **Dolphins** (`DCLDE 2011` held-out Palmyra, `n_gt = 608`) | Classical Spectral Ridge (`Roch 2011` proxy): `F1 = 0.7034` (`R=60.2%, P=84.6%`), **`913` surr FA** | **`v6_open`: `F1 = 0.7856`** (`R=69.9%, P=89.7%`), **`0` surr FA** (`v5_open`: `0.7227`, `0` FA) | Zero-shot `v6_open` gains `+8.2 pp` F1 and eliminates `913 -> 0` surrogate false alarms (`-100%`). |
| **Killer Whales** (`DORI-SRKW`, `24` pulsed vs. `24` clicks + `24` surr) | Google Multispecies Whale (`@0.5`): `41.7%` TPR, `20.8%` Click, **`33.3%` Surr FPR**; Classical Ridge: `87.5%` TPR, **`100.0%` Surr FPR** | **`v6_open` (`domain="orca"`):** **`79.2%` (`19/24`) TPR**, `16.7%` Click, **`0.0%` (`0/24`) Surr FPR** | 3-way physics + `v6_open` beats Google Multispecies (`+37.5 pp` TPR, `-33.3 pp` Surr) and Classical Ridge (`-100 pp` Surr). |
| **Humpbacks vs. Ships** (`Orcasound`, `24` song / `24` ships / `24` surr) | Google Humpback CNN (`Allen 2021 @0.5`): **`37.5%` (`9/24`) TPR**, `0.0%` Ship, `0.0%` Surr; Google Multispecies: `8.3%` TPR | **`v5_open` (`scale=6.0`):** **`37.5%` (`9/24`) TPR**, `4.2%` Ship, **`0.0%` Surr** (`v6_open`: `20.8%`) | Pure-synthetic `v5_open` ties Google's supervised Humpback CNN on recall with zero whale training audio. |
| **Ultrasonic Bats** (`BatDetect2` UK, `n = 44` across 3 species + `15` surr) | **`BatDetect2 CNN` (`Mac Aodha 2022`):** **`@0.3: 100.0%`** (`49` surr FA); **`@0.5: 81.8%`** (`5` surr FA) | `v5_open@0.42`: `40.9%` (`88.9%` *Rhinolophus*, `12` surr FA); `v6_open@0.42`: `18.2%` (`1` surr FA) | Supervised single-taxon UK bat CNN clearly leads in-domain recall; zero-shot WAVE-AUDIT reduces surrogate FA up to `49×`. |
| **Alpine Forest Birds** (`BirdSet HSN`, `24` real + `24` surr) | **`BirdNET v2.4` (`Kahl 2021`):** `@0.5: 79.2%` (`12.5%` surr); **default `@0.25: 95.8%` (`54.2%` surr!)**; **Google `Perch @0.5`:** `75.0%` (`16.7%` surr) | `v6_open` (`domain="bird"`): `66.7%` (`16/24`) TPR, `29.2%` (`7/24`) surr FPR | Dedicated 6,000-species avian networks lead in polyphonic mountain forests; even specialist bird CNNs fire `12.5%–54.2%` on phase-scrambled noise. |

![WAVE-AUDIT External Specialist Benchmarks](figures/wave_audit_external_baselines.png)

### 3. `v7` Exploratory R&D: Why `v6_open` Remains Our Detection Champion & The `DolphinGemma` Bridge

We tested whether conditional flow-matching diffusion (`v7_diff`) should replace `v6_open`:
- **Occlusion Inpainting (`n = 120`, `35–62%` snapping-shrimp gaps):** Deterministic <em>C</em><sup>2</sup> cubic splines (`17.5 Hz` median RMSE) beat 1D conditional flow-matching (`995.6 Hz`) by **`57×`**.
- **Detection Head-to-Head (Sealed Vaults 1–5):** **`v6_open` (`0.7788`) beats FlowCFM-augmented `v7_diff_prop` (`0.7133`, `Δ = -0.0655`)** — confirming **`v6_open` stays our official Apache-2.0 detection champion**.
- **Background-Free Physics Tokenization (`WAVE-Token`) vs. Raw-Audio Codec (`SoundStream` / `DolphinGemma` proxy, `n = 98` calls, 5 ocean sites):** Raw-audio codecs exhibit **`+0.6332` within-*Tursiops* hydrophone site pollution** (`3.7×` larger than cross-species silhouette `+0.1713`) and anti-align Greek vs. Pacific *Tursiops* (`-0.5335`). Stripping ocean background first via `WAVE-Token` cuts site pollution **`-100.0%` (`+0.6332 -> -0.0209`)** and swings cross-ocean *Tursiops* alignment **`+0.9137` (`-0.5335 -> +0.3802`)**, positioning `WAVE-AUDIT` as the physics-decomposed front-end before generative bioacoustic LLMs.

![WAVE-AUDIT v7.0 Diffusion & WAVE-Token R&D](figures/wave_audit_v7_diffusion_rd.png)

---

## Quickstart (Python & CLI)

```python
from huggingface_hub import hf_hub_download
from wave_audit.core import audit_recording
from wave_audit.proposer import NeuralWhistleProposer
from wave_audit.taxon import BioTaxonHierarchy

ckpt = hf_hub_download("j-h/wave-audit-open", "wave_audit_proposer_v6_open.pt")
taxon_path = hf_hub_download("j-h/wave-audit-open", "taxon_v6_open.json")

proposer = NeuralWhistleProposer(ckpt, prob_thresh=0.42, hysteresis=True)
result = audit_recording("recording.wav", domain="dolphin", neural_proposer=proposer, n_passes=2, target_fpr=0.01)

hier = BioTaxonHierarchy.load(taxon_path)
species = hier.classify_events(
    result["whistles"] + result.get("periodic_pulses", []) + result["impulses"],
    click_rate_per_s=result["summary"]["click_rate_per_s"],
)
print(species["level3_encounter_species"])
```

```bash
# Full-band 2-pass audit + Stage-2 BioTaxonHierarchy classification
python -m wave_audit audit recording.wav --domain dolphin --ckpt wave_audit_proposer_v6_open.pt --classify --taxon-weights taxon_v6_open.json --out audit.json

# Cross-domain dimensionless scaling (baleen, orca, bird, bat)
python -m wave_audit audit whale.wav --domain baleen --ckpt wave_audit_proposer_v5_open.pt --classify --out whale_audit.json
```

---

## Honest Limitations

1. **Generalist vs. Supervised Single-Taxon Specialists:** On dedicated single-taxon domains with large labeled corpora (e.g., UK ultrasonic bats vs. `BatDetect2`; polyphonic alpine forest birds vs. `BirdNET` / `Perch`), supervised specialist models achieve higher in-domain recall than zero-shot `WAVE-AUDIT`. `WAVE-AUDIT` excels when recording-internal false-positive control, cross-ocean transfer, or background-free waveform decomposition is required.
2. **Within-Delphinid Level-3 Overlap:** Without hydrophone background shortcuts, pelagic vs. coastal delphinid whistles (*Tursiops* vs. *Delphinus* / *Stenella*) show genuine acoustic overlap at the single-encounter level (`57.1%` strict 14-site LOSO; `100%` across distinct orders/families).
3. **Single-Channel (`M = 1`) vs. Multi-Channel (`M >= 2`):** Multi-channel circular channel-shift surrogates preserve real single-channel calls while destroying array geometry (`0.00%–0.16%` FDR); single-channel `0.5 s` block-phase randomization bounds stationary/colored noise FPR and relies on <em>H</em><sub>T</sub> vs. <em>H</em><sub>P</sub> / <em>H</em><sub>I</sub> for impulsive clutter.

---

## Authorship, Field Data Credit & AI-Assisted Research Disclosure

- **Model & Methods Author:** **Jonas Höppner** (*Falk Viczian Solarboot-Projekte gemeinnützige GmbH*, ORCID [`0009-0004-4311-7708`](https://orcid.org/0009-0004-4311-7708)).
- **Ambracian Gulf Field Dataset & Expedition Leadership:** **Falk Viczian** (Skipper, *SolarWave 46*, *Falk Viczian Solarboot-Projekte gemeinnützige GmbH*, ORCID [`0000-0002-2092-7634`](https://orcid.org/0000-0002-2092-7634), Preveza, Greece) designed and operated *SolarWave 46*, collected the 2021 Ambracian Gulf 4-hydrophone acoustic dataset used for zero-shot coastal evaluation, and leads the upcoming *SolarWave 2027* expedition.
- **COPE-Compliant AI Disclosure:** All scientific hypotheses, experimental controls, sealed-vault boundaries, and verification criteria were conceived, directed, audited, and are owned by Jonas Höppner. Implementation, automated ablation runs, and adversarial cross-checking were executed with an Antigravity / Gemini multi-agent workflow building directly upon foundational analysis and prototypes earlier created with Claude Opus. AI systems are documented as research tools, not authors.
- **License:** Apache License 2.0 (`LICENSE` and `NOTICE`).

## Citation

```bibtex
@misc{hoeppner2026waveaudit,
  author       = {H{\"o}ppner, Jonas},
  title        = {{WAVE-AUDIT} Open Weights (v6\_open, v5\_open, v3\_open, BioTaxonHierarchy): Subtract-and-Prove Bioacoustics},
  year         = {2026},
  publisher    = {Falk Viczian Solarboot-Projekte gemeinn{\"u}tzige GmbH},
  howpublished = {Hugging Face Model Repository \url{https://huggingface.co/j-h/wave-audit-open}},
  note         = {Apache-2.0 open weights; accompanying preprints in preparation. ORCID: 0009-0004-4311-7708}
}
```
