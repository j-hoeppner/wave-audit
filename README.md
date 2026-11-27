# WAVE-AUDIT: Subtract-and-Prove Bioacoustics (`v1–v6.0`)

**Full-band (`15 Hz–150 kHz`) waveform analysis-by-synthesis, physics-certified self-distillation, blind 4-hydrophone array-drift auditing, and background-free taxonomic identification.**

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582677.svg)](https://doi.org/10.5281/zenodo.24582677)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Weights: Hugging Face](https://img.shields.io/badge/Hugging_Face-j--h%2Fwave--audit--open-yellow.svg)](https://huggingface.co/j-h/wave-audit-open)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--4311--7708-a6ce39.svg)](https://orcid.org/0009-0004-4311-7708)

> **Companion Website:** [j-hoeppner.github.io/wave-audit](https://j-hoeppner.github.io/wave-audit/)  
> **Paper 2 Preprint (Zenodo DOI):** [`10.5281/zenodo.24582677`](https://doi.org/10.5281/zenodo.24582677) · [`paper/paper2_wave_audit_methods.pdf`](paper/paper2_wave_audit_methods.pdf)  
> **Sequence Modeling Companion (Paper 3):** [`j-hoeppner/wave-token-gpt`](https://github.com/j-hoeppner/wave-token-gpt) · [`10.5281/zenodo.24582866`](https://doi.org/10.5281/zenodo.24582866) · [`j-h/wave-token-gpt-open`](https://huggingface.co/j-h/wave-token-gpt-open)

---

## Plain-Language Overview

Most bioacoustic detectors treat spectrograms like photographs: they draw boxes around bright shapes and trust a black-box classifier that can easily confuse snapping shrimp, motorboat engines, or active sonar with whale and dolphin calls — and silently memorize the background noise of each recording site.

**WAVE-AUDIT** takes a different approach: **"Subtract and Prove."**

1. **Physical Waveform Competition (`wave_audit/core.py`):** On every candidate call, WAVE-AUDIT explicitly synthesizes and subtracts three competing physical wave models directly in the time domain:
   - $\mathcal{H}_T$: **Smooth harmonic tonal oscillator** (whistles, whale songs, bird calls, bat FM sweeps)
   - $\mathcal{H}_P$: **$O(N)$ phase-folded periodic pulse-train oscillator** (dolphin burst pulses, killer whale discrete pulsed calls, bray grunts)
   - $\mathcal{H}_I$: **Sparse broadband impulse CLEAN** (echolocation clicks, snapping shrimp, transients)
   Every candidate is calibrated against **recording-internal phase-scrambled surrogates** (no external threshold tuning required), guarded against clipping, maneuvering vessels (DEMON propeller-blade comb), and active LFM sonar, and maps seamlessly across four frequency decades (`15 Hz` baleen whales to `150 kHz` ultrasonic bats) via exact dimensionless time-scale invariance.
2. **Clean-Room & Self-Distilled Neural Proposers (`wave_audit/proposer.py`):** Multi-resolution complex-STFT ResUNet proposers (`v3_open`, `v5_open` trained on **0% real audio**; `v6_open` upgraded via AlphaZero-style physics-certified self-distillation) feed candidates to the deterministic physics verifier.
3. **Background-Free Taxonomic Identification (`wave_audit/taxon.py`):** `BioTaxonHierarchy` classifies verified calls into 4 physics classes, 9 acoustic guilds (`89.6%` across `2,288` real calls), and encounter-level species (`100%` open-set OOD abstention) using **only** background-free physics invariants — never raw spectrograms or ambient noise spectra.
4. **Blind 4-Hydrophone Array Watchdog (`wave_audit/depth_multipath.py`):** Detects towed-array sensor drift, non-planar 3D geometry, and narrow-azimuth unidentifiability directly from raw 4-channel WAVs (`89.0%` across 10 adversarial regimes `R0–R9`).

---

## Key Verified Results (Paper 2)

| Benchmark | Model / Mode | Result | Surrogate FPR |
|---|---|---|---:|
| **Held-Out DCLDE 2011 *Tursiops* (4-file)** | `v5_open` (**0% real audio**, Apache-2.0) | **`F1_25 = 0.809`** (`P_25 = 94.1%`) | `0.00%` |
| **Sealed Vault 1 DCLDE *Tursiops*** | `v6_open` (Loop-1 Self-Distilled) | **`F1 = 0.8071`** (`P = 98.4%`) | `0.00%` |
| **Sealed Vault 2 Four-Species Zero-Shot** | `v6_open` | **`F1 = 0.7898`** (`+0.439` over `v6a`) | `0.00%` |
| **Sealed Vault 5 Garraf 3-min Coastal** | `v6_open` | **`119` certified whistles** (`33 < 3.5 kHz`) | `0.00%` |
| **Ambracian Gulf `002.wav` Coastal (634 s, Zero-Shot)** | `v3_open` (**0% real audio**, Apache-2.0) | **`1,666` whistles**, **`96.9%` (`188/194`)** recall, **`96.0%`** Type B | `0.159%` (`M=4`) / `0.00%` (`M=1`) |
| **Adversarial Red-Team Suite (`R1–R7`)** | Layer 1 Physics (`v4.0+`) | `100%` fast chirps (`30–250 kHz/s`), `0%` DEMON vessel FP, `4%` LFM sonar FP, `-90.5%` X-crossing swaps, exact `0.00000` dimensionless invariance | `0.00%` |
| **Stage-2 Background-Free `BioTaxonHierarchy`** | `taxon_v6_open.json` | **`89.6%`** 9-guild accuracy (`2,288` calls), **`100%`** OOD abstention, blind #1 *Tursiops truncatus* on unseen `002.wav` | — |

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Core physics (`core.py`, `depth_multipath.py`, `taxon.py`, `redteam.py`) require only `numpy`, `scipy`, and `soundfile`. Add `torch` to run the neural proposers (`proposer.py`).

### 2. Run Offline Verification Tests

```bash
HF_HUB_OFFLINE=1 python -m unittest discover -v -s tests
```

### 3. Python API (Pure Physics or Neural + Physics)

```python
from wave_audit.core import audit_recording
from wave_audit.proposer import NeuralWhistleProposer

# Option A: Pure-physics standalone (zero ML dependencies, zero training data)
result_phys = audit_recording("recording.wav", n_passes=2, target_fpr=0.01)

# Option B: Neural proposer (download weights from huggingface.co/j-h/wave-audit-open)
proposer = NeuralWhistleProposer("wave_audit_proposer_v5_open.pt", prob_thresh=0.42, hysteresis=True)
result = audit_recording("recording.wav", neural_proposer=proposer, n_passes=2, target_fpr=0.01)
print(f"Certified tonals: {len(result['whistles'])}, impulses: {len(result['impulses'])}")
```

### 4. Command-Line Interface

```bash
# Full-band 2-pass audit + background-free species/guild classification
python -m wave_audit audit recording.wav --domain dolphin --ckpt wave_audit_proposer_v5_open.pt --classify --taxon-weights wave_audit/taxon_v6_open.json --out audit.json

# Cross-domain dimensionless presets: dolphin | orca | baleen | bird | bat
python -m wave_audit audit whale.wav --domain baleen --passes 2 --out whale_audit.json

# Blind 4-hydrophone array-drift watchdog
python -m wave_audit watchdog recording_4ch.wav --a 7.0 --b 12.5 --z -3.0 --out watchdog.json

# Adversarial red-team benchmark
python -m wave_audit redteam-benchmark --n 20 --out redteam.json
```

---

## Model Weights & Licensing Transparency

Binary weights are hosted on Hugging Face ([`j-h/wave-audit-open`](https://huggingface.co/j-h/wave-audit-open)) so this Git repository remains lightweight (`< 10 MB`). Cryptographic checksums live in [`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt).

- **Code (`wave_audit/`) & Clean-Room Checkpoints (`v3_open`, `v5_open`):** **Apache License 2.0** — trained on **0% real audio** (100% clean-room physically synthesized waveforms), unrestricted for commercial and academic use.
- **Self-Distilled Checkpoint (`v6_open` & `taxon_v6_open.json`):** Trained with clean-room synthetic waveforms plus unlabeled NOAA SanctSound GR01 (U.S. Gov Public Domain) and Orcasound humpback shards. As documented transparently in Paper 2 Section 8 and [`NOTICE`](NOTICE), the upstream Orcasound audio carries a **`CC BY-NC-SA 4.0`** non-commercial share-alike heritage caveat; commercial deployments requiring strict Apache-2.0 provenance should use **`v5_open`** or **`v3_open`**.
- **Manuscript (`paper/`):** Licensed under **CC-BY-4.0**.

---

## Authorship, Affiliation & Open-Science Scope

- **Author:** **Jonas Höppner** — volunteer researcher, *Solarboot-Projekte gemeinnützige GmbH* (Germany) · ORCID [`0009-0004-4311-7708`](https://orcid.org/0009-0004-4311-7708) · [`hoeppner.quest`](https://hoeppner.quest)
- **Field Expedition & Sealed Evaluation Dataset Lead:** **Falk Viczian** — *Solarboot-Projekte gemeinnützige GmbH* (*SolarWave 46*) · ORCID [`0000-0002-2092-7634`](https://orcid.org/0000-0002-2092-7634)
- **Independence:** Conducted as independent spare-time open-science research on personal hardware under the volunteer umbrella of *Solarboot-Projekte gemeinnützige GmbH*, with no university or commercial affiliation.

## Citation

```bibtex
@misc{hoeppner2026waveaudit,
  author       = {H{\"o}ppner, Jonas},
  title        = {{WAVE-AUDIT (v1--v6.0)}: Subtract-and-Prove Waveform Physics, Iterative Physics-Certified Self-Distillation, and Background-Free Taxonomic Identification Across Four Frequency Decades},
  year         = {2026},
  publisher    = {Solarboot-Projekte gemeinn{\"u}tzige GmbH},
  howpublished = {\url{https://github.com/j-hoeppner/wave-audit}},
  note         = {ORCID: 0009-0004-4311-7708; Apache-2.0 code \& clean-room weights}
}
```
