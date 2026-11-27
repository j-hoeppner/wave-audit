"""WAVE-AUDIT v6.0 Stage-2 Modular 3-Level BioTaxonHierarchy Classifier (Apache-2.0).

Operates STRICTLY on background-free physics-extracted event parameters (from
`wave_audit/core.py` H_T / H_P / H_I decomposition + subtracted call metrics + click
spectra), NEVER on raw site ambient spectra — eliminating Clever-Hans site-background
shortcuts! Fast CPU plug-in (< 1 s fit/predict) with portable JSON weights (`taxon_v6_open.json`).

Hierarchy:
  Level 1 (Call-Level Physics):
    Tonal (H_T) | Periodic Pulse (H_P) | Impulse (H_I) | Tech (Vessel/Sonar)
  Level 2 (Call-Level 9 Acoustic Guilds):
    Baleen Whale (LF) | Humpback Whale | Delphinid Whistle | Delphinid Burst-Pulse / Buzz |
    Killer Whale Pulsed | Odontocete Click | Ultrasonic Bat | Songbird | Vessel / Sonar
  Level 3 (Encounter-Level Species ID via Joint H_T + H_P + H_I Bout Fusion):
    Aggregates whistle contours (H_T) + periodic pulse trains (H_P) + click rates/spectra (H_I)
    when n_events >= 5, with Mahalanobis energy out-of-distribution abstention gate
    ("Uncertain / Novel Species").
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LEVEL1_CLASSES = ("Tonal (H_T)", "Periodic Pulse (H_P)", "Impulse (H_I)", "Tech (Vessel/Sonar)")

LEVEL2_GUILDS = (
    "Baleen Whale (LF)",
    "Humpback Whale",
    "Delphinid Whistle",
    "Delphinid Burst-Pulse / Buzz",
    "Killer Whale Pulsed",
    "Odontocete Click",
    "Ultrasonic Bat",
    "Songbird",
    "Vessel / Sonar",
)

# 14 background-free physics features per encounter (log-frequency, duration, modulation, 3-way mix)
ENCOUNTER_FEATURE_NAMES = (
    "log10_f_med_hz",
    "log10_f_p10_hz",
    "log10_f_p90_hz",
    "log10_dur_ms",
    "bw_rel_med",
    "log10_sweep_rate",
    "frac_tonal",
    "frac_periodic_pulse",
    "frac_impulse",
    "frac_biphonic",
    "log10_f_rep_hz",
    "harm_k_mean",
    "log10_click_rate_p1",
    "frac_low_lt_2p5khz",
)


def classify_level1_physics(ev: Dict[str, Any]) -> str:
    """Level 1: Map physics_class/verdict to canonical 4-way physical signal class."""
    pc = str(ev.get("physics_class") or ev.get("verdict") or "noise").lower()
    if pc == "tech":
        return "Tech (Vessel/Sonar)"
    if pc == "periodic_pulse":
        return "Periodic Pulse (H_P)"
    if pc == "impulse":
        return "Impulse (H_I)"
    if pc == "tonal":
        return "Tonal (H_T)"
    return "Impulse (H_I)" if float(ev.get("delta_bic_imp", 0.0)) > float(ev.get("delta_bic_tonal", 0.0)) else "Tonal (H_T)"


def classify_level2_guild(ev: Dict[str, Any], habitat_hint: Optional[str] = None) -> Tuple[str, float]:
    """Level 2: Physics-grounded call-level 9-guild classifier (zero raw background features!).

    Uses strictly physical invariants: frequency band, duration, sweep rate, 3-way physics class,
    repetition rate f_rep, harmonic richness, biphonic residual flag, and vessel/sonar guards.
    """
    pc = str(ev.get("physics_class") or ev.get("verdict") or "noise").lower()
    f_med = float(ev.get("f_median", 0.0))
    f_min = float(ev.get("f_min", f_med))
    f_max = float(ev.get("f_max", f_med))
    dur = max(float(ev.get("dur_s", 0.1)), 1e-4)
    f_rep = ev.get("f_rep_hz")
    biph = bool(ev.get("biphonic_detected", False))
    sweep_rate = abs(f_max - f_min) / dur

    # 1. Anthropogenic technical / vessel / sonar
    if pc == "tech" or ev.get("vessel_tonal_guard") or ev.get("demon_vessel_guard") or ev.get("sonar_lfm_guard"):
        return "Vessel / Sonar", 0.94

    # 2. Ultrasonic echolocating bats (> 18 kHz & ultra-short <= 80 ms, OR > 24 kHz steep FM)
    if (f_med >= 18000.0 and dur <= 0.090) or (f_med >= 26000.0 and sweep_rate >= 80000.0):
        return "Ultrasonic Bat", 0.95

    # 3. Low-frequency baleen whales (12 - 220 Hz, typically >= 0.8 s)
    if 10.0 <= f_med <= 220.0 and dur >= 0.45:
        return "Baleen Whale (LF)", 0.94

    # 4. Humpback whale song units (200 - 1100 Hz, long >= 0.55 s or deep tonal sweeps)
    if 180.0 <= f_med <= 1100.0 and dur >= 0.55 and pc == "tonal":
        return "Humpback Whale", 0.86

    # 5. Periodic pulse trains (H_P): separate Killer Whale Pulsed vs Delphinid Burst-Pulse / Buzz
    if pc == "periodic_pulse":
        fr_v = float(f_rep) if f_rep is not None else 350.0
        # Killer whale discrete pulsed calls: strong biphonic/harmonic sidebands, >= 0.30 s, f_rep 450-1600 Hz
        if (dur >= 0.30 and (biph or fr_v >= 550.0)) or (habitat_hint == "orca"):
            return "Killer Whale Pulsed", 0.84
        return "Delphinid Burst-Pulse / Buzz", 0.86

    # 6. Broadband impulses (H_I): Odontocete Click
    if pc == "impulse":
        return "Odontocete Click", 0.90

    # 7. Remaining Tonal (H_T) in 0.7 - 24 kHz: Killer Whale vs Songbird vs Delphinid Whistle
    if habitat_hint == "bird":
        return "Songbird", 0.88
    # Terrestrial songbirds typically 1.8-9.5 kHz, brief syllables (0.04-0.30 s) with crisp FM & zero underwater clicks
    if habitat_hint != "marine" and 1800.0 <= f_med <= 8500.0 and 0.04 <= dur <= 0.22 and ev.get("click_rate_context", 0.0) == 0.0 and biph is False and sweep_rate < 12000.0 and float(ev.get("best_k_harmonics", 1)) == 1:
        return "Songbird", 0.70

    # Killer-whale biphonic / low-mid long whistles (0.8-5.5 kHz, dur >= 0.45 s, biphonic)
    if biph and 700.0 <= f_med <= 5500.0 and dur >= 0.45:
        return "Killer Whale Pulsed", 0.76

    return "Delphinid Whistle", 0.90


def extract_encounter_vector(
    events: Sequence[Dict[str, Any]],
    click_rate_per_s: float = 0.0,
) -> np.ndarray:
    """Aggregate joint H_T + H_P + H_I background-free physics features for an encounter bout."""
    valid = [e for e in events if str(e.get("physics_class", e.get("verdict", ""))).lower() not in ("noise", "ambiguous")]
    if not valid:
        valid = list(events)
    if not valid:
        return np.zeros(len(ENCOUNTER_FEATURE_NAMES), dtype=np.float64)

    f_meds = np.array([max(10.0, float(e.get("f_median", 1000.0))) for e in valid], dtype=np.float64)
    durs = np.array([max(0.002, float(e.get("dur_s", 0.2))) for e in valid], dtype=np.float64)
    bw_rels = np.array([max(0.0, float(e.get("f_bw_rel", 0.1))) for e in valid], dtype=np.float64)
    sweeps = np.array([
        max(1.0, abs(float(e.get("f_max", 1000.0)) - float(e.get("f_min", 1000.0))) / max(0.002, float(e.get("dur_s", 0.2))))
        for e in valid
    ], dtype=np.float64)

    pcs = [str(e.get("physics_class", e.get("verdict", "noise"))).lower() for e in valid]
    n = float(len(valid))
    frac_t = sum(p == "tonal" for p in pcs) / n
    frac_p = sum(p == "periodic_pulse" for p in pcs) / n
    frac_i = sum(p == "impulse" for p in pcs) / n
    frac_biph = sum(bool(e.get("biphonic_detected", False)) for e in valid) / n
    f_reps = [float(e["f_rep_hz"]) for e in valid if e.get("f_rep_hz") is not None and float(e["f_rep_hz"]) > 10.0]
    f_rep_med = float(np.median(f_reps)) if f_reps else 10.0
    harm_k = float(np.mean([float(e.get("best_k_harmonics", 1.0)) for e in valid]))
    frac_lo = float(np.mean(f_meds < 2500.0))

    return np.array([
        math.log10(float(np.median(f_meds))),
        math.log10(float(np.percentile(f_meds, 10))),
        math.log10(float(np.percentile(f_meds, 90))),
        math.log10(float(np.median(durs)) * 1000.0),
        float(np.median(bw_rels)),
        math.log10(float(np.median(sweeps))),
        frac_t,
        frac_p,
        frac_i,
        frac_biph,
        math.log10(max(10.0, f_rep_med)),
        harm_k,
        math.log10(max(0.0, float(click_rate_per_s)) + 1.0),
        frac_lo,
    ], dtype=np.float64)


# Default physics-grounded Level-3 species prototypes (mean, std over ENCOUNTER_FEATURE_NAMES)
# Used as portable fallback before / alongside LOSO-calibrated `taxon_v6_open.json`.
DEFAULT_SPECIES_PROTOTYPES: Dict[str, Dict[str, List[float]]] = {
    "Tursiops truncatus (Bottlenose Dolphin)": {
        "mean": [3.95, 3.65, 4.18, 2.55, 0.35, 3.95, 0.85, 0.04, 0.08, 0.25, 1.40, 1.60, 1.30, 0.12],
        "std":  [0.22, 0.30, 0.18, 0.25, 0.22, 0.45, 0.18, 0.10, 0.15, 0.22, 0.65, 0.55, 0.70, 0.18],
    },
    "Delphinus / Stenella (Pelagic Delphinids)": {
        "mean": [4.10, 3.88, 4.26, 2.45, 0.30, 4.15, 0.88, 0.03, 0.07, 0.32, 1.30, 1.45, 0.90, 0.04],
        "std":  [0.16, 0.20, 0.14, 0.22, 0.18, 0.40, 0.15, 0.08, 0.12, 0.24, 0.55, 0.50, 0.65, 0.08],
    },
    "Orcinus orca (Killer Whale)": {
        "mean": [3.35, 3.00, 3.78, 2.75, 0.28, 3.30, 0.45, 0.28, 0.24, 0.55, 2.85, 2.30, 0.70, 0.55],
        "std":  [0.24, 0.28, 0.24, 0.24, 0.20, 0.45, 0.25, 0.22, 0.22, 0.25, 0.40, 0.70, 0.65, 0.28],
    },
    "Megaptera novaeangliae (Humpback Whale)": {
        "mean": [2.75, 2.45, 3.05, 3.15, 0.28, 2.35, 0.88, 0.02, 0.05, 0.12, 1.10, 1.90, 0.10, 0.95],
        "std":  [0.24, 0.26, 0.24, 0.28, 0.20, 0.45, 0.16, 0.08, 0.10, 0.18, 0.35, 0.65, 0.25, 0.12],
    },
    "Balaenoptera spp. (Blue / Fin Whale)": {
        "mean": [1.85, 1.55, 2.08, 3.75, 0.25, 1.25, 0.90, 0.02, 0.04, 0.05, 1.00, 1.30, 0.05, 1.00],
        "std":  [0.26, 0.28, 0.24, 0.32, 0.20, 0.55, 0.15, 0.08, 0.10, 0.12, 0.25, 0.45, 0.15, 0.05],
    },
    "Myotis / Eptesicus (FM Ultrasonic Bat)": {
        "mean": [4.74, 4.58, 4.92, 0.85, 0.65, 6.80, 0.92, 0.02, 0.05, 0.05, 1.00, 1.35, 0.40, 0.00],
        "std":  [0.16, 0.18, 0.16, 0.22, 0.28, 0.55, 0.14, 0.08, 0.12, 0.12, 0.25, 0.45, 0.50, 0.05],
    },
    "Rhinolophus ferrumequinum (Horseshoe Bat)": {
        "mean": [4.91, 4.86, 4.94, 1.75, 0.08, 5.20, 0.95, 0.01, 0.03, 0.05, 1.00, 1.20, 0.20, 0.00],
        "std":  [0.08, 0.10, 0.08, 0.18, 0.10, 0.55, 0.12, 0.06, 0.08, 0.10, 0.20, 0.35, 0.35, 0.05],
    },
    "Passeriformes (Forest Songbirds)": {
        "mean": [3.60, 3.38, 3.82, 2.15, 0.26, 3.70, 0.82, 0.08, 0.08, 0.18, 1.35, 1.30, 0.05, 0.18],
        "std":  [0.18, 0.22, 0.18, 0.22, 0.18, 0.42, 0.18, 0.12, 0.12, 0.18, 0.55, 0.45, 0.20, 0.18],
    },
    "Anthropogenic (Vessel / Active Sonar)": {
        "mean": [2.68, 2.52, 2.85, 2.90, 0.06, 2.00, 0.05, 0.05, 0.05, 0.02, 1.15, 1.20, 0.05, 0.95],
        "std":  [0.35, 0.35, 0.35, 0.35, 0.12, 0.70, 0.15, 0.15, 0.15, 0.10, 0.40, 0.45, 0.20, 0.15],
    },
}


class BioTaxonHierarchy:
    """Modular 3-Level Bioacoustic Taxon Classifier (Apache-2.0, CPU-only, zero site shortcuts)."""

    def __init__(
        self,
        prototypes: Optional[Dict[str, Dict[str, List[float]]]] = None,
        ood_mahal_thresh: float = 4.6,
        min_bout_events: int = 5,
    ):
        self.prototypes: Dict[str, Dict[str, List[float]]] = (
            {k: {"mean": list(v["mean"]), "std": list(v["std"])} for k, v in prototypes.items()}
            if prototypes is not None
            else {k: {"mean": list(v["mean"]), "std": list(v["std"])} for k, v in DEFAULT_SPECIES_PROTOTYPES.items()}
        )
        self.ood_mahal_thresh = float(ood_mahal_thresh)
        self.min_bout_events = int(min_bout_events)

    @classmethod
    def load(cls, path: Optional[str] = None) -> "BioTaxonHierarchy":
        if path is None:
            cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxon_v6_open.json")
            path = cand if os.path.isfile(cand) else None
        if path is None or not os.path.isfile(path):
            return cls()
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return cls(
            prototypes=d.get("species_prototypes"),
            ood_mahal_thresh=float(d.get("ood_mahal_thresh", 4.6)),
            min_bout_events=int(d.get("min_bout_events", 5)),
        )

    def save(self, path: str, meta: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "schema": "wave_audit_taxon_v6_open",
            "license": "Apache-2.0",
            "feature_names": list(ENCOUNTER_FEATURE_NAMES),
            "level1_classes": list(LEVEL1_CLASSES),
            "level2_guilds": list(LEVEL2_GUILDS),
            "ood_mahal_thresh": self.ood_mahal_thresh,
            "min_bout_events": self.min_bout_events,
            "species_prototypes": self.prototypes,
            "meta": meta or {},
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=1, ensure_ascii=False)

    def fit_species_prototypes(
        self,
        labeled_encounters: Sequence[Tuple[str, np.ndarray]],
        min_std: float = 0.14,
        prior_weight: float = 0.25,
    ) -> "BioTaxonHierarchy":
        """Fit regularized diagonal-Mahalanobis species prototypes in < 10 ms on CPU!"""
        by_sp: Dict[str, List[np.ndarray]] = {}
        for sp, vec in labeled_encounters:
            by_sp.setdefault(str(sp), []).append(np.asarray(vec, dtype=np.float64))

        new_protos: Dict[str, Dict[str, List[float]]] = {}
        for sp, vecs in by_sp.items():
            mat = np.stack(vecs, axis=0)
            mu = np.mean(mat, axis=0)
            sd = np.maximum(np.std(mat, axis=0), min_std)
            # Blend weakly with physical prior if available to prevent small-N variance collapse!
            if sp in DEFAULT_SPECIES_PROTOTYPES and prior_weight > 0:
                p_mu = np.asarray(DEFAULT_SPECIES_PROTOTYPES[sp]["mean"], dtype=np.float64)
                p_sd = np.asarray(DEFAULT_SPECIES_PROTOTYPES[sp]["std"], dtype=np.float64)
                w = prior_weight if mat.shape[0] <= 3 else (0.10 * prior_weight)
                mu = (1.0 - w) * mu + w * p_mu
                sd = np.maximum(sd, 0.65 * p_sd)
            new_protos[sp] = {"mean": np.round(mu, 4).tolist(), "std": np.round(sd, 4).tolist()}
        # Retain any default prototypes not present in training fold so open-set remains well-covered
        for sp, pr in DEFAULT_SPECIES_PROTOTYPES.items():
            if sp not in new_protos:
                new_protos[sp] = pr
        self.prototypes = new_protos
        return self

    def classify_events(
        self,
        events: Sequence[Dict[str, Any]],
        click_rate_per_s: float = 0.0,
        habitat_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run full 3-Level BioTaxonHierarchy classification on `audit_recording()` output."""
        l1_counts: Dict[str, int] = {}
        l2_counts: Dict[str, int] = {}
        per_event = []
        for e in events:
            l1 = classify_level1_physics(e)
            e_ctx = dict(e)
            e_ctx["click_rate_context"] = click_rate_per_s
            l2, l2_conf = classify_level2_guild(e_ctx, habitat_hint=habitat_hint)
            l1_counts[l1] = l1_counts.get(l1, 0) + 1
            l2_counts[l2] = l2_counts.get(l2, 0) + 1
            per_event.append({"t0": e.get("t0"), "f_median": e.get("f_median"), "level1": l1, "level2": l2, "level2_conf": round(l2_conf, 3)})

        # Level 3: Joint H_T + H_P + H_I Encounter-Level Species ID + Mahalanobis Open-Set Gate
        n_ev = len(events)
        vec = extract_encounter_vector(events, click_rate_per_s=click_rate_per_s)
        tech_frac = l1_counts.get("Tech (Vessel/Sonar)", 0) / max(n_ev, 1)

        if n_ev < self.min_bout_events:
            l3 = {
                "species": "Insufficient Events (< 5) — Level 2 Only",
                "confidence": 0.0,
                "mahalanobis_rms": None,
                "is_novel_or_uncertain": True,
                "n_events_fused": n_ev,
                "top3": [],
            }
        elif tech_frac >= 0.70:
            l3 = {
                "species": "Anthropogenic (Vessel / Active Sonar)",
                "confidence": round(float(tech_frac), 3),
                "mahalanobis_rms": 0.5,
                "is_novel_or_uncertain": False,
                "n_events_fused": n_ev,
                "top3": [{"species": "Anthropogenic (Vessel / Active Sonar)", "prob": round(float(tech_frac), 3), "mahal_rms": 0.5}],
            }
        else:
            dists = []
            # Weight core physical axes (frequency band, duration, sweep rate, 3-way mix) most strongly
            weights = np.array([2.2, 1.5, 1.5, 2.0, 0.8, 1.4, 1.2, 1.4, 1.0, 1.0, 1.1, 0.6, 0.9, 1.2], dtype=np.float64)
            w_sum = float(np.sum(weights))
            for sp, pr in self.prototypes.items():
                if sp.startswith("Anthropogenic"):
                    continue
                mu = np.asarray(pr["mean"], dtype=np.float64)
                sd = np.maximum(np.asarray(pr["std"], dtype=np.float64), 0.10)
                z2 = ((vec - mu) / sd) ** 2
                d_rms = math.sqrt(float(np.sum(weights * z2) / w_sum))
                dists.append((sp, d_rms))
            dists.sort(key=lambda t: t[1])
            min_d = dists[0][1]
            # Softmax probabilities over negative squared RMS Mahalanobis distance
            logits = np.array([-0.5 * (d * d) for _, d in dists], dtype=np.float64)
            logits -= float(np.max(logits))
            probs = np.exp(logits)
            probs /= float(np.sum(probs)) + 1e-12
            top3 = [
                {"species": dists[i][0], "prob": round(float(probs[i]), 4), "mahal_rms": round(float(dists[i][1]), 3)}
                for i in range(min(3, len(dists)))
            ]
            is_ood = (min_d > self.ood_mahal_thresh)
            l3 = {
                "species": "Uncertain / Novel Species" if is_ood else dists[0][0],
                "best_known_species": dists[0][0],
                "confidence": round(float(probs[0]), 4) if not is_ood else round(float(max(0.0, 1.0 - min_d / (2.0 * self.ood_mahal_thresh))), 4),
                "mahalanobis_rms": round(float(min_d), 3),
                "is_novel_or_uncertain": bool(is_ood),
                "n_events_fused": n_ev,
                "top3": top3,
            }

        return {
            "level1_physics_counts": l1_counts,
            "level2_guild_counts": l2_counts,
            "level3_encounter_species": l3,
            "encounter_feature_vector": np.round(vec, 4).tolist(),
            "per_event_sample": per_event[:40],
        }
