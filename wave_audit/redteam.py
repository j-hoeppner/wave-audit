"""WAVE-AUDIT Adversarial Red-Team & Self-Contradiction Benchmark Suite (7 Regimes).

Actively tries to BREAK WAVE-AUDIT across 7 hard acoustic & cross-domain stress regimes:
  R1: Ultra-fast FM chirps (30..250 kHz/s dolphin loops & scaled bat chirps)
  R2: Biphonic / nonlinear dual-voice calls (orca-like f1(t) + f2(t) + f2 +- f1 sidebands)
  R3: Adversarial anthropogenic spoofers (Navy LFM active-sonar pings + revving DEMON vessels)
  R4: Dense X-crossing choruses (2 overlapping whistles crossing at 30-90 deg, neural + 2-pass)
  R5: Extreme ADC clipping (5-20%) + deep -20 dB Lloyd's-mirror multipath notches
  R6: Ultra-short (35-75 ms) & ultra-low SNR (-3..+3 dB) physical boundary mapping
  R7: Dimensionless time-scale invariance (15-120 Hz baleen whale <-> 10 kHz dolphin <-> 80 kHz bat)

Produces reproducible JSON metrics with 95% Wilson CIs so `v3.0 -> v4.0` fixes are proven
strictly apples-to-apples on the exact same adversarial waveforms!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from wave_audit.core import audit_recording, verify_event


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [round(max(0.0, ctr - rad), 4), round(min(1.0, ctr + rad), 4)]


def _bg_ocean(N: int, fs: float, rng: np.random.Generator, rms: float = 0.05) -> np.ndarray:
    w = rng.standard_normal(N)
    W = np.fft.rfft(w)
    fr = np.fft.rfftfreq(N, 1.0 / fs)
    shape = 1.0 / np.maximum(fr / max(500.0, 0.01 * fs), 0.25) ** 0.65
    shape[0] = 0.0
    y = np.fft.irfft(W * shape, n=N)
    y /= float(np.std(y)) + 1e-12
    return (rms * y).astype(np.float64)


def _synth_fm_wave(
    f_inst: np.ndarray,
    fs: float,
    snr_db: float,
    bg_rms: float,
    n_harmonics: int = 2,
    taper_pow: float = 0.45,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(0)
    N = f_inst.size
    u = np.linspace(0.0, 1.0, N)
    phi = 2.0 * np.pi * np.cumsum(f_inst) / fs + float(rng.uniform(0.0, 2.0 * np.pi))
    env = np.sin(np.pi * u) ** taper_pow if taper_pow > 0 else np.ones(N, dtype=np.float64)
    s = np.zeros(N, dtype=np.float64)
    for k in range(1, n_harmonics + 1):
        if k * float(np.max(f_inst)) >= 0.45 * fs:
            break
        ak = 1.0 / (k ** 1.25)
        s += ak * env * np.cos(k * phi + float(rng.uniform(0.0, 2.0 * np.pi)))
    s /= float(np.sqrt(np.mean(s ** 2))) + 1e-12
    # Scaled relative to broadband ocean RMS (matching core._synthesize_injection_whistle)
    return s * (bg_rms * (10.0 ** (snr_db / 20.0)) * 0.45)


# ---------------------------------------------------------------------------
# R1: Ultra-Fast FM Chirps (30..250 kHz/s)
# ---------------------------------------------------------------------------

def run_r1_ultrafast_chirps(fs: float = 96000.0, n_per_rate: int = 10, seed: int = 101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rates_khz_s = [30.0, 60.0, 100.0, 150.0, 200.0, 250.0]
    by_rate = {}
    tot_ok, tot_n = 0, 0
    for rate in rates_khz_s:
        ok, bics, caps, f_rmses = 0, [], [], []
        for _ in range(n_per_rate):
            # Span 8..22 kHz depending on rate so duration stays 0.08..0.16 s
            dur = float(np.clip(16.0 / max(rate, 1.0), 0.08, 0.18))
            span_hz = rate * 1000.0 * dur
            if span_hz > 24000.0:
                dur = 24000.0 / (rate * 1000.0)
                span_hz = 24000.0
            f_lo = float(rng.uniform(4500.0, 9000.0))
            f_hi = min(36000.0, f_lo + span_hz)
            going_up = bool(rng.random() < 0.5)
            N_ev = int(round(dur * fs))
            f_inst = np.linspace(f_lo, f_hi, N_ev) if going_up else np.linspace(f_hi, f_lo, N_ev)
            y = _bg_ocean(int(round((dur + 1.0) * fs)), fs, rng, rms=0.05)
            i0 = int(round(0.5 * fs))
            y[i0:i0 + N_ev] += _synth_fm_wave(f_inst, fs, snr_db=12.0, bg_rms=0.05, n_harmonics=2, rng=rng)
            ev = verify_event(y[None, :], fs, 0.5, 0.5 + dur, f_lo - 200.0, f_hi + 200.0, x_start_s=0.0)
            is_ton = ev["verdict"] == "tonal"
            ok += int(is_ton)
            tot_ok += int(is_ton)
            tot_n += 1
            bics.append(float(ev.get("delta_bic_tonal", 0.0)))
            caps.append(float(ev.get("box_tonal_capture", 0.0)))
            ct = np.asarray(ev.get("contour_t", []), dtype=np.float64) - 0.5
            cf = np.asarray(ev.get("contour_f", []), dtype=np.float64)
            if ct.size >= 3:
                f_gt = np.interp(ct, np.linspace(0.0, dur, N_ev), f_inst)
                f_rmses.append(float(np.sqrt(np.mean((cf - f_gt) ** 2))))
        by_rate[f"{int(rate)}kHz_s"] = {
            "n": n_per_rate,
            "tonal_hits": ok,
            "tonal_rate": round(ok / n_per_rate, 4),
            "ci95": wilson_ci(ok, n_per_rate),
            "bic_p50": round(float(np.median(bics)), 1),
            "box_cap_p50": round(float(np.median(caps)), 3),
            "freq_rmse_hz_p50": round(float(np.median(f_rmses)), 1) if f_rmses else None,
        }
    return {
        "overall_tonal_rate": round(tot_ok / max(tot_n, 1), 4),
        "overall_ci95": wilson_ci(tot_ok, tot_n),
        "n_total": tot_n,
        "by_sweep_rate": by_rate,
    }


# ---------------------------------------------------------------------------
# R2: Biphonic / Nonlinear Dual-Voice Calls (Orca-like f1 + f2 + sidebands)
# ---------------------------------------------------------------------------

def run_r2_biphonic_dual_voice(fs: float = 96000.0, n_calls: int = 30, seed: int = 202) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_v1_tonal, n_false_imp, n_biphonic_flagged, n_both_recovered = 0, 0, 0, 0
    for _ in range(n_calls):
        dur = float(rng.uniform(0.30, 0.55))
        N_ev = int(round(dur * fs))
        u = np.linspace(0.0, 1.0, N_ev)
        # Voice 1 (low-frequency modulated component: 1.5..4.2 kHz)
        f1a = float(rng.uniform(1500.0, 2800.0))
        f1b = float(rng.uniform(2200.0, 4200.0))
        f1 = f1a + (f1b - f1a) * u + 250.0 * np.sin(np.pi * u)
        # Voice 2 (independent high-frequency voice: 6.5..14.5 kHz, NOT a harmonic multiple of f1!)
        f2a = float(rng.uniform(6800.0, 11500.0))
        f2b = float(rng.uniform(8500.0, 15000.0))
        f2 = f2a + (f2b - f2a) * (1.0 - u) + 600.0 * np.sin(2.0 * np.pi * u)
        phi1 = 2.0 * np.pi * np.cumsum(f1) / fs + rng.uniform(0, 2 * np.pi)
        phi2 = 2.0 * np.pi * np.cumsum(f2) / fs + rng.uniform(0, 2 * np.pi)
        env = np.sin(np.pi * u) ** 0.45
        # True biphonic waveform: voice 1 (k=1,2) + voice 2 (k=1,2) + nonlinear f2 +- f1 sidebands!
        w1 = env * (np.cos(phi1) + 0.45 * np.cos(2 * phi1))
        w2 = env * (0.85 * np.cos(phi2) + 0.35 * np.cos(2 * phi2))
        sb = env * float(rng.uniform(0.15, 0.30)) * (np.cos(phi2 + phi1) + np.cos(phi2 - phi1))
        sig = w1 + w2 + sb
        sig /= float(np.sqrt(np.mean(sig ** 2))) + 1e-12
        sig *= 0.05 * (10.0 ** (12.0 / 20.0)) * 0.55

        y = _bg_ocean(int(round((dur + 1.0) * fs)), fs, rng, rms=0.05)
        i0 = int(round(0.5 * fs))
        y[i0:i0 + N_ev] += sig

        # Verify primary low voice box [f1_min, f1_max] (as a real detector does)
        ev1 = verify_event(
            y[None, :], fs, 0.5, 0.5 + dur,
            float(np.min(f1)) - 200.0, float(np.max(f1)) + 200.0,
            x_start_s=0.0, return_wave=True,
        )
        if ev1["verdict"] == "tonal":
            n_v1_tonal += 1
        elif ev1["verdict"] == "impulse":
            n_false_imp += 1
        if ev1.get("biphonic_detected", False):
            n_biphonic_flagged += 1

        # Check secondary voice recovery directly in residual after peeling voice 1!
        y_res = y.copy()
        if "s_tonal" in ev1:
            sw = ev1["s_tonal"][0]
            y_res[i0:i0 + sw.size] -= sw
        ev2 = verify_event(
            y_res[None, :], fs, 0.5, 0.5 + dur,
            float(np.min(f2)) - 250.0, float(np.max(f2)) + 250.0,
            x_start_s=0.0,
        )
        if ev1["verdict"] == "tonal" and ev2["verdict"] == "tonal":
            n_both_recovered += 1

    return {
        "n_calls": n_calls,
        "voice1_tonal_rate": round(n_v1_tonal / n_calls, 4),
        "voice1_tonal_ci95": wilson_ci(n_v1_tonal, n_calls),
        "false_impulse_rate": round(n_false_imp / n_calls, 4),
        "biphonic_auto_flagged_rate": round(n_biphonic_flagged / n_calls, 4),
        "biphonic_auto_flagged_ci95": wilson_ci(n_biphonic_flagged, n_calls),
        "both_voices_recovered_rate": round(n_both_recovered / n_calls, 4),
        "both_voices_ci95": wilson_ci(n_both_recovered, n_calls),
    }


# ---------------------------------------------------------------------------
# R3: Adversarial Anthropogenic Spoofers (Active LFM Sonar + DEMON Vessels)
# ---------------------------------------------------------------------------

def run_r3_sonar_and_vessel_spoofers(fs: float = 96000.0, n_each: int = 25, seed: int = 303) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    # 3a: Navy / echosounder Active LFM Sonar Pings (mathematically exact linear chirp + flat Tukey envelope + pure k=1!)
    sonar_fooled, sonar_guarded = 0, 0
    for _ in range(n_each):
        dur = float(rng.uniform(0.35, 1.05))
        f0 = float(rng.uniform(3000.0, 9000.0))
        bw = float(rng.uniform(1200.0, 5000.0)) * float(rng.choice([-1.0, 1.0]))
        f1 = float(np.clip(f0 + bw, 2000.0, 16000.0))
        N_ev = int(round(dur * fs))
        f_inst = np.linspace(f0, f1, N_ev)
        phi = 2.0 * np.pi * np.cumsum(f_inst) / fs + rng.uniform(0, 2 * np.pi)
        # Mechanical Tukey flat-top pulse envelope (10 ms rise/fall) + pure fundamental (zero biological harmonics/vibrato)
        env = signal.windows.tukey(N_ev, alpha=0.06)
        ping = env * np.cos(phi)
        ping /= float(np.sqrt(np.mean(ping ** 2))) + 1e-12
        ping *= 0.05 * (10.0 ** (14.0 / 20.0)) * 0.45

        y = _bg_ocean(int(round((dur + 1.0) * fs)), fs, rng, rms=0.05)
        i0 = int(round(0.5 * fs))
        y[i0:i0 + N_ev] += ping
        ev = verify_event(y[None, :], fs, 0.5, 0.5 + dur, min(f0, f1) - 150.0, max(f0, f1) + 150.0, x_start_s=0.0)
        if ev["verdict"] == "tonal":
            sonar_fooled += 1
        if ev.get("sonar_lfm_guard", False):
            sonar_guarded += 1

    # 3b: Revving Maneuvering Vessel FM Sweeps (<650 Hz, +6..+9 dB surge + strong 8-20 Hz DEMON cavitation AM in 1-8 kHz!)
    vessel_fooled, vessel_guarded = 0, 0
    for _ in range(n_each):
        dur = float(rng.uniform(0.25, 0.65))
        tot_s = dur + 1.2
        N_tot = int(round(tot_s * fs))
        t_tot = np.arange(N_tot, dtype=np.float64) / fs
        # Continuous propeller cavitation carrier (1..8 kHz) amplitude-modulated at blade rate 8..20 Hz (strong DEMON comb!)
        cav = rng.standard_normal(N_tot)
        sos_c = signal.butter(4, [1000.0 / (0.5 * fs), 8000.0 / (0.5 * fs)], btype="bandpass", output="sos")
        cav = signal.sosfiltfilt(sos_c, cav)
        cav /= float(np.std(cav)) + 1e-12
        blade_hz = float(rng.uniform(8.0, 20.0))
        cav_mod = cav * (1.0 + 0.85 * np.cos(2.0 * np.pi * blade_hz * t_tot) + 0.45 * np.cos(4.0 * np.pi * blade_hz * t_tot))
        y = _bg_ocean(N_tot, fs, rng, rms=0.05) + 0.14 * cav_mod

        # Revving engine tonal (< 650 Hz) surging +6..+9 dB above flanking continuous engine hum (evades simple 5.5 dB fg_excess!)
        f_base = float(rng.uniform(320.0, 540.0))
        f_rev = f_base * float(rng.uniform(1.12, 1.32))
        i0 = int(round(0.6 * fs))
        N_ev = int(round(dur * fs))
        f_all = np.full(N_tot, f_base, dtype=np.float64)
        f_all[i0:i0 + N_ev] = np.linspace(f_base, f_rev, N_ev)
        f_all[i0 + N_ev:] = f_rev
        amp_all = np.full(N_tot, 0.04, dtype=np.float64)
        amp_all[i0:i0 + N_ev] = 0.04 * (10.0 ** (float(rng.uniform(6.5, 9.5)) / 20.0)) * (0.4 + 0.6 * np.sin(np.pi * np.linspace(0, 1, N_ev)))
        phi_e = 2.0 * np.pi * np.cumsum(f_all) / fs
        y += amp_all * (np.cos(phi_e) + 0.4 * np.cos(2 * phi_e))

        ev = verify_event(y[None, :], fs, 0.6, 0.6 + dur, f_base - 80.0, f_rev + 80.0, x_start_s=0.0)
        if ev["verdict"] == "tonal":
            vessel_fooled += 1
        if ev.get("vessel_tonal_guard", False) or ev.get("demon_vessel_guard", False):
            vessel_guarded += 1

    # 3c: Control — Real discrete biological whistles (must NOT be tripped by sonar or DEMON guards!)
    bio_ctrl_ok, bio_sonar_fp, bio_demon_fp = 0, 0, 0
    for _ in range(n_each):
        dur = float(rng.uniform(0.25, 0.65))
        N_ev = int(round(dur * fs))
        u = np.linspace(0.0, 1.0, N_ev)
        # Biological whistle: curved FM (arch/sine/inflection) + harmonics k=2..3
        fa = float(rng.uniform(3500.0, 11000.0))
        fb = float(rng.uniform(5000.0, 15000.0))
        f_inst = fa + (fb - fa) * u + float(rng.uniform(600.0, 2200.0)) * np.sin(np.pi * float(rng.uniform(1.0, 2.2)) * u)
        f_inst = np.clip(f_inst, 1200.0, 20000.0)
        y = _bg_ocean(int(round((dur + 1.0) * fs)), fs, rng, rms=0.05)
        i0 = int(round(0.5 * fs))
        y[i0:i0 + N_ev] += _synth_fm_wave(f_inst, fs, snr_db=12.0, bg_rms=0.05, n_harmonics=2, rng=rng)
        ev = verify_event(y[None, :], fs, 0.5, 0.5 + dur, float(np.min(f_inst)) - 200.0, float(np.max(f_inst)) + 200.0, x_start_s=0.0)
        if ev["verdict"] == "tonal":
            bio_ctrl_ok += 1
        if ev.get("sonar_lfm_guard", False):
            bio_sonar_fp += 1
        if ev.get("demon_vessel_guard", False):
            bio_demon_fp += 1

    return {
        "n_per_subregime": n_each,
        "sonar_lfm_false_tonal_rate": round(sonar_fooled / n_each, 4),
        "sonar_lfm_false_tonal_ci95": wilson_ci(sonar_fooled, n_each),
        "sonar_lfm_guarded_rate": round(sonar_guarded / n_each, 4),
        "revving_demon_vessel_false_tonal_rate": round(vessel_fooled / n_each, 4),
        "revving_demon_vessel_ci95": wilson_ci(vessel_fooled, n_each),
        "revving_demon_vessel_guarded_rate": round(vessel_guarded / n_each, 4),
        "bio_whistle_control_tonal_rate": round(bio_ctrl_ok / n_each, 4),
        "bio_control_sonar_fp_rate": round(bio_sonar_fp / n_each, 4),
        "bio_control_demon_fp_rate": round(bio_demon_fp / n_each, 4),
    }


# ---------------------------------------------------------------------------
# R4: Dense X-Crossing Choruses (Full Neural Proposer + 2-Pass Peeling!)
# ---------------------------------------------------------------------------

def run_r4_dense_x_crossings(
    ckpt_path: str,
    fs: float = 96000.0,
    n_scenes: int = 25,
    seed: int = 404,
) -> Dict[str, Any]:
    from wave_audit.proposer import NeuralWhistleProposer

    rng = np.random.default_rng(seed)
    proposer = NeuralWhistleProposer(checkpoint_path=ckpt_path, prob_thresh=0.42, hysteresis=True)
    tot_gt, hit_gt, both_ok, swap_errs = 0, 0, 0, 0

    for _ in range(n_scenes):
        dur = 0.45
        N_tot = int(round(1.6 * fs))
        y = _bg_ocean(N_tot, fs, rng, rms=0.05)
        f_mid = float(rng.uniform(7500.0, 14500.0))
        df_half = float(rng.uniform(2200.0, 4200.0))
        N_ev = int(round(dur * fs))
        # Exact X-crossing: upsweep crosses downsweep right at the midpoint!
        f_up = np.linspace(f_mid - df_half, f_mid + df_half, N_ev)
        f_dn = np.linspace(f_mid + df_half, f_mid - df_half, N_ev)
        i0 = int(round(0.55 * fs))
        y[i0:i0 + N_ev] += _synth_fm_wave(f_up, fs, snr_db=12.0, bg_rms=0.05, n_harmonics=2, rng=rng)
        y[i0:i0 + N_ev] += _synth_fm_wave(f_dn, fs, snr_db=11.0, bg_rms=0.05, n_harmonics=2, rng=rng)

        res = audit_recording(
            y[None, :], fs=fs, fmin=300.0, fmax=40000.0,
            chunk_s=2.0, overlap_s=0.0, run_surrogates=False,
            peel_whistles=True, n_passes=2, neural_proposer=proposer,
        )
        whs = res["whistles"]
        t_gt = 0.55 + np.linspace(0.0, dur, N_ev)

        matched_up, matched_dn = False, False
        for w in whs:
            ct = np.asarray(w["contour_t"], dtype=np.float64)
            cf = np.asarray(w["contour_f"], dtype=np.float64)
            ov = min(0.55 + dur, w["t1"]) - max(0.55, w["t0"])
            if ov < 0.35 * dur or ct.size < 4:
                continue
            err_up = float(np.mean(np.abs(cf - np.interp(ct, t_gt, f_up))))
            err_dn = float(np.mean(np.abs(cf - np.interp(ct, t_gt, f_dn))))
            if err_up < 450.0:
                matched_up = True
            if err_dn < 450.0:
                matched_dn = True
            # Detect X-swap: follows f_up on first half and f_dn on second half (or vice versa!)
            mid_t = 0.55 + 0.5 * dur
            m1, m2 = ct < mid_t, ct >= mid_t
            if np.sum(m1) >= 2 and np.sum(m2) >= 2:
                e1_up = float(np.mean(np.abs(cf[m1] - np.interp(ct[m1], t_gt, f_up))))
                e2_dn = float(np.mean(np.abs(cf[m2] - np.interp(ct[m2], t_gt, f_dn))))
                e1_dn = float(np.mean(np.abs(cf[m1] - np.interp(ct[m1], t_gt, f_dn))))
                e2_up = float(np.mean(np.abs(cf[m2] - np.interp(ct[m2], t_gt, f_up))))
                if (e1_up < 450 and e2_dn < 450) or (e1_dn < 450 and e2_up < 450):
                    swap_errs += 1

        tot_gt += 2
        hit_gt += int(matched_up) + int(matched_dn)
        both_ok += int(matched_up and matched_dn)

    return {
        "n_scenes": n_scenes,
        "n_gt_contours": tot_gt,
        "contour_recall": round(hit_gt / tot_gt, 4),
        "contour_recall_ci95": wilson_ci(hit_gt, tot_gt),
        "both_crossing_voices_rate": round(both_ok / n_scenes, 4),
        "both_crossing_ci95": wilson_ci(both_ok, n_scenes),
        "identity_swap_count": swap_errs,
        "identity_swap_rate_per_scene": round(swap_errs / n_scenes, 4),
    }


# ---------------------------------------------------------------------------
# R5: Extreme ADC Clipping (5..20%) + Deep -20 dB Lloyd's-Mirror Fading
# ---------------------------------------------------------------------------

def run_r5_clipping_and_lloyds_mirror(fs: float = 96000.0, n_per_cell: int = 10, seed: int = 505) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    by_clip = {}
    tot_ok, tot_imp, tot_n = 0, 0, 0
    for clip_pct in (5, 10, 20):
        ok, imp = 0, 0
        for _ in range(n_per_cell):
            dur = float(rng.uniform(0.28, 0.50))
            N_ev = int(round(dur * fs))
            u = np.linspace(0.0, 1.0, N_ev)
            fa = float(rng.uniform(4000.0, 10000.0))
            fb = float(rng.uniform(6000.0, 15000.0))
            f_inst = fa + (fb - fa) * u + 1200.0 * np.sin(np.pi * u)
            phi = 2.0 * np.pi * np.cumsum(f_inst) / fs
            # Deep -20 dB Lloyd's-mirror multipath (r_surf = -0.90!)
            tau_t = np.linspace(0.4e-3, 1.2e-3, N_ev)
            env = np.sin(np.pi * u) ** 0.4
            sig = env * (np.cos(phi) - 0.90 * np.cos(phi - 2.0 * np.pi * f_inst * tau_t))
            sig += 0.4 * env * (np.cos(2 * phi) - 0.90 * np.cos(2 * phi - 4.0 * np.pi * f_inst * tau_t))
            sig /= float(np.sqrt(np.mean(sig ** 2))) + 1e-12
            sig *= 0.35

            y = _bg_ocean(int(round((dur + 1.0) * fs)), fs, rng, rms=0.05)
            i0 = int(round(0.5 * fs))
            y[i0:i0 + N_ev] += sig
            # Hard ADC clipping of top `clip_pct`% of event samples!
            ev_abs = np.abs(y[i0:i0 + N_ev])
            thr_clip = float(np.quantile(ev_abs, 1.0 - clip_pct / 100.0))
            y = np.clip(y, -thr_clip, thr_clip) / max(thr_clip, 1e-9)

            ev = verify_event(y[None, :], fs, 0.5, 0.5 + dur, float(np.min(f_inst)) - 200.0, float(np.max(f_inst)) + 200.0, x_start_s=0.0)
            ok += int(ev["verdict"] == "tonal")
            imp += int(ev["verdict"] == "impulse")
            tot_ok += int(ev["verdict"] == "tonal")
            tot_imp += int(ev["verdict"] == "impulse")
            tot_n += 1
        by_clip[f"clip_{clip_pct}pct_lloyd20dB"] = {
            "n": n_per_cell,
            "tonal_rate": round(ok / n_per_cell, 4),
            "ci95": wilson_ci(ok, n_per_cell),
            "false_impulse_rate": round(imp / n_per_cell, 4),
        }
    return {
        "overall_tonal_rate": round(tot_ok / max(tot_n, 1), 4),
        "overall_ci95": wilson_ci(tot_ok, tot_n),
        "overall_false_impulse_rate": round(tot_imp / max(tot_n, 1), 4),
        "by_severity": by_clip,
    }


# ---------------------------------------------------------------------------
# R6: Ultra-Short (35..75 ms) & Ultra-Low SNR (-3..+3 dB) Boundary Mapping
# ---------------------------------------------------------------------------

def run_r6_short_and_low_snr(fs: float = 96000.0, n_per_cell: int = 10, seed: int = 606) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    by_dur = {}
    for dur_ms in (35, 50, 65):
        ok = 0
        dur = dur_ms / 1000.0
        for _ in range(n_per_cell):
            N_ev = int(round(dur * fs))
            fa = float(rng.uniform(5000.0, 12000.0))
            fb = fa + float(rng.uniform(-2500.0, 3500.0))
            f_inst = np.linspace(fa, fb, N_ev)
            y = _bg_ocean(int(round(1.2 * fs)), fs, rng, rms=0.05)
            i0 = int(round(0.5 * fs))
            y[i0:i0 + N_ev] += _synth_fm_wave(f_inst, fs, snr_db=10.0, bg_rms=0.05, n_harmonics=2, rng=rng)
            ev = verify_event(y[None, :], fs, 0.5, 0.5 + dur, min(fa, fb) - 200.0, max(fa, fb) + 200.0, x_start_s=0.0)
            ok += int(ev["verdict"] == "tonal")
        by_dur[f"dur_{dur_ms}ms_10dB"] = {"n": n_per_cell, "tonal_rate": round(ok / n_per_cell, 4), "ci95": wilson_ci(ok, n_per_cell)}

    by_snr = {}
    for snr_db in (-3.0, 0.0, 3.0):
        ok = 0
        dur = 0.30
        for _ in range(n_per_cell):
            N_ev = int(round(dur * fs))
            fa = float(rng.uniform(5000.0, 11000.0))
            fb = fa + float(rng.uniform(1000.0, 3500.0))
            f_inst = np.linspace(fa, fb, N_ev) + 600.0 * np.sin(np.pi * np.linspace(0, 1, N_ev))
            y = _bg_ocean(int(round(1.4 * fs)), fs, rng, rms=0.05)
            i0 = int(round(0.5 * fs))
            y[i0:i0 + N_ev] += _synth_fm_wave(f_inst, fs, snr_db=snr_db, bg_rms=0.05, n_harmonics=2, rng=rng)
            ev = verify_event(y[None, :], fs, 0.5, 0.5 + dur, float(np.min(f_inst)) - 200.0, float(np.max(f_inst)) + 200.0, x_start_s=0.0)
            ok += int(ev["verdict"] == "tonal")
        by_snr[f"snr_{int(snr_db)}dB_300ms"] = {"n": n_per_cell, "tonal_rate": round(ok / n_per_cell, 4), "ci95": wilson_ci(ok, n_per_cell)}

    return {"ultra_short": by_dur, "ultra_low_snr": by_snr}


# ---------------------------------------------------------------------------
# R7: Dimensionless Time-Scale Invariance (Baleen 20-120 Hz <-> Dolphin <-> Bat 80 kHz)
# ---------------------------------------------------------------------------

def run_r7_dimensionless_invariance(use_domain_scaling: bool = False, seed: int = 707) -> Dict[str, Any]:
    """Build mathematically IDENTICAL dimensionless discrete sequences x[n] interpreted at:
      - Dolphin: fs =  96,000 Hz (f =  2.0..10.0 kHz, dur = 0.40 s, scale = 1.0)
      - Baleen : fs =   1,200 Hz (f =  25..125 Hz,    dur = 32.0 s, scale = 80.0 -> fs_virt = 96 kHz)
      - Bat    : fs = 384,000 Hz (f =  8.0..40.0 kHz... wait: 16..80 kHz, dur = 0.05 s, scale = 0.125 -> fs_virt = 48 kHz;
                                  or fs = 768,000 Hz, f = 16..80 kHz, dur = 0.05 s, scale = 0.125 -> fs_virt = 96 kHz!)
    Because x[n] is IDENTICAL sample-for-sample, exact dimensionless invariance demands IDENTICAL
    Delta-BIC_tonal and 100% tonal certification across all 3 physical scales!
    """
    rng = np.random.default_rng(seed)
    N_tot = int(round(1.6 * 96000.0))
    i0 = int(round(0.5 * 96000.0))
    N_ev = int(round(0.40 * 96000.0))
    u = np.linspace(0.0, 1.0, N_ev)

    # Generate 10 exact dimensionless sample arrays x[n]
    specs = [
        ("dolphin_1x", 96000.0, 1.0, "dolphin"),
        ("baleen_80x", 1200.0, 80.0, "baleen"),
        ("bat_0p125x", 768000.0, 0.125, "bat"),
    ]
    bics_by_dom: Dict[str, List[float]] = {s[0]: [] for s in specs}
    hits_by_dom: Dict[str, int] = {s[0]: 0 for s in specs}
    n_trials = 10

    for _ in range(n_trials):
        # Dimensionless frequency in cycles/sample: [0.025 .. 0.105] -> 2.4..10.1 kHz @ 96k, 30..126 Hz @ 1.2k, 19.2..80.6 kHz @ 768k!
        omega_a = float(rng.uniform(0.025, 0.055))
        omega_b = float(rng.uniform(0.065, 0.105))
        omega = omega_a + (omega_b - omega_a) * u + 0.008 * np.sin(np.pi * u)
        phi = 2.0 * np.pi * np.cumsum(omega) + rng.uniform(0, 2 * np.pi)
        env = np.sin(np.pi * u) ** 0.45
        sig = env * (np.cos(phi) + 0.4 * np.cos(2 * phi))
        sig /= float(np.sqrt(np.mean(sig ** 2))) + 1e-12
        y = rng.standard_normal(N_tot) * 0.05
        y[i0:i0 + N_ev] += sig * 0.05 * (10.0 ** (12.0 / 20.0)) * 0.45

        for dname, fs_phys, sc, dom_key in specs:
            t0_p = i0 / fs_phys
            t1_p = (i0 + N_ev) / fs_phys
            f0_p = float(np.min(omega)) * fs_phys * 0.90
            f1_p = float(np.max(omega)) * fs_phys * 1.10
            if use_domain_scaling:
                ev = verify_event(y[None, :], fs_phys, t0_p, t1_p, f0_p, f1_p, x_start_s=0.0, scale_factor=sc)
            else:
                ev = verify_event(y[None, :], fs_phys, t0_p, t1_p, f0_p, f1_p, x_start_s=0.0)
            hits_by_dom[dname] += int(ev["verdict"] == "tonal")
            bics_by_dom[dname].append(float(ev.get("delta_bic_tonal", 0.0)))

    ref = np.asarray(bics_by_dom["dolphin_1x"], dtype=np.float64)
    out = {}
    for dname, _, sc, _ in specs:
        arr = np.asarray(bics_by_dom[dname], dtype=np.float64)
        rel_diff = np.abs(arr - ref) / np.maximum(np.abs(ref), 1.0)
        out[dname] = {
            "n": n_trials,
            "scale_factor": sc,
            "tonal_rate": round(hits_by_dom[dname] / n_trials, 4),
            "ci95": wilson_ci(hits_by_dom[dname], n_trials),
            "bic_p50": round(float(np.median(arr)), 1),
            "max_rel_bic_diff_vs_dolphin": round(float(np.max(rel_diff)), 5),
        }
    return out


def run_full_redteam(
    ckpt_path: str,
    tag: str = "v3_baseline",
    use_domain_scaling: bool = False,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"[redteam:{tag}] Running 7-regime adversarial self-contradiction suite...", flush=True)
    res: Dict[str, Any] = {
        "meta": {"tag": tag, "checkpoint": os.path.basename(ckpt_path), "use_domain_scaling": use_domain_scaling},
        "R1_ultrafast_chirps": run_r1_ultrafast_chirps(),
        "R2_biphonic_dual_voice": run_r2_biphonic_dual_voice(),
        "R3_sonar_and_vessel_spoofers": run_r3_sonar_and_vessel_spoofers(),
        "R4_dense_x_crossings": run_r4_dense_x_crossings(ckpt_path),
        "R5_clipping_and_lloyds_mirror": run_r5_clipping_and_lloyds_mirror(),
        "R6_short_and_low_snr": run_r6_short_and_low_snr(),
        "R7_dimensionless_invariance": run_r7_dimensionless_invariance(use_domain_scaling=use_domain_scaling),
    }
    res["meta"]["runtime_s"] = round(time.time() - t0, 1)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(res, fh, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="WAVE-AUDIT 7-Regime Adversarial Red-Team Benchmark")
    ap.add_argument("--ckpt", default="DOLPHIN-EAR/_arbeitskopie/modelle/wave_audit_proposer_v3.pt")
    ap.add_argument("--tag", default="v3_baseline")
    ap.add_argument("--domain-scaling", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_full_redteam(args.ckpt, tag=args.tag, use_domain_scaling=args.domain_scaling, out_json=args.out)
