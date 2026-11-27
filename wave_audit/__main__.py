"""Unified command-line interface for WAVE-AUDIT ("Subtract-and-Prove Bioacoustics").

Usage:
    python -m wave_audit audit <wav_path> [--ckpt PATH] [--out RESULT.json] ...
    python -m wave_audit watchdog <wav_path> --out RESULT.json ...
    python -m wave_audit watchdog-benchmark --out RESULT.json [--n 20]
    python -m wave_audit calibrate-benchmark --out RESULT.json [--trials 30]
    python -m wave_audit plot-watchdog --j001 ... --j002 ... --jbench ... --out FIG.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional, Sequence

DEPTH_SUBCOMMANDS = frozenset({
    "watchdog",
    "watchdog-benchmark",
    "calibrate-benchmark",
    "plot-watchdog",
})


def _build_audit_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m wave_audit audit",
        description=(
            "Run WAVE-AUDIT Layer 1 (pure-physics or WaveAuditResUNet + physics verifier) "
            "on a mono (M=1) or multi-channel (M>=2) WAV recording."
        ),
    )
    p.add_argument("wav_path", help="Path to input WAV file (read-only).")
    p.add_argument(
        "--ckpt",
        default=None,
        help="Optional path to trained WaveAuditResUNet checkpoint (e.g. wave_audit_proposer.pt). "
             "Omit to run pure-physics mode (numpy/scipy/soundfile only).",
    )
    p.add_argument("--thr", type=float, default=0.42, help="Neural proposer hysteresis seed threshold (default 0.42).")
    p.add_argument("--cont-thr", type=float, default=None, help="Optional hysteresis continuation threshold (default 0.55*thr).")
    p.add_argument("--passes", type=int, default=2, help="Subtract-and-repropose peeling passes (default 2).")
    p.add_argument(
        "--domain",
        choices=["dolphin", "orca", "baleen", "bird", "bat"],
        default="dolphin",
        help="Dimensionless acoustic domain preset (auto-scales time/frequency into 0.3-46 kHz; default dolphin).",
    )
    p.add_argument(
        "--scale-factor",
        type=float,
        default=None,
        help="Optional explicit dimensionless time-scale factor (`fs_virtual = fs * scale_factor`), overriding --domain.",
    )
    p.add_argument("--device", default=None, help="Torch device for neural proposer ('cuda', 'cpu', or auto).")
    p.add_argument("--t-start", type=float, default=0.0, help="Start time in seconds (default 0.0).")
    p.add_argument("--t-end", type=float, default=None, help="Optional end time in seconds (default full file).")
    p.add_argument("--fmin", type=float, default=None, help="Lower analysis frequency in Hz (defaults to --domain preset).")
    p.add_argument("--fmax", type=float, default=None, help="Upper analysis frequency in Hz (defaults to --domain preset).")
    p.add_argument("--min-dur", type=float, default=None, help="Minimum whistle duration in physical s (default 0.08 * scale_factor).")
    p.add_argument("--snr-seed", type=float, default=6.5, help="Pure-physics ridge seed SNR in dB (default 6.5).")
    p.add_argument("--target-fpr", type=float, default=0.01, help="Surrogate-calibrated empirical FPR target (default 0.01).")
    p.add_argument("--no-surrogates", action="store_true", help="Disable recording-internal surrogate calibration.")
    p.add_argument("--no-peel", action="store_true", help="Disable greedy waveform peeling of verified whistles.")
    p.add_argument("--run-injection", action="store_true", help="Run Horvitz-Thompson residual self-injection completeness.")
    p.add_argument("--n-inject", type=int, default=40, help="Number of self-injection calls (default 40).")
    p.add_argument("--classify", action="store_true", help="Run Stage-2 3-Level BioTaxonHierarchy species/guild classification.")
    p.add_argument("--taxon-weights", default=None, help="Optional path to portable taxon_v6_open.json weights.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for surrogates and injection (default 42).")
    p.add_argument("--out", default=None, help="Optional output JSON path (LF line endings).")
    return p


def _run_audit(argv: Sequence[str]) -> int:
    args = _build_audit_parser().parse_args(argv)
    if not os.path.isfile(args.wav_path):
        print(f"[wave_audit] Error: WAV file not found: {args.wav_path}", file=sys.stderr)
        return 2

    from wave_audit.core import DOMAIN_PRESETS, audit_recording, resolve_domain_scale

    sc = resolve_domain_scale(domain=args.domain, scale_factor=args.scale_factor)
    preset = DOMAIN_PRESETS[args.domain]
    fmin_phys = float(preset["fmin"] if args.fmin is None else args.fmin)
    fmax_phys = float(preset["fmax"] if args.fmax is None else args.fmax)
    min_dur_phys = float(preset.get("min_dur_s", 0.08 * sc)) if args.min_dur is None else float(args.min_dur)

    proposer = None
    if args.ckpt is not None:
        if not os.path.isfile(args.ckpt):
            print(f"[wave_audit] Error: checkpoint not found: {args.ckpt}", file=sys.stderr)
            return 2
        from wave_audit.proposer import NeuralWhistleProposer

        # Proposer runs inside audit_recording's virtual (time-scaled) coordinate frame!
        proposer = NeuralWhistleProposer(
            checkpoint_path=args.ckpt,
            device=args.device,
            prob_thresh=args.thr,
            cont_thresh=args.cont_thr,
            min_dur_s=min_dur_phys / sc,
            fmin=fmin_phys * sc,
            fmax=fmax_phys * sc,
        )

    t0 = time.time()
    res = audit_recording(
        args.wav_path,
        t_start=args.t_start,
        t_end=args.t_end,
        fmin=fmin_phys,
        fmax=fmax_phys,
        min_dur_s=min_dur_phys,
        snr_seed_db=args.snr_seed,
        run_surrogates=not args.no_surrogates,
        target_fpr=args.target_fpr,
        peel_whistles=not args.no_peel,
        n_passes=args.passes,
        neural_proposer=proposer,
        run_injection=args.run_injection,
        n_inject=args.n_inject,
        return_residual=args.run_injection,
        seed=args.seed,
        domain=args.domain,
        scale_factor=args.scale_factor,
    )
    res.pop("residual", None)
    elapsed = round(time.time() - t0, 2)
    res["meta"]["cli_runtime_s"] = elapsed
    res["meta"]["proposer_mode"] = (
        f"neural:{os.path.basename(args.ckpt)}@thr={args.thr}" if args.ckpt else "pure_physics"
    )

    if getattr(args, "classify", False):
        from wave_audit.taxon import BioTaxonHierarchy

        hier = BioTaxonHierarchy.load(getattr(args, "taxon_weights", None))
        hab_hint = "bird" if args.domain == "bird" else ("orca" if args.domain == "orca" else ("marine" if args.domain in ("dolphin", "baleen") else None))
        res["taxonomy"] = hier.classify_events(
            res.get("events", []),
            click_rate_per_s=float(res["summary"].get("click_rate_per_s", 0.0)),
            habitat_hint=hab_hint,
        )

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(res, fh, indent=1, ensure_ascii=False)

    m = res["meta"]
    s = res["summary"]
    sur = res["surrogate"]
    print(
        f"[wave_audit] {os.path.basename(args.wav_path)} | {m['n_channels']} ch @ {m['fs']:.0f} Hz "
        f"| {m['duration_s']:.1f} s ({elapsed:.1f} s runtime) | mode={m['proposer_mode']}"
    )
    print(
        f"  Certified whistles: {s['n_whistles']} ({s['whistle_rate_per_min']:.1f}/min) "
        f"| Candidates: {s['n_candidates']} | Impulses rejected: {s['n_impulses']} "
        f"| Clicks peeled: {s['n_clicks_peeled']} ({s['click_rate_per_s']:.1f}/s)"
    )
    print(
        f"  Surrogate calibration: thr={sur['threshold']:.1f} bits, "
        f"achieved_fpr={sur['achieved_fpr']:.4f} (n_null={sur['n_null']}) "
        f"| Clipping: {m['clip_frac'] * 100.0:.4f}%"
    )
    if args.out:
        print(f"  Wrote JSON: {args.out}")
    return 0


def _print_top_help() -> None:
    print(
        "usage: python -m wave_audit <command> [options]\n\n"
        "WAVE-AUDIT (\"Subtract-and-Prove Bioacoustics\") unified CLI.\n\n"
        "commands:\n"
        "  audit                Run Layer 1 full-band whistle/impulse audit (pure-physics or neural+physics)\n"
        "  watchdog             Run Layer 2 blind 4-hydrophone sensor-drift watchdog & multipath audit\n"
        "  watchdog-benchmark   Run Layer 2 5-regime synthetic adversarial watchdog stress test\n"
        "  calibrate-benchmark  Run Layer 2 acoustic 4-corner knock 3D self-calibration benchmark\n"
        "  plot-watchdog        Render Layer 2 300-dpi 4-panel watchdog validation figure\n\n"
        "Run `python -m wave_audit <command> --help` for command-specific options."
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        _print_top_help()
        return 0

    cmd = args[0]
    rest = args[1:]
    if cmd == "audit":
        return _run_audit(rest)
    if cmd == "classify":
        return _run_audit([*rest, "--classify"])
    if cmd in DEPTH_SUBCOMMANDS:
        from wave_audit.depth_multipath import _cli_main as depth_cli_main

        return depth_cli_main([cmd, *rest])

    print(f"[wave_audit] Unknown command: {cmd!r}\n", file=sys.stderr)
    _print_top_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
