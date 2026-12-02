"""Command line: register one or more moving TIFFs onto a reference TIFF."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .io import read_plane, write_plane
from .pipeline import RegistrationSettings, register, warp_to_reference
from .registrar import VesselRegistrar


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vessel-register",
        description="Find the rotation and integer shift that map each moving TIFF onto the reference TIFF.")
    parser.add_argument("reference", type=Path, help="fixed single-plane grayscale TIFF")
    parser.add_argument("moving", type=Path, nargs="+", help="one or more moving TIFFs")
    parser.add_argument("--radius", type=float, default=32.0, help="background radius in pixels (default 32)")
    parser.add_argument("--light-background", action="store_true", help="dark objects on a bright field")
    parser.add_argument("--no-background", action="store_true", help="skip background subtraction")
    parser.add_argument("--min-overlap", type=float, default=0.10,
                        help="minimum reference overlap for phase candidates (default 0.10)")
    parser.add_argument("--min-sift-inliers", type=int, default=4, help="SIFT support required before phase fallback (default 4)")
    parser.add_argument("--background-workers", type=int, default=1, help="threads for background subtraction (default 1)")
    parser.add_argument("--phase-only", action="store_true", help="run the original phase pipeline directly")
    parser.add_argument("--csv", type=Path, help="write one row per moving image to this CSV file")
    parser.add_argument("--json", type=Path, help="write every scored candidate to this JSON file")
    parser.add_argument("--aligned-dir", type=Path,
                        help="write each moving image, resampled into the reference frame, to this folder")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    settings = RegistrationSettings(background_radius=args.radius, light_background=args.light_background,
                                    subtract_background=not args.no_background,
                                    min_overlap_fraction=args.min_overlap)
    reference = read_plane(args.reference)
    registrar = None if args.phase_only else VesselRegistrar(
        reference, settings=settings, min_sift_inliers=args.min_sift_inliers,
        background_workers=args.background_workers)
    rows, details, failures = [], {}, 0
    for path in args.moving:
        moving = read_plane(path)
        if registrar is None:
            phase = register(reference, moving, settings, background_workers=args.background_workers)
            metrics = phase.summary()
            details[str(path)] = phase.to_dict()
            method = "phase"
        else:
            result = registrar.register(moving)
            metrics = result.summary()
            details[str(path)] = result.phase.to_dict() if result.phase else {
                "settings": asdict(settings), "candidates": [], "angle_candidates": []}
            details[str(path)]["summary"] = metrics
            details[str(path)]["settings"].update(min_sift_inliers=args.min_sift_inliers,
                                                background_workers=args.background_workers)
            method = result.method
        rows.append({"moving": str(path), **metrics})
        if metrics["angle_deg"] is None:
            failures += 1
            print(f"{path.name}: no eligible transform", file=sys.stderr)
            continue
        angle, dx, dy = metrics["angle_deg"], metrics["dx_px"], metrics["dy_px"]
        score = metrics["pearson_r"]
        score_text = "undefined" if score is None else f"{score:.5f}"
        print(f"{path.name}: {method}, rotate {angle:+g} deg, shift ({dx:+d}, {dy:+d}) px, "
              f"Pearson r {score_text}, overlap {metrics['overlap_pct']:.2f}%")
        if args.aligned_dir:
            aligned, _ = warp_to_reference(moving, angle, dx, dy, reference.shape)
            write_plane(args.aligned_dir / f"{path.stem}_aligned.tif", aligned.astype(np.float32))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"reference": str(args.reference), "results": details}, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
