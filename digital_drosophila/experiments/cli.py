"""Command-line interface for Project Digital Drosophila."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from digital_drosophila.connectome.loader import extract_visual_mb_circuit
from digital_drosophila.connectome.validator import validate_connectome_graph
from digital_drosophila.data.downloader import download_tier
from digital_drosophila.experiments.run_benchmarks import RESULTS_DIR, run_all_benchmarks
from digital_drosophila.visualization.plots import plot_benchmark_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Digital Drosophila CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="Download and verify real FlyWire v783 connectome datasets.")
    dl.add_argument("--tier", default="core", choices=["core", "full_connections", "all"])

    sub.add_parser("validate", help="Extract and biologically validate the FlyWire v783 Visual-MB circuit.")
    sub.add_parser("benchmark", help="Run full validation, Brian2 cross-validation, and Experiments A–E & G.")
    sub.add_parser("plot", help="Render scientific summary figures from benchmark_results.json.")

    args = parser.parse_args()
    if args.command == "download":
        download_tier(tier=args.tier)
    elif args.command == "validate":
        g = extract_visual_mb_circuit(side="right")
        rep = validate_connectome_graph(g)
        print(json.dumps(rep, indent=2))
    elif args.command == "benchmark":
        res = run_all_benchmarks()
        out_fig = plot_benchmark_summary(RESULTS_DIR / "benchmark_results.json")
        print(f"Generated benchmark figure: {out_fig}")
        print("Validation passed:", res["validation_passed"])
    elif args.command == "plot":
        out_fig = plot_benchmark_summary(RESULTS_DIR / "benchmark_results.json")
        print(f"Generated benchmark figure: {out_fig}")


if __name__ == "__main__":
    main()
