"""Command-line interface for Project Digital Drosophila."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from digital_drosophila.connectome.loader import extract_visual_mb_circuit
from digital_drosophila.connectome.validator import validate_connectome_graph
from digital_drosophila.data.downloader import download_tier
from digital_drosophila.experiments.milestone2_experiments import run_milestone2
from digital_drosophila.experiments.milestone3_graded_optic import run_milestone3
from digital_drosophila.experiments.milestone35_rigor_controls import run_milestone35
from digital_drosophila.experiments.milestone4_digits_invariance import run_milestone4
from digital_drosophila.experiments.milestone5_central_brain_flyspeak import run_milestone5
from digital_drosophila.experiments.run_benchmarks import RESULTS_DIR, run_all_benchmarks
from digital_drosophila.visualization.plots import (
    plot_benchmark_summary,
    plot_milestone2_summary,
    plot_milestone3_summary,
    plot_milestone35_summary,
    plot_milestone4_summary,
    plot_milestone5_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Digital Drosophila CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="Download and verify real FlyWire v783 connectome datasets.")
    dl.add_argument("--tier", default="core", choices=["core", "full_connections", "all"])

    sub.add_parser("validate", help="Extract and biologically validate the FlyWire v783 Visual-MB circuit.")
    sub.add_parser("benchmark", help="Run full validation, Brian2 cross-validation, and Experiments A–G.")
    sub.add_parser("milestone2", help="Run Milestone 2 bilateral 2-hop Optic-MB, 4-class, and reversal experiments.")
    sub.add_parser("milestone3", help="Run Milestone 3 Hybrid Graded-Optic (Lappalainen 2024) + Bilateral Spiking MB benchmarks.")
    sub.add_parser("milestone35", help="Run Milestone 3.5 rigor suite: reload audit, N=64 stats, UCI digits, silhouettes & shuffled connectome.")
    sub.add_parser("milestone4", help="Run Milestone 4: Unseen UCI handwritten digits, warped silhouettes, LC/LPLC & shuffled controls.")
    sub.add_parser("milestone5", help="Run Milestone 5: Downstream Central-Brain circuit, FlySpeak human-to-fly protocol & Multimodal Choice Game.")
    sub.add_parser("plot", help="Render scientific summary figures from benchmark JSON outputs.")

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
    elif args.command == "milestone2":
        res = run_milestone2()
        out_fig = plot_milestone2_summary(RESULTS_DIR / "milestone2_results.json")
        print(f"Generated Milestone 2 figure: {out_fig}")
        print("Bilateral validation passed:", res["bilateral_validation_passed"])
    elif args.command == "milestone3":
        res = run_milestone3()
        out_fig = plot_milestone3_summary(RESULTS_DIR / "milestone3_results.json")
        print(f"Generated Milestone 3 figure: {out_fig}")
        print("Graded optic validation passed:", res["graded_optic_validation_passed"])
    elif args.command == "milestone35":
        res = run_milestone35()
        out_fig = plot_milestone35_summary(RESULTS_DIR / "milestone35_results.json")
        print(f"Generated Milestone 3.5 figure: {out_fig}")
        print("Milestone 3.5 completed in:", res["wall_time_s"], "s")
    elif args.command == "milestone4":
        res = run_milestone4()
        out_fig = plot_milestone4_summary(RESULTS_DIR / "milestone4_results.json")
        print(f"Generated Milestone 4 figure: {out_fig}")
        print("Milestone 4 completed in:", res["wall_time_s"], "s")
    elif args.command == "milestone5":
        res = run_milestone5()
        out_fig = plot_milestone5_summary(RESULTS_DIR / "milestone5_results.json")
        print(f"Generated Milestone 5 figure: {out_fig}")
        print("Milestone 5 completed in:", res["wall_time_s"], "s")
    elif args.command == "plot":
        if (RESULTS_DIR / "benchmark_results.json").exists():
            out_fig = plot_benchmark_summary(RESULTS_DIR / "benchmark_results.json")
            print(f"Generated benchmark figure: {out_fig}")
        if (RESULTS_DIR / "milestone2_results.json").exists():
            out_fig2 = plot_milestone2_summary(RESULTS_DIR / "milestone2_results.json")
            print(f"Generated Milestone 2 figure: {out_fig2}")
        if (RESULTS_DIR / "milestone3_results.json").exists():
            out_fig3 = plot_milestone3_summary(RESULTS_DIR / "milestone3_results.json")
            print(f"Generated Milestone 3 figure: {out_fig3}")
        if (RESULTS_DIR / "milestone35_results.json").exists():
            out_fig35 = plot_milestone35_summary(RESULTS_DIR / "milestone35_results.json")
            print(f"Generated Milestone 3.5 figure: {out_fig35}")
        if (RESULTS_DIR / "milestone4_results.json").exists():
            out_fig4 = plot_milestone4_summary(RESULTS_DIR / "milestone4_results.json")
            print(f"Generated Milestone 4 figure: {out_fig4}")
        if (RESULTS_DIR / "milestone5_results.json").exists():
            out_fig5 = plot_milestone5_summary(RESULTS_DIR / "milestone5_results.json")
            print(f"Generated Milestone 5 figure: {out_fig5}")


if __name__ == "__main__":
    main()
