"""Scientific visualization generator for Digital Drosophila experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def plot_benchmark_summary(
    benchmark_json: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Render a 4-panel scientific summary figure from real measured benchmark_results.json."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(benchmark_json).read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    fig.suptitle(
        "Project Digital Drosophila — Real FlyWire v783 Visual-MB Biological Learning Results",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Experiment C learning curve (Valence Index across conditioning trials)
    ax = axes[0, 0]
    hist = data["experiment_c_associative_learning"]["training_history"]
    ctrl = data["experiment_c_associative_learning"]["control_history"]
    rew_t = [r["trial"] for r in hist if r["stimulus_label"] == "top_bright"]
    rew_v = [r["pre_feedback_valence_index"] for r in hist if r["stimulus_label"] == "top_bright"]
    pun_t = [r["trial"] for r in hist if r["stimulus_label"] == "bottom_bright"]
    pun_v = [r["pre_feedback_valence_index"] for r in hist if r["stimulus_label"] == "bottom_bright"]
    c_rew_v = [r["pre_feedback_valence_index"] for r in ctrl if r["stimulus_label"] == "top_bright"]
    c_pun_v = [r["pre_feedback_valence_index"] for r in ctrl if r["stimulus_label"] == "bottom_bright"]

    ax.plot(rew_t, rew_v, "o-", color="#1b9e77", lw=2.2, label="Rewarded (PAM) pattern")
    ax.plot(pun_t, pun_v, "s-", color="#d95f02", lw=2.2, label="Punished (PPL1) pattern")
    ax.plot(rew_t, c_rew_v, "--", color="#1b9e77", alpha=0.45, label="No-DA control (top)")
    ax.plot(pun_t, c_pun_v, "--", color="#d95f02", alpha=0.45, label="No-DA control (bottom)")
    ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax.set_title("Exp C: Dopamine-Gated Associative Conditioning")
    ax.set_xlabel("Conditioning Trial")
    ax.set_ylabel("MBON Biological Valence Index V")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    # Panel 2: Before vs After vs Control vs Persistent Restart vs Noisy Generalization
    ax = axes[0, 1]
    exp_c = data["experiment_c_associative_learning"]
    exp_d = data["experiment_d_persistent_memory"]
    exp_g = data["experiment_g_generalization"]
    labels = [
        "Trained\nBefore",
        "Trained\nAfter",
        "No-DA\nControl",
        "Restart\nReloaded",
        "Unseen\nNoisy",
    ]
    gaps = [
        exp_c["trained_valence_gap_before"],
        exp_c["trained_valence_gap_after"],
        exp_c["control_valence_gap_after"],
        exp_d["restored_valence_gap"],
        exp_g["noisy_valence_gap"],
    ]
    colors = ["#8da0cb", "#1b9e77", "#999999", "#66a61e", "#e7298a"]
    bars = ax.bar(labels, gaps, color=colors, edgecolor="#222222", linewidth=0.8)
    ax.axhline(0.0, color="#333333", lw=0.9)
    for bar, val in zip(bars, gaps):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + (0.015 if val >= 0 else -0.018),
            f"{val:+.3f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_ylim(min(gaps) - 0.09, max(gaps) + 0.09)
    ax.set_title("Exp C/D/G: Valence Separation Gap (V_rewarded - V_punished)")
    ax.set_ylabel("MBON Valence Gap ΔV")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Experiment A & B Visual KC Sparsity + Same vs Diff Cosine Similarity
    ax = axes[1, 0]
    exp_b = data["experiment_b_image_matching"]
    match_labels = ["Same Image\n(Repeat Trials)", "Different Images\n(Distinct Patterns)"]
    match_vals = [
        exp_b["mean_same_image_kc_cosine"],
        exp_b["mean_diff_image_kc_cosine"],
    ]
    bars2 = ax.bar(match_labels, match_vals, color=["#386cb0", "#fdc086"], edgecolor="#222222", width=0.5)
    for bar, val in zip(bars2, match_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0, 1.12)
    ax.set_title("Exp B: Real Visual Kenyon Cell Population Cosine Similarity")
    ax.set_ylabel("Cosine Similarity (282 Visual KCs)")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Experiment E Closed-Loop Pattern Choice Game cumulative accuracy
    ax = axes[1, 1]
    rounds = data["experiment_e_pattern_choice_game"]["rounds"]
    r_nums = [r["round_num"] for r in rounds]
    cum_acc = np.cumsum([1 if r["correct"] else 0 for r in rounds]) / np.arange(1, len(rounds) + 1)
    # 4-round rolling accuracy
    corr_arr = np.array([1.0 if r["correct"] else 0.0 for r in rounds])
    rolling = [float(np.mean(corr_arr[max(0, i - 3): i + 1])) for i in range(len(corr_arr))]

    ax.plot(r_nums, cum_acc * 100, "o-", color="#7570b3", lw=2.0, label="Cumulative Accuracy (%)")
    ax.plot(r_nums, np.array(rolling) * 100, "s--", color="#e6ab02", lw=1.8, label="4-Round Rolling Accuracy (%)")
    ax.axhline(50.0, color="#888888", lw=1.0, ls=":", label="Chance (50%)")
    ax.set_ylim(0, 108)
    ax.set_title("Exp E: Closed-Loop Visual Choice Game (Real PAM/PPL1 Feedback)")
    ax.set_xlabel("Game Round")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "digital_drosophila_benchmarks.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_milestone2_summary(
    milestone2_json: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Render a 4-panel Milestone 2 figure for bilateral Optic-MB, 4-class recognition, and reversal learning."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(milestone2_json).read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
    n_neu = data["bilateral_connectome_summary"]["n_neurons"]
    n_edg = data["bilateral_connectome_summary"]["n_edges"]
    fig.suptitle(
        f"Project Digital Drosophila — Milestone 2: Bilateral 2-Hop Optic-MB ({n_neu:,} Real FlyWire v783 Neurons, {n_edg:,} Edges)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: 4-Class Biological Visual Classification Accuracy (Before / After / No-DA Control / Noisy / Reloaded)
    ax = axes[0, 0]
    exp_h = data["experiment_h_multiclass_classification"]
    labels = ["Naive\nBefore", "Trained\n(4-Comp DA)", "No-DA\nControl", "Unseen\nNoisy", "Restart\nReloaded"]
    accs = [
        exp_h["before_training"]["accuracy"] * 100.0,
        exp_h["after_training"]["accuracy"] * 100.0,
        exp_h["no_dopamine_control"]["accuracy"] * 100.0,
        exp_h["unseen_noisy_test"]["accuracy"] * 100.0,
        exp_h["reloaded_checkpoint_test"]["accuracy"] * 100.0,
    ]
    colors = ["#8da0cb", "#1b9e77", "#999999", "#e7298a", "#66a61e"]
    bars = ax.bar(labels, accs, color=colors, edgecolor="#222222", linewidth=0.8)
    ax.axhline(25.0, color="#555555", lw=1.0, ls=":", label="4-Class Chance (25%)")
    for bar, val in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_ylim(0, 114)
    ax.set_title("Exp H: 4-Class Biological Visual Recognition (4 Real MB Compartments)")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: 4x4 Confusion Matrix After Training
    ax = axes[0, 1]
    cm = np.asarray(exp_h["after_training"]["confusion_matrix"], dtype=float)
    cls_names = [c.replace("_bright", "") for c in exp_h["after_training"]["classes"]]
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1.0, float(cm.max())))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > cm.max() * 0.55 else "#111111",
                fontsize=11,
                fontweight="bold",
            )
    ax.set_xticks(range(len(cls_names)))
    ax.set_yticks(range(len(cls_names)))
    ax.set_xticklabels(cls_names)
    ax.set_yticklabels(cls_names)
    ax.set_xlabel("Biological MB Compartment Predicted Class")
    ax.set_ylabel("True Presented Visual Pattern")
    ax.set_title("Exp H: Post-Training 4-Class Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 3: Experiment C2 Reversal Learning (Baseline -> Acquisition -> Reversal)
    ax = axes[1, 0]
    rev = data["experiment_c2_reversal_learning"]
    acq_h = rev["acquisition_history"]
    rev_h = rev["reversal_history"]
    pat_a = rev["pattern_a"]
    pat_b = rev["pattern_b"]

    a_vals = [r["pre_feedback_valence_index"] for r in acq_h if r["stimulus_label"] == pat_a] + [
        r["pre_feedback_valence_index"] for r in rev_h if r["stimulus_label"] == pat_a
    ]
    b_vals = [r["pre_feedback_valence_index"] for r in acq_h if r["stimulus_label"] == pat_b] + [
        r["pre_feedback_valence_index"] for r in rev_h if r["stimulus_label"] == pat_b
    ]
    n_acq = len([r for r in acq_h if r["stimulus_label"] == pat_a])
    xs = list(range(1, len(a_vals) + 1))

    ax.plot(xs, a_vals, "o-", color="#1b9e77", lw=2.2, label=f"Pattern A ({pat_a})")
    ax.plot(xs, b_vals, "s-", color="#d95f02", lw=2.2, label=f"Pattern B ({pat_b})")
    ax.axvline(n_acq + 0.5, color="#b2182b", lw=1.6, ls="--", label="Contingency Reversal")
    ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax.set_title("Exp C2: Biological Reversal Learning (PAM/PPL1 Flip)")
    ax.set_xlabel("Conditioning Trial (Phase 1: A+ / B-  |  Phase 2: A- / B+)")
    ax.set_ylabel("Bilateral MBON Valence Index V")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    # Panel 4: Real 4-Layer Multi-Hop Biological Signal Propagation (Optic -> VPN -> Visual KC -> MBON)
    ax = axes[1, 1]
    mh = data["multihop_optic_propagation"]
    layer_names = ["Layer 1:\nOptic Lobe\n(Stimulated)", "Layer 2:\nVisual Proj.\n(1-Hop)", "Layer 3:\nVisual KCs\n(2-Hop)", "Layer 4:\nMBONs\n(3-Hop)"]
    layer_spikes = [
        mh["layer1_optic_lobe_spikes"],
        mh["layer2_vpn_spikes"],
        mh["layer3_visual_kc_spikes"],
        mh["layer4_mbon_spikes"],
    ]
    l_colors = ["#386cb0", "#7fc97f", "#beaed4", "#f0027f"]
    bars4 = ax.bar(layer_names, layer_spikes, color=l_colors, edgecolor="#222222", linewidth=0.8)
    ax.set_yscale("log")
    for bar, val in zip(bars4, layer_spikes):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(1.0, val) * 1.18,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(1, max(layer_spikes) * 3.5)
    ax.set_title("M2.2: Real 4-Layer Optic->VPN->KC->MBON Spike Propagation")
    ax.set_ylabel("Total Real Spikes in 250 ms (Log Scale)")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "milestone2_bilateral_multiclass.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_milestone3_summary(
    milestone3_json: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Render a 4-panel Milestone 3 figure for the Hybrid Graded-Optic + Bilateral Spiking MB architecture."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(milestone3_json).read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
    n_opt = data["graded_optic_summary"]["n_neurons"]
    n_tot = data["combined_unique_neurons"]
    fig.suptitle(
        f"Project Digital Drosophila — Milestone 3: Hybrid Graded Optic ({n_opt:,}) + Spiking Bilateral MB ({n_tot:,} Unique FlyWire v783 Neurons)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Head-to-Head Ablation (Spiking Optic vs Graded Optic across 8 visual patterns)
    ax = axes[0, 0]
    abl = data["spiking_vs_graded_ablation"]
    x = np.arange(3)
    w = 0.34
    sp_vals = [
        abl["spiking_optic"]["same_cosine"],
        abl["spiking_optic"]["diff_cosine"],
        abl["spiking_optic"]["separation_margin"],
    ]
    gr_vals = [
        abl["graded_optic"]["same_cosine"],
        abl["graded_optic"]["diff_cosine"],
        abl["graded_optic"]["separation_margin"],
    ]
    b1 = ax.bar(x - w / 2, sp_vals, width=w, color="#8da0cb", edgecolor="#222222", label="Spiking Optic (M2)")
    b2 = ax.bar(x + w / 2, gr_vals, width=w, color="#1b9e77", edgecolor="#222222", label="Graded Optic (Lappalainen 2024)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Same-Image\nCosine", "Diff-Image\nCosine (Lower=Better)", "Separation Margin\n(Higher=Better)"])
    ax.set_ylim(0, 1.15)
    ax.set_title("M3.2: Visual KC Representation Quality (8 Visual Patterns)")
    ax.set_ylabel("Visual KC Cosine Similarity / Margin")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Experiment H2 — 4-Class Graded-Optic Biological Recognition + Strict Zero-Drift Control
    ax = axes[0, 1]
    h2 = data["experiment_h2_graded_4class"]
    labels = ["Naive\nBefore", "Trained\n(Graded+DA)", "Strict No-DA\nControl", "Unseen\nNoisy", "Restart\nReloaded"]
    accs = [
        h2["before_training"]["accuracy"] * 100.0,
        h2["after_training"]["accuracy"] * 100.0,
        h2["no_dopamine_control"]["accuracy"] * 100.0,
        h2["unseen_noisy_test"]["accuracy"] * 100.0,
        h2["reloaded_checkpoint_test"]["accuracy"] * 100.0,
    ]
    colors = ["#8da0cb", "#1b9e77", "#999999", "#e7298a", "#66a61e"]
    bars = ax.bar(labels, accs, color=colors, edgecolor="#222222", linewidth=0.8)
    ax.axhline(25.0, color="#555555", lw=1.0, ls=":", label="4-Class Chance (25%)")
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_title("Exp H2: 4-Class Biological Recognition via Graded Optic Lobe")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Experiment H2 4x4 Confusion Matrix
    ax = axes[1, 0]
    cm = np.asarray(h2["after_training"]["confusion_matrix"], dtype=float)
    cls_names = [c.replace("_bright", "") for c in h2["after_training"]["classes"]]
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=max(1.0, float(cm.max())))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > cm.max() * 0.55 else "#111111",
                fontsize=11,
                fontweight="bold",
            )
    ax.set_xticks(range(len(cls_names)))
    ax.set_yticks(range(len(cls_names)))
    ax.set_xticklabels(cls_names)
    ax.set_yticklabels(cls_names)
    ax.set_xlabel("Biological MB Compartment Predicted Class")
    ax.set_ylabel("True Presented Visual Pattern")
    ax.set_title("Exp H2: Post-Training 4-Class Confusion Matrix (Graded Optic)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 4: Experiment F2 — Spatial Rule Learning & Unseen Exemplar Transfer (Graded Optic)
    ax = axes[1, 1]
    f2 = data["experiment_f2_graded_rule_transfer"]
    f_labels = ["Unseen Rule Gap\nBefore Training", "Unseen Rule Gap\nAfter Training"]
    f_vals = [f2["unseen_rule_gap_before"], f2["unseen_rule_gap_after"]]
    f_cols = ["#8da0cb", "#1b9e77" if f_vals[1] > 0 else "#d95f02"]
    bars4 = ax.bar(f_labels, f_vals, color=f_cols, edgecolor="#222222", width=0.48)
    ax.axhline(0.0, color="#333333", lw=1.0)
    for bar, val in zip(bars4, f_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + (0.03 if val >= 0 else -0.04),
            f"{val:+.3f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
        )
    lo = min(f_vals + [0.0]) - 0.20
    hi = max(f_vals + [0.0]) + 0.22
    ax.set_ylim(lo, hi)
    ax.set_title(f"Exp F2: Unseen Spatial Rule Transfer (Gain = {f2['rule_transfer_gain']:+.3f})")
    ax.set_ylabel("MBON Valence Gap on Held-Out Exemplars")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "milestone3_graded_optic_hybrid.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_milestone35_summary(
    results_json_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Render 4-panel Milestone 3.5 figure (Reload Stability, High-N vs Controls, Real-World Stress Tests, Shuffled Connectome)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(results_json_path).read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    fig.suptitle(
        "Project Digital Drosophila — Milestone 3.5: Reload Stability, Large-N Controls, Real-World Stress Tests & Shuffled Connectome",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Checkpoint Reload Stability Across 5 Fresh RNG Seeds (N=80 per window)
    ax = axes[0, 0]
    ws = data["m35_1_checkpoint_reload_audit"]["window_sweep"]
    w_keys = ["single_160ms", "single_320ms", "fixation_2x250ms"]
    w_labels = ["Single\n160 ms", "Single\n320 ms", "Fixation\n2×250 ms (500 ms)"]
    w_means = [ws[k]["mean_accuracy"] * 100.0 for k in w_keys]
    w_stds = [ws[k]["std_accuracy"] * 100.0 for k in w_keys]
    w_cols = ["#8da0cb", "#66c2a5", "#1b9e77"]
    bars = ax.bar(w_labels, w_means, yerr=w_stds, capsize=6, color=w_cols, edgecolor="#222222", linewidth=0.8)
    ax.axhline(85.0, color="#1b9e77", lw=1.0, ls="--", label="85% Stability Target")
    ax.axhline(25.0, color="#555555", lw=1.0, ls=":", label="4-Class Chance (25%)")
    for bar, m, s in zip(bars, w_means, w_stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 2.5, f"{m:.1f}% ± {s:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_title("M3.5.1: Checkpoint Reload Stability (5 Fresh RNG Seeds, N=80)")
    ax.set_ylabel("Reloaded Classification Accuracy (%)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: High-N (N=64) Real FlyWire vs. Strict No-DA & Degree-Preserving Shuffled Connectome
    ax = axes[0, 1]
    h2n = data["m35_2a_high_n_exp_h2"]
    shuf = data["m35_3_shuffled_connectome_control"]
    c_labels = ["Naive\nBefore", "Real FlyWire\n(Graded+DA)", "Strict No-DA\nControl", "Shuffled\nConnectome", "Unseen\nNoisy"]
    c_accs = [
        h2n["naive_before"]["accuracy"] * 100.0,
        h2n["trained_graded_da"]["accuracy"] * 100.0,
        h2n["strict_no_da_control"]["accuracy"] * 100.0,
        shuf["shuffled_exp_h2_after"]["accuracy"] * 100.0,
        h2n["unseen_noisy_sigma018"]["accuracy"] * 100.0,
    ]
    c_cis = [
        h2n["naive_before"]["wilson_95_ci"],
        h2n["trained_graded_da"]["wilson_95_ci"],
        h2n["strict_no_da_control"]["wilson_95_ci"],
        shuf["shuffled_exp_h2_after"]["wilson_95_ci"],
        h2n["unseen_noisy_sigma018"]["wilson_95_ci"],
    ]
    yerr_lo = [max(0.0, a - ci[0] * 100.0) for a, ci in zip(c_accs, c_cis)]
    yerr_hi = [max(0.0, ci[1] * 100.0 - a) for a, ci in zip(c_accs, c_cis)]
    c_cols = ["#8da0cb", "#1b9e77", "#999999", "#d95f02", "#e7298a"]
    bars2 = ax.bar(c_labels, c_accs, yerr=[yerr_lo, yerr_hi], capsize=4, color=c_cols, edgecolor="#222222", linewidth=0.8)
    ax.axhline(25.0, color="#555555", lw=1.0, ls=":", label="4-Class Chance (25%)")
    for bar, a, hi in zip(bars2, c_accs, yerr_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, a + hi + 2.0, f"{a:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_title("M3.5.2A & M3.5.3: High-N (N=64, 95% Wilson CI) Controls")
    ax.set_ylabel("4-Class Accuracy (%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Real-World UCI Handwritten Digits (0, 1, 4, 7; N=64 Unseen Writers)
    ax = axes[1, 0]
    dig = data["m35_2b_uci_handwritten_digits"]
    d_labels = ["Naive\nUnseen Digits", "Trained FlyWire\n(Unseen Digits)", "Strict No-DA\n(Unseen Digits)"]
    d_accs = [
        dig["naive_before"]["accuracy"] * 100.0,
        dig["trained_graded_da"]["accuracy"] * 100.0,
        dig["strict_no_da_control"]["accuracy"] * 100.0,
    ]
    d_cis = [
        dig["naive_before"]["wilson_95_ci"],
        dig["trained_graded_da"]["wilson_95_ci"],
        dig["strict_no_da_control"]["wilson_95_ci"],
    ]
    dy_lo = [max(0.0, a - ci[0] * 100.0) for a, ci in zip(d_accs, d_cis)]
    dy_hi = [max(0.0, ci[1] * 100.0 - a) for a, ci in zip(d_accs, d_cis)]
    bars3 = ax.bar(d_labels, d_accs, yerr=[dy_lo, dy_hi], capsize=5, color=["#8da0cb", "#1b9e77", "#999999"], edgecolor="#222222", width=0.52)
    ax.axhline(25.0, color="#555555", lw=1.0, ls=":", label="4-Class Chance (25%)")
    for bar, a, hi in zip(bars3, d_accs, dy_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, a + hi + 2.0, f"{a:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_title("M3.5.2B: Real UCI Handwritten Digits (0,1,4,7; N=64 Unseen)")
    ax.set_ylabel("Unseen Test Accuracy (%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Shifted & Rotated Silhouettes Saturation Curve (+, O, /, =)
    ax = axes[1, 1]
    tiers = data["m35_2c_shifted_rotated_silhouettes"]["tiers"]
    t_keys = ["canonical_0px_0deg", "mild_1px_8deg", "strong_2px_15deg"]
    t_labels = ["Canonical\n(0 px, 0°)", "Mild Warp\n(±1 px, ±8°)", "Strong Warp\n(±2 px, ±15°)"]
    t_accs = [tiers[k]["accuracy"] * 100.0 for k in t_keys]
    t_cis = [tiers[k]["wilson_95_ci"] for k in t_keys]
    ty_lo = [max(0.0, a - ci[0] * 100.0) for a, ci in zip(t_accs, t_cis)]
    ty_hi = [max(0.0, ci[1] * 100.0 - a) for a, ci in zip(t_accs, t_cis)]
    bars4 = ax.bar(t_labels, t_accs, yerr=[ty_lo, ty_hi], capsize=5, color=["#1b9e77", "#7570b3", "#d95f02"], edgecolor="#222222", width=0.52)
    ax.axhline(25.0, color="#555555", lw=1.0, ls=":", label="4-Class Chance (25%)")
    for bar, a, hi in zip(bars4, t_accs, ty_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, a + hi + 2.0, f"{a:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_title("M3.5.2C: Shift & Rotation Saturation Curve (+, O, /, =)")
    ax.set_ylabel("Unseen Classification Accuracy (%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "milestone35_rigor_controls.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_milestone4_summary(
    results_json_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Render 4-panel Milestone 4 figure (Causal Ablation, Unseen UCI Digits, Warped Silhouettes, Confusion Matrix)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(results_json_path).read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=160)
    fig.suptitle(
        "Project Digital Drosophila — Milestone 4: Unseen Human Handwritten Digits (0, 1, 4, 7) & Shift/Rotation Invariance",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    m41 = data["m4_1_plasticity_only_uci_digits"]
    m42 = data["m4_2_visual_and_silhouettes"]
    m43 = data["m4_3_uci_digits_real_flywire"]
    m44 = data["m4_4_uci_digits_shuffled_control"]

    # Panel 1: Causal Ablation Ladder on Unseen UCI Handwritten Digits (N=64)
    ax = axes[0, 0]
    a_labels = [
        "M3.5 Baseline\n(1-Sided LTD)",
        "M4.1 Plasticity\n(RPE Dop1R1/R2)",
        "M4 Real FlyWire\n(+Fix/Adapt/Div)",
        "Strict No-DA\nControl",
        "Shuffled\nConnectome",
    ]
    a_accs = [
        23.4,
        m41["unseen_eval"]["accuracy"] * 100.0,
        m43["trained_real_flywire"]["accuracy"] * 100.0,
        m43["strict_no_da_control"]["accuracy"] * 100.0,
        m44["unseen_eval"]["accuracy"] * 100.0,
    ]
    a_cis = [
        [0.1475, 0.3513],
        m41["unseen_eval"]["wilson_95_ci"],
        m43["trained_real_flywire"]["wilson_95_ci"],
        m43["strict_no_da_control"]["wilson_95_ci"],
        m44["unseen_eval"]["wilson_95_ci"],
    ]
    y_lo = [max(0.0, a - ci[0] * 100.0) for a, ci in zip(a_accs, a_cis)]
    y_hi = [max(0.0, ci[1] * 100.0 - a) for a, ci in zip(a_accs, a_cis)]
    a_cols = ["#8da0cb", "#66c2a5", "#1b9e77", "#999999", "#d95f02"]
    bars = ax.bar(a_labels, a_accs, yerr=[y_lo, y_hi], capsize=4, color=a_cols, edgecolor="#222222", linewidth=0.8)
    ax.axhline(65.0, color="#1b9e77", lw=1.0, ls="--", label="M4 Exit Target (65%)")
    ax.axhline(25.0, color="#555555", lw=1.0, ls=":", label="4-Class Chance (25%)")
    for bar, a, hi in zip(bars, a_accs, y_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, a + hi + 2.0, f"{a:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_title("M4.1–M4.3: Unseen UCI Handwritten Digits (0, 1, 4, 7; N=64)")
    ax.set_ylabel("Unseen Writer Accuracy (%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Strongly Warped Silhouettes (+, O, /, = at ±2 px, ±15°; N=64)
    ax = axes[0, 1]
    s_labels = ["M3.5 Baseline\n(±2px, ±15°)", "M4 Naive\nBefore", "M4 Real FlyWire\n(Trained)", "Strict No-DA\nControl", "Shuffled\nConnectome"]
    s_accs = [
        41.7,
        m42["naive_before"]["accuracy"] * 100.0,
        m42["trained_real_flywire"]["accuracy"] * 100.0,
        m42["strict_no_da_control"]["accuracy"] * 100.0,
        m42["shuffled_connectome_control"]["accuracy"] * 100.0,
    ]
    s_cis = [
        [0.2447, 0.6117],
        m42["naive_before"]["wilson_95_ci"],
        m42["trained_real_flywire"]["wilson_95_ci"],
        m42["strict_no_da_control"]["wilson_95_ci"],
        m42["shuffled_connectome_control"]["wilson_95_ci"],
    ]
    sy_lo = [max(0.0, a - ci[0] * 100.0) for a, ci in zip(s_accs, s_cis)]
    sy_hi = [max(0.0, ci[1] * 100.0 - a) for a, ci in zip(s_accs, s_cis)]
    s_cols = ["#8da0cb", "#a6cee3", "#1b9e77", "#999999", "#d95f02"]
    bars2 = ax.bar(s_labels, s_accs, yerr=[sy_lo, sy_hi], capsize=4, color=s_cols, edgecolor="#222222", linewidth=0.8)
    ax.axhline(70.0, color="#1b9e77", lw=1.0, ls="--", label="M4 Exit Target (70%)")
    ax.axhline(25.0, color="#555555", lw=1.0, ls=":", label="4-Class Chance (25%)")
    for bar, a, hi in zip(bars2, s_accs, sy_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, a + hi + 2.0, f"{a:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_title("M4.2A: Strongly Warped Silhouettes (±2 px, ±15°; N=64)")
    ax.set_ylabel("Unseen Warped Accuracy (%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Unseen UCI Handwritten Digits 4x4 Confusion Matrix (Real FlyWire Trained)
    ax = axes[1, 0]
    cm = np.asarray(m43["trained_real_flywire"]["confusion_matrix"], dtype=float)
    d_names = [c.replace("digit_", "Digit ") for c in m43["trained_real_flywire"]["classes"]]
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=max(1.0, float(cm.max())))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > cm.max() * 0.55 else "#111111",
                fontsize=11,
                fontweight="bold",
            )
    ax.set_xticks(range(len(d_names)))
    ax.set_yticks(range(len(d_names)))
    ax.set_xticklabels(d_names)
    ax.set_yticklabels(d_names)
    ax.set_xlabel("Biological MB Compartment Predicted Digit")
    ax.set_ylabel("True Unseen Human Handwritten Digit")
    ax.set_title(f"M4.2B: Unseen UCI Digits Confusion Matrix ({m43['trained_real_flywire']['accuracy']*100:.1f}%, N=64)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 4: Visual KC Separation Ablation (M3 Baseline vs M4 Fix/Adapt/LatInh vs 22,102-Neuron LC/LPLC)
    ax = axes[1, 1]
    ka = m42["visual_kc_ablation"]
    x = np.arange(3)
    w = 0.34
    k_labels = ["M3 Baseline\n(18,650 n)", "M4 Fix+Adapt+LatInh\n(18,650 n)", "M4 + LC/LPLC/MeTu\n(22,102 n)"]
    uci_m = [ka["m3_baseline"]["uci_margin"], ka["m4_fix_adapt_lat_inh"]["uci_margin"], ka["m4_lclplc_22102"]["uci_margin"]]
    sil_m = [ka["m3_baseline"]["warped_sil_margin"], ka["m4_fix_adapt_lat_inh"]["warped_sil_margin"], ka["m4_lclplc_22102"]["warped_sil_margin"]]
    b1 = ax.bar(x - w / 2, uci_m, width=w, color="#1b9e77", edgecolor="#222222", label="UCI Digits (0,1,4,7) KC Margin")
    b2 = ax.bar(x + w / 2, sil_m, width=w, color="#7570b3", edgecolor="#222222", label="Warped Silhouettes (±2px,±15°) KC Margin")
    for bars_g in (b1, b2):
        for bar in bars_g:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:+.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(k_labels)
    ax.set_ylim(0, max(uci_m + sil_m) + 0.12)
    ax.set_title("M4.2A: Visual KC Representation Margin Ablation")
    ax.set_ylabel("Within-Class minus Between-Class KC Cosine")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "milestone4_digits_invariance.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_milestone5_summary(
    results_json_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Render 4-panel Milestone 5 figure (5-Layer Propagation, FlySpeak Recall/Zero-Shot, Reversal, Multimodal Game)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(results_json_path).read_text(encoding="utf-8"))

    exp_k = data["experiment_k_propagation"]
    exp_i = data["experiment_i_flyspeak"]
    exp_j = data["experiment_j_multimodal_game"]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.0), dpi=160)
    n_uniq = exp_k["total_unique_real_flywire_neurons"]
    fig.suptitle(
        f"Project Digital Drosophila — Milestone 5: Downstream Central Brain ({n_uniq:,} Real FlyWire Neurons), FlySpeak & Multimodal Game",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: 5-Layer Real FlyWire Spike Cascade (Text vs Multimodal)
    ax = axes[0, 0]
    stage_keys = ["ALPN", "Visual_PN", "Olfactory_KC", "Visual_KC", "MBON", "SMP", "CRE", "LAL", "LH", "FB_CX", "SIP_SLP", "DN"]
    stage_lbls = ["ALPN", "VPN", "Olf\nKC", "Vis\nKC", "MBON", "SMP", "CRE", "LAL", "LH", "FB", "SIP", "DN"]
    txt_sp = [exp_k["text_5layer_spikes"].get(k, 0) for k in stage_keys]
    mm_sp = [exp_k["multimodal_5layer_spikes"].get(k, 0) for k in stage_keys]
    x = np.arange(len(stage_keys))
    w = 0.38
    ax.bar(x - w / 2, txt_sp, width=w, color="#1f78b4", edgecolor="#222222", linewidth=0.6, label="FlySpeak Text Only")
    ax.bar(x + w / 2, mm_sp, width=w, color="#1b9e77", edgecolor="#222222", linewidth=0.6, label="Multimodal (Text + Graded Optic)")
    ax.set_xticks(x)
    ax.set_xticklabels(stage_lbls, fontsize=8.5)
    ax.set_ylabel("Recorded Real FlyWire Spikes (200 ms)")
    ax.set_title("Exp K: 5-Layer Spike Cascade (Sensory → KC → MBON → CB → DN)", fontsize=10.5, pad=8)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Exp I — FlySpeak Concept Recall, Zero-Shot Unseen Phrases & Reload vs Strict No-DA
    ax = axes[0, 1]
    i_labels = [
        "Naive\nBefore",
        "8-Word\nRecall\n(Trained)",
        "Zero-Shot\nPhrases\n(N=12)",
        "Reload\nSeed 777\n(SHA-256)",
        "No-DA\nControl\n(Words)",
        "No-DA\nControl\n(Phrases)",
    ]
    i_stats = [
        exp_i["naive_before_training"]["cb_stats"],
        exp_i["trained_vocabulary_recall"]["cb_stats"],
        exp_i["zero_shot_unseen_phrases"]["cb_stats"],
        exp_i["checkpoint_reload_fresh_seed_777"]["vocabulary_recall"],
        exp_i["strict_no_da_control"]["vocabulary_recall"]["cb_stats"],
        exp_i["strict_no_da_control"]["zero_shot_phrases"]["cb_stats"],
    ]
    i_accs = [s["accuracy"] * 100.0 for s in i_stats]
    i_lo = [max(0.0, s["accuracy"] * 100.0 - s["wilson_95_ci"][0] * 100.0) for s in i_stats]
    i_hi = [max(0.0, s["wilson_95_ci"][1] * 100.0 - s["accuracy"] * 100.0) for s in i_stats]
    i_cols = ["#a6cee3", "#1b9e77", "#238b45", "#66c2a5", "#999999", "#bdbdbd"]
    bars = ax.bar(i_labels, i_accs, yerr=[i_lo, i_hi], capsize=4, color=i_cols, edgecolor="#222222", linewidth=0.8)
    ax.axhline(50.0, color="#555555", lw=1.0, ls=":", label="Binary Chance (50%)")
    for bar, a, hi in zip(bars, i_accs, i_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, min(107.0, a + hi + 2.5), f"{a:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.tick_params(axis="x", labelsize=8.2)
    ax.set_ylabel("Downstream Central-Brain Accuracy (%)")
    p_fp = exp_i["fisher_exact_trained_vs_noda"]["zero_shot_phrases_p"]
    ax.set_title(f"Exp I: FlySpeak Central-Brain Decoding (Zero-Shot Fisher p={p_fp:.4f})", fontsize=10.5, pad=8)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Selective Semantic Reversal ("berry" Positive -> Negative) + Preserved Concepts
    ax = axes[1, 0]
    rev = exp_i["selective_semantic_reversal"]
    r_words = ["berry\n(REVERSED)", "honey\n(Preserved +)", "safe\n(Preserved +)", "fire\n(Preserved -)", "poison\n(Preserved -)"]
    pre_map = {it["text"]: it["mean_cb_valence"] for it in exp_i["trained_vocabulary_recall"]["per_item"]}
    pre_vals = [
        rev["pre_berry_cb_v"],
        rev["pre_honey_cb_v"],
        pre_map.get("safe", 0.0),
        rev["pre_fire_cb_v"],
        pre_map.get("poison", 0.0),
    ]
    post_vals = [
        rev["post_berry_cb_v"],
        rev["preserved_honey_cb_v"],
        rev["preserved_safe_cb_v"],
        rev["preserved_fire_cb_v"],
        rev["preserved_poison_cb_v"],
    ]
    rx = np.arange(len(r_words))
    rw = 0.35
    ax.bar(rx - rw / 2, pre_vals, width=rw, color="#7570b3", edgecolor="#222222", linewidth=0.7, label="Before Selective Reversal")
    ax.bar(rx + rw / 2, post_vals, width=rw, color="#d95f02", edgecolor="#222222", linewidth=0.7, label="After Flipping 'berry' (PPL1 + Dop1R2)")
    ax.axhline(0.0, color="#222222", lw=1.0)
    for idx_r, (v1, v2) in enumerate(zip(pre_vals, post_vals)):
        ax.text(idx_r - rw / 2, v1 + (0.025 if v1 >= 0 else -0.03), f"{v1:+.2f}", ha="center", va="bottom" if v1 >= 0 else "top", fontsize=8.0, fontweight="bold")
        ax.text(idx_r + rw / 2, v2 + (0.025 if v2 >= 0 else -0.03), f"{v2:+.2f}", ha="center", va="bottom" if v2 >= 0 else "top", fontsize=8.0, fontweight="bold")
    lim_v = max(0.65, max(abs(v) for v in pre_vals + post_vals) + 0.18)
    ax.set_ylim(-0.75, lim_v)
    ax.set_xticks(rx)
    ax.set_xticklabels(r_words, fontsize=8.5)
    ax.set_ylabel("Downstream Central-Brain Valence Index")
    ax.set_title("Exp I.6: Selective Semantic Reversal ('berry' Δ = -0.813)", fontsize=10.5, pad=8)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Exp J — Closed-Loop Multimodal Contextual Choice Game + Mid-Game Rule Flip
    ax = axes[1, 1]
    t_blocks = exp_j["trained_multimodal_game"]["blocks_5round"]
    n_blocks = exp_j["strict_no_da_control"]["blocks_5round"]
    bx = np.arange(len(t_blocks))
    b_lbls = [b["block"] for b in t_blocks]
    t_acc = [b["accuracy"] * 100.0 for b in t_blocks]
    n_acc = [b["accuracy"] * 100.0 for b in n_blocks]
    ax.plot(bx, t_acc, marker="o", lw=2.3, color="#1b9e77", label=f"Trained FlyWire ({exp_j['trained_multimodal_game']['overall']['accuracy']*100:.1f}% overall)")
    ax.plot(bx, n_acc, marker="s", lw=1.8, ls="--", color="#888888", label=f"Strict No-DA ({exp_j['strict_no_da_control']['overall']['accuracy']*100:.1f}% overall)")
    ax.axvline(3.5, color="#d95f02", lw=1.6, ls="-.", label="Mid-Game Rule Flip (Round 20)")
    ax.axhline(50.0, color="#555555", lw=1.0, ls=":", label="2AFC Chance (50%)")
    for xi, yi in zip(bx, t_acc):
        offset_y = 4.5 if yi < 96 else 3.5
        ax.text(xi, min(105.0, yi + offset_y), f"{yi:.0f}%", ha="center", va="bottom", fontsize=8.2, color="#1b9e77", fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(b_lbls, fontsize=8.5)
    ax.set_ylim(-5, 118)
    ax.set_xlabel("Closed-Loop Game Block (5 Rounds / Block)")
    ax.set_ylabel("Choice Accuracy (%)")
    ax.set_title(
        f"Exp J: Multimodal Choice Game (Post-Acq {exp_j['post_acquisition_skill_trained']['accuracy']*100:.1f}%, Fisher p={exp_j['fisher_exact_post_acquisition_p']:.4f})",
        fontsize=10.5,
        pad=8,
    )
    ax.legend(fontsize=8.2, loc="lower right", framealpha=0.92)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.4, h_pad=2.2)
    out_path = output_dir / "milestone5_central_brain_flyspeak.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path





