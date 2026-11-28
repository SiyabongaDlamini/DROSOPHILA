"""Milestone 2 Experimental Suite: Bilateral 2-Hop Optic-MB Expansion, 4-Class Biological
Classification, and Biological Reversal Learning on Real FlyWire v783 Data.

Executes and measures:
1. Bilateral 2-Hop Optic-to-Mushroom Body Extraction & Validation (~8,000 real neurons)
2. Multi-Hop Real Biological Signal Propagation (Optic Lobe -> VPN -> Visual KC -> MBON)
3. Anatomical Discovery of 4 Non-Overlapping Real FlyWire MB Compartments
4. Experiment H: 4-Class Biological Visual Pattern Recognition (+ No-Dopamine Control,
   Unseen Noisy Test, and Persistent Memory Checkpoint Reload)
5. Experiment C2: Biological Reversal Learning (Acquisition -> Contingency Flip -> Reversal)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.connectome.compartments import discover_mb_compartments
from digital_drosophila.connectome.loader import extract_bilateral_optic_mb_circuit
from digital_drosophila.connectome.validator import (
    save_validation_report,
    validate_connectome_graph,
)
from digital_drosophila.experiments.reversal_learning import run_reversal_learning_experiment
from digital_drosophila.learning.multiclass_trainer import (
    calibrate_compartment_baselines,
    evaluate_multiclass_visual,
    train_multiclass_visual,
)
from digital_drosophila.memory.persistence import load_biological_state, save_biological_state
from digital_drosophila.output_decoding.multiclass_decoder import MultiCompartmentMBONDecoder
from digital_drosophila.reinforcement.compartmental_dopamine import (
    CompartmentalReinforcementController,
)
from digital_drosophila.sensory_encoding.visual_encoder import (
    RetinotopicVisualEncoder,
    make_benchmark_patterns,
)
from digital_drosophila.simulation.sparse_engine import SparseLIFEngine

LOGS_DIR = Path(__file__).resolve().parent / "logs"


def test_multihop_optic_propagation(graph, pattern: np.ndarray) -> dict[str, Any]:
    """Stimulate ONLY 2-hop upstream Optic Lobe neurons and verify biological signal reaches VPNs, KCs, and MBONs."""
    optic_encoder = RetinotopicVisualEncoder(graph, pathway="optic", max_rate_hz=140.0)
    engine = SparseLIFEngine(
        graph=graph,
        lif_params=LIFNeuronParameters(),
        plasticity_params=DopaminePlasticityParameters(enabled=False),
        seed=7,
    )
    enc = optic_encoder.encode(pattern, label="optic_probe")
    res = engine.run(duration_ms=250.0, poisson_rates_hz=enc.poisson_rate_map, enable_plasticity=False)

    p = graph.populations
    optic_spikes = int(np.sum(res.spike_counts[p.optic_inputs])) if p.optic_inputs is not None else 0
    vpn_spikes = int(np.sum(res.spike_counts[p.visual_inputs]))
    vpn_active = int(np.sum(res.spike_counts[p.visual_inputs] > 0))
    vis_kc_spikes = int(np.sum(res.spike_counts[p.visual_kcs]))
    vis_kc_active = int(np.sum(res.spike_counts[p.visual_kcs] > 0))
    all_kc_spikes = int(np.sum(res.spike_counts[p.all_kcs]))
    mbon_spikes = int(np.sum(res.spike_counts[p.mbons]))

    return {
        "stimulated_optic_channels": len(enc.poisson_rate_map),
        "layer1_optic_lobe_spikes": optic_spikes,
        "layer2_vpn_spikes": vpn_spikes,
        "layer2_vpn_active_neurons": vpn_active,
        "layer3_visual_kc_spikes": vis_kc_spikes,
        "layer3_visual_kc_active_neurons": vis_kc_active,
        "layer3_all_kc_spikes": all_kc_spikes,
        "layer4_mbon_spikes": mbon_spikes,
        "apl_spikes": res.apl_spike_count,
        "multihop_propagation_confirmed": bool(
            optic_spikes > 0 and vpn_spikes > 0 and vis_kc_spikes > 0 and mbon_spikes > 0
        ),
    }


def run_milestone2(save_dir: Path = LOGS_DIR) -> dict[str, Any]:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=== M2.1 Extracting & Validating Bilateral 2-Hop Optic-to-MB FlyWire v783 Circuit ===")
    t0 = time.perf_counter()
    graph = extract_bilateral_optic_mb_circuit(
        min_input_synapses=3,
        min_optic_synapses=10,
        include_olfactory_pns=True,
        use_cache=True,
    )
    validation = validate_connectome_graph(graph)
    save_validation_report(
        validation,
        Path(__file__).resolve().parent.parent / "data" / "processed" / "bilateral_optic_mb_validation.json",
    )
    print(
        f"  Loaded {graph.n_neurons:,} real neurons ({len(graph.populations.optic_inputs):,} optic, "
        f"{len(graph.populations.visual_inputs):,} VPN/vis, {len(graph.populations.all_kcs):,} KCs, "
        f"{len(graph.populations.apl)} APLs, {len(graph.populations.mbons)} MBONs, "
        f"{len(graph.populations.all_dans)} DANs), {graph.n_edges:,} edges ({graph.total_synapses:,} synapses) "
        f"in {time.perf_counter() - t0:.2f}s | validation_passed={validation['passed']}"
    )

    patterns = make_benchmark_patterns(size=16)

    print("=== M2.2 Testing Real 4-Layer Biological Propagation (Optic Lobe -> VPN -> Visual KC -> MBON) ===")
    multihop = test_multihop_optic_propagation(graph, patterns["top_bright"])
    print(
        f"  Optic={multihop['layer1_optic_lobe_spikes']:,} sp -> "
        f"VPN={multihop['layer2_vpn_spikes']:,} sp ({multihop['layer2_vpn_active_neurons']} active) -> "
        f"VisKC={multihop['layer3_visual_kc_spikes']:,} sp ({multihop['layer3_visual_kc_active_neurons']} active) -> "
        f"MBON={multihop['layer4_mbon_spikes']:,} sp | confirmed={multihop['multihop_propagation_confirmed']}"
    )

    print("=== M2.3 Discovering Real Visually-Active Anatomically Orthogonal MB Memory Compartments ===")
    # 4 non-overlapping spatial visual quadrants (zero pixel overlap -> crisp sparse KC separation)
    q_tl = np.zeros((16, 16), dtype=np.float64); q_tl[:8, :8] = 1.0
    q_tr = np.zeros((16, 16), dtype=np.float64); q_tr[:8, 8:] = 1.0
    q_bl = np.zeros((16, 16), dtype=np.float64); q_bl[8:, :8] = 1.0
    q_br = np.zeros((16, 16), dtype=np.float64); q_br[8:, 8:] = 1.0
    four_classes = {
        "quad_TL": q_tl,
        "quad_TR": q_tr,
        "quad_BL": q_bl,
        "quad_BR": q_br,
    }
    lif_mc = LIFNeuronParameters(mbon_tonic_drive_mv=6.4)
    pl_mc = DopaminePlasticityParameters(enabled=True, eta_ltd=0.16, dopamine_threshold=0.35)
    encoder = RetinotopicVisualEncoder(
        graph,
        pathway="visual",
        max_rate_hz=145.0,
        use_on_off_channels=False,
    )

    # Probe naive untrained visual firing rates across all 96 bilateral MBONs
    probe_eng = SparseLIFEngine(graph, lif_params=lif_mc, plasticity_params=DopaminePlasticityParameters(enabled=False), seed=101)
    mean_vis_rates = np.zeros(graph.n_neurons, dtype=np.float64)
    for label, img in four_classes.items():
        probe_eng.reset_fast_dynamics()
        r_probe = probe_eng.run(180.0, poisson_rates_hz=encoder.encode(img, label=label).poisson_rate_map, enable_plasticity=False)
        mean_vis_rates += r_probe.firing_rates_hz / len(four_classes)

    compartments = discover_mb_compartments(
        graph,
        max_compartments=4,
        min_dan_mbon_synapses=60,
        active_rates_hz=mean_vis_rates,
        min_mbon_rate_hz=8.0,
        min_mbon_purity=0.35,
    )
    for c in compartments:
        c_rate = float(np.mean(mean_vis_rates[c.mbon_indices]))
        print(
            f"  Compartment {c.compartment_id:14s}: {len(c.dan_indices):2d} DANs -> {len(c.mbon_indices):2d} MBONs "
            f"(naive_vis={c_rate:5.1f} Hz, DAN->MBON={c.dan_to_mbon_synapses:4d} syn, purity={c.specificity_ratio:.2f})"
        )

    print("=== M2.4 Experiment H: 4-Class Biological Visual Classification (Hattori 2017 Familiarity LTD + Controls) ===")
    class_to_comp = {cls_name: comp for cls_name, comp in zip(four_classes.keys(), compartments)}
    reinforcement = CompartmentalReinforcementController(class_to_comp, rate_hz=150.0)

    mc_engine = SparseLIFEngine(graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=101)
    ctrl_engine = SparseLIFEngine(graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=101)

    mc_decoder = MultiCompartmentMBONDecoder(class_to_comp, mode="familiarity")
    ctrl_decoder = MultiCompartmentMBONDecoder(class_to_comp, mode="familiarity")

    baselines = calibrate_compartment_baselines(mc_engine, encoder, mc_decoder, four_classes, n_repeats=2)
    ctrl_decoder.set_baseline_from_rates(baselines)

    eval_before = evaluate_multiclass_visual(mc_engine, encoder, mc_decoder, four_classes, n_repeats=3)
    train_hist = train_multiclass_visual(
        mc_engine, encoder, reinforcement, four_classes, n_epochs=5, deliver_dopamine=True, mode="familiarity"
    )
    ctrl_hist = train_multiclass_visual(
        ctrl_engine, encoder, reinforcement, four_classes, n_epochs=5, deliver_dopamine=False, mode="familiarity"
    )

    eval_after = evaluate_multiclass_visual(mc_engine, encoder, mc_decoder, four_classes, n_repeats=3)
    eval_ctrl = evaluate_multiclass_visual(ctrl_engine, encoder, ctrl_decoder, four_classes, n_repeats=3)

    # Test generalization to unseen noisy variants (sigma=0.18)
    rng = np.random.default_rng(999)
    noisy_four = {
        k: np.clip(v + rng.normal(0.0, 0.18, size=v.shape), 0.0, 1.0)
        for k, v in four_classes.items()
    }
    eval_noisy = evaluate_multiclass_visual(mc_engine, encoder, mc_decoder, noisy_four, n_repeats=3)

    # Test persistent biological memory reload on 4-class trained bilateral brain
    ckpt_name = "flywire_v783_bilateral_4class_trained"
    save_biological_state(
        mc_engine.state,
        checkpoint_name=ckpt_name,
        metadata={"experiment": "Experiment H 4-Class", "compartments": [c.compartment_id for c in compartments]},
    )
    reloaded_state, _ = load_biological_state(ckpt_name, expected_connectome_fingerprint=graph.fingerprint)
    reloaded_engine = SparseLIFEngine(graph, lif_params=lif_mc, plasticity_params=pl_mc, state=reloaded_state, seed=555)
    eval_reloaded = evaluate_multiclass_visual(reloaded_engine, encoder, mc_decoder, four_classes, n_repeats=3)

    plastic_eff = mc_engine.state.synaptic_efficacy[graph.plastic_edge_mask]
    print(
        f"  4-Class Accuracy (chance=25%): BEFORE={eval_before['accuracy']*100:.1f}% -> "
        f"AFTER={eval_after['accuracy']*100:.1f}% | No-DA Control={eval_ctrl['accuracy']*100:.1f}% | "
        f"Unseen Noisy={eval_noisy['accuracy']*100:.1f}% | Reloaded={eval_reloaded['accuracy']*100:.1f}% | "
        f"Modified synapses={int(np.sum(plastic_eff < 0.99)):,}"
    )

    print("=== M2.5 Experiment C2: Biological Reversal Learning (Bilateral FlyWire v783 Circuit) ===")
    rev_pl = DopaminePlasticityParameters(
        enabled=True,
        eta_ltd=0.16,
        eta_unpaired_recovery=0.015,
        dopamine_threshold=0.35,
    )
    rev_brain = BrainInterface(graph=graph, plasticity_params=rev_pl, seed=202)
    reversal = run_reversal_learning_experiment(
        rev_brain,
        pattern_a_label="top_bright",
        pattern_a=patterns["top_bright"],
        pattern_b_label="bottom_bright",
        pattern_b=patterns["bottom_bright"],
        n_acq_trials=6,
        n_rev_trials=10,
    )
    print(
        f"  Reversal Valence Gap (A - B): BASELINE={reversal['valence_gap_a_minus_b_baseline']:+.3f} -> "
        f"AFTER ACQ={reversal['valence_gap_a_minus_b_after_acquisition']:+.3f} (shift={reversal['acquisition_shift']:+.3f}) -> "
        f"AFTER REVERSAL={reversal['valence_gap_a_minus_b_after_reversal']:+.3f} (shift={reversal['reversal_shift']:+.3f})"
    )

    results = {
        "bilateral_validation_passed": validation["passed"],
        "bilateral_connectome_summary": graph.summary(),
        "multihop_optic_propagation": multihop,
        "discovered_compartments": [c.to_dict() for c in compartments],
        "experiment_h_multiclass_classification": {
            "baseline_compartment_rates_hz": {k: round(v, 3) for k, v in baselines.items()},
            "before_training": eval_before,
            "after_training": eval_after,
            "no_dopamine_control": eval_ctrl,
            "unseen_noisy_test": eval_noisy,
            "reloaded_checkpoint_test": eval_reloaded,
            "n_depressed_kc_mbon_synapses": int(np.sum(plastic_eff < 0.99)),
            "training_history": train_hist,
            "control_history": ctrl_hist,
        },
        "experiment_c2_reversal_learning": reversal,
    }

    out_path = save_dir / "milestone2_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Milestone 2 results to {out_path}")
    return results


if __name__ == "__main__":
    run_milestone2()
