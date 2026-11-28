"""Automated scientific & engineering verification suite for Project Digital Drosophila."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.connectome.loader import extract_visual_mb_circuit
from digital_drosophila.connectome.validator import validate_connectome_graph
from digital_drosophila.data.downloader import DEFAULT_RAW_DIR, verify_file
from digital_drosophila.data.manifest import FLYWIRE_V783_MANIFEST
from digital_drosophila.experiments.run_benchmarks import run_brian2_cross_validation
from digital_drosophila.learning.trainer import (
    evaluate_visual_patterns,
    train_associative_discrimination,
)
from digital_drosophila.memory.persistence import load_biological_state
from digital_drosophila.sensory_encoding.visual_encoder import make_benchmark_patterns


@pytest.fixture(scope="module")
def real_visual_mb_graph():
    return extract_visual_mb_circuit(side="right", min_input_synapses=3, include_olfactory_pns=True)


def test_raw_flywire_v783_md5_integrity() -> None:
    """Verify untouched original Zenodo FlyWire v783 files match published MD5 checksums."""
    for key in ("proofread_root_ids_783", "neuropil_count_pre_783"):
        spec = FLYWIRE_V783_MANIFEST[key]
        check = verify_file(DEFAULT_RAW_DIR / spec.filename, spec)
        assert check["exists"] and check["valid"], f"Integrity failed for {key}: {check}"


def test_real_visual_mb_connectome_validation(real_visual_mb_graph) -> None:
    """Verify all biological invariants pass on the extracted real FlyWire v783 subcircuit."""
    report = validate_connectome_graph(real_visual_mb_graph)
    assert report["passed"] is True, f"Validation failed: {report['checks']}"
    assert report["proofread_verification"]["percent_verified"] == 100.0
    assert report["neurotransmitter_sanity"]["kc_ach_fraction"] >= 0.99
    assert report["neurotransmitter_sanity"]["apl_gaba_fraction"] == 1.0
    assert report["neurotransmitter_sanity"]["dan_da_fraction"] >= 0.95


def test_brian2_vs_sparse_engine_numerical_agreement(real_visual_mb_graph) -> None:
    """Verify SparseLIFEngine reproduces reference Brian2 Shiu et al. (2024) spike counts."""
    xval = run_brian2_cross_validation(real_visual_mb_graph)
    assert xval["sparse_total_spikes"] > 100
    assert xval["spike_count_pearson_r"] >= 0.98, f"Low Brian2 correlation: {xval}"
    assert xval["exact_neuron_match_fraction"] >= 0.99, f"Low exact match: {xval}"


def test_anatomy_immutability_and_dopamine_associative_learning(real_visual_mb_graph, tmp_path: Path) -> None:
    """Verify:
    1. Anatomical synapse counts are untouched by learning.
    2. Only plastic KC->MBON edges change synaptic efficacy.
    3. PAM/PPL1 dopaminergic conditioning produces a strictly larger valence gap than No-DA control.
    4. Persistent memory checkpoint restores exact efficacy and rejects mismatched connectome fingerprints.
    """
    syn_snapshot = real_visual_mb_graph.synapse_counts.copy()
    patterns = make_benchmark_patterns(size=16)
    pair = {"top_bright": patterns["top_bright"], "bottom_bright": patterns["bottom_bright"]}
    plasticity = DopaminePlasticityParameters()

    trained = BrainInterface(real_visual_mb_graph, plasticity_params=plasticity, seed=42)
    control = BrainInterface(real_visual_mb_graph, plasticity_params=plasticity, seed=42)

    pre = evaluate_visual_patterns(trained, pair, n_repeats=3, duration_ms=180.0)
    pre_gap = pre["top_bright"]["mean_valence_index"] - pre["bottom_bright"]["mean_valence_index"]

    train_associative_discrimination(
        trained,
        rewarded_label="top_bright",
        rewarded_image=patterns["top_bright"],
        punished_label="bottom_bright",
        punished_image=patterns["bottom_bright"],
        n_trials=6,
        deliver_dopamine=True,
    )
    train_associative_discrimination(
        control,
        rewarded_label="top_bright",
        rewarded_image=patterns["top_bright"],
        punished_label="bottom_bright",
        punished_image=patterns["bottom_bright"],
        n_trials=6,
        deliver_dopamine=False,
    )

    post = evaluate_visual_patterns(trained, pair, n_repeats=3, duration_ms=180.0)
    post_ctrl = evaluate_visual_patterns(control, pair, n_repeats=3, duration_ms=180.0)
    post_gap = post["top_bright"]["mean_valence_index"] - post["bottom_bright"]["mean_valence_index"]
    ctrl_gap = post_ctrl["top_bright"]["mean_valence_index"] - post_ctrl["bottom_bright"]["mean_valence_index"]

    # 1. Immutable anatomy preserved verbatim
    assert np.array_equal(real_visual_mb_graph.synapse_counts, syn_snapshot)

    # 2. Non-plastic edges strictly untouched (= 1.0); plastic KC->MBON edges modulated
    non_plastic_eff = trained.engine.state.synaptic_efficacy[~real_visual_mb_graph.plastic_edge_mask]
    plastic_eff = trained.engine.state.synaptic_efficacy[real_visual_mb_graph.plastic_edge_mask]
    assert np.allclose(non_plastic_eff, 1.0)
    assert np.sum(plastic_eff < 0.99) > 50

    # 3. Real biological learning shift exceeds both baseline and no-dopamine control
    assert post_gap > pre_gap + 0.05, f"Expected learning shift: pre={pre_gap:.3f}, post={post_gap:.3f}"
    assert post_gap > ctrl_gap + 0.05, f"Expected learning > control: post={post_gap:.3f}, ctrl={ctrl_gap:.3f}"

    # 4. Persistent memory round-trip & fingerprint safety
    trained.save_memory("unit_test_ckpt", checkpoint_dir=tmp_path)
    restarted = BrainInterface(real_visual_mb_graph, plasticity_params=plasticity, seed=99)
    restarted.load_memory("unit_test_ckpt", checkpoint_dir=tmp_path)
    assert np.array_equal(trained.engine.state.synaptic_efficacy, restarted.engine.state.synaptic_efficacy)

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_biological_state("unit_test_ckpt", expected_connectome_fingerprint="0" * 64, checkpoint_dir=tmp_path)


def test_interactive_api_handlers(real_visual_mb_graph) -> None:
    """Verify the FastAPI platform handlers operate on the real FlyWire v783 brain."""
    from digital_drosophila.user_interface import api

    # Inject module-scoped graph to avoid reloading parquet from disk during test
    api._STATE["graph"] = real_visual_mb_graph
    api._STATE["validation"] = validate_connectome_graph(real_visual_mb_graph)
    api._STATE["brain"] = BrainInterface(
        graph=real_visual_mb_graph,
        plasticity_params=DopaminePlasticityParameters(),
        seed=42,
    )
    api._STATE["patterns"] = make_benchmark_patterns(size=16)

    status = api.api_status()
    assert status["validation_passed"] is True
    assert status["connectome"]["n_neurons"] == real_visual_mb_graph.n_neurons

    probe = api.api_present(api.PatternRequest(pattern_name="top_bright", label="api_probe", duration_ms=100.0))
    assert "biological_measurement" in probe["decoded"]
    assert "external_readout" in probe["decoded"]

    taught = api.api_teach(
        api.TeachRequest(pattern_name="top_bright", label="api_teach", valence="reward", duration_ms=100.0, reinforcement_ms=80.0)
    )
    assert taught["n_modified_synapses"] > 0

    comps = api.api_compartments()
    assert comps["n_compartments"] >= 3


def test_bilateral_optic_mb_and_compartments() -> None:
    """Verify the 7,877-neuron bilateral 2-hop Optic-MB circuit, 4-layer propagation, and 4 real MB compartments."""
    from digital_drosophila.connectome.compartments import discover_mb_compartments
    from digital_drosophila.connectome.loader import extract_bilateral_optic_mb_circuit
    from digital_drosophila.experiments.milestone2_experiments import test_multihop_optic_propagation

    bilateral = extract_bilateral_optic_mb_circuit(
        min_input_synapses=3,
        min_optic_synapses=10,
        include_olfactory_pns=True,
        use_cache=True,
    )
    rep = validate_connectome_graph(bilateral)
    assert rep["passed"] is True, f"Bilateral validation failed: {rep['checks']}"
    assert bilateral.n_neurons >= 7000
    assert len(bilateral.populations.apl) == 2
    assert len(bilateral.populations.optic_inputs) >= 1500

    # Verify real 4-layer biological signal flow (Optic -> VPN -> Visual KC -> MBON)
    patterns = make_benchmark_patterns(size=16)
    mh = test_multihop_optic_propagation(bilateral, patterns["top_bright"])
    assert mh["multihop_propagation_confirmed"] is True

    # Verify 4 mutually disjoint real MB compartments discovered from FlyWire v783 anatomy
    comps = discover_mb_compartments(bilateral, max_compartments=4, min_visual_kc_synapses=400, min_dan_mbon_synapses=60)
    assert len(comps) == 4
    all_mbon_ids = [int(i) for c in comps for i in c.mbon_indices]
    all_dan_ids = [int(i) for c in comps for i in c.dan_indices]
    assert len(all_mbon_ids) == len(set(all_mbon_ids)), "Compartment MBONs must be disjoint"
    assert len(all_dan_ids) == len(set(all_dan_ids)), "Compartment DANs must be disjoint"


def test_hybrid_graded_optic_lobe_and_api_mode() -> None:
    """Verify the 12,965-neuron 3-hop FlyWire v783 graded optic lobe, fast CPU dynamics, and hybrid API mode."""
    from digital_drosophila.connectome.loader import extract_bilateral_optic_mb_circuit
    from digital_drosophila.connectome.optic_lobe import (
        extract_graded_optic_lobe_circuit,
        validate_graded_optic_lobe,
    )
    from digital_drosophila.sensory_encoding.graded_visual_encoder import GradedOpticVisualEncoder
    from digital_drosophila.user_interface import api

    mb_graph = extract_bilateral_optic_mb_circuit(use_cache=True)
    optic_graph = extract_graded_optic_lobe_circuit(
        mb_graph, min_hop2_synapses=5, min_hop3_synapses=15, use_cache=True
    )
    val = validate_graded_optic_lobe(optic_graph, mb_graph)
    assert val["passed"] is True, f"Graded optic lobe validation failed: {val['checks']}"
    assert optic_graph.n_neurons >= 10000
    assert val["checks"]["layer2_vpn_bridge_matches_mb_visual_inputs"] is True
    assert val["bridge_vpn_aligned_count"] == len(optic_graph.layer2_vpn_root_ids)

    encoder = GradedOpticVisualEncoder(mb_graph, optic_graph)
    patterns = make_benchmark_patterns(size=16)
    enc_top = encoder.encode(patterns["top_bright"], label="top_bright")
    assert encoder.last_response is not None
    t_top = encoder.last_response.wall_time_ms
    enc_bot = encoder.encode(patterns["bottom_bright"], label="bottom_bright")
    assert encoder.last_response is not None
    t_bot = encoder.last_response.wall_time_ms

    assert t_top < 500.0 and t_bot < 500.0, f"Graded optic inference unexpectedly slow: {t_top:.1f}ms, {t_bot:.1f}ms"
    assert len(enc_top.poisson_rate_map) > 50 and len(enc_bot.poisson_rate_map) > 50

    # Verify top_bright vs bottom_bright elicit clearly distinct graded VPN rate vectors
    all_keys = sorted(set(enc_top.poisson_rate_map) | set(enc_bot.poisson_rate_map))
    v_top = np.array([enc_top.poisson_rate_map.get(k, 0.0) for k in all_keys], dtype=np.float64)
    v_bot = np.array([enc_bot.poisson_rate_map.get(k, 0.0) for k in all_keys], dtype=np.float64)
    cos = float(np.dot(v_top, v_bot) / (np.linalg.norm(v_top) * np.linalg.norm(v_bot) + 1e-12))
    assert cos < 0.70, f"Graded optic VPN patterns should separate top vs bottom cleanly, got cosine={cos:.3f}"

    # Verify hybrid API circuit mode switching and probe execution
    status = api.api_switch_circuit_mode(api.CircuitModeRequest(mode="hybrid_graded_optic"))
    assert status["circuit_mode"] == "hybrid_graded_optic"
    assert status["validation_passed"] is True
    assert "graded_optic_lobe" in status
    assert status["graded_optic_lobe"]["n_neurons"] == optic_graph.n_neurons

    probe = api.api_present(api.PatternRequest(pattern_name="top_bright", label="hybrid_probe", duration_ms=100.0))
    assert probe["decoded"]["biological_measurement"]["visual_kc_active_fraction"] > 0.0
    assert probe["decoded"]["biological_measurement"]["total_mbon_spikes"] > 0


def test_degree_preserving_rewiring_invariants() -> None:
    """Verify degree-preserving shuffled-connectome controls conserve exact in/out degrees and leave real graphs untouched."""
    from digital_drosophila.connectome.loader import extract_bilateral_optic_mb_circuit
    from digital_drosophila.connectome.optic_lobe import extract_graded_optic_lobe_circuit
    from digital_drosophila.connectome.rewire import (
        rewire_graded_optic_lobe_degree_preserving,
        rewire_mb_visual_pathways_degree_preserving,
    )

    mb_graph = extract_bilateral_optic_mb_circuit(use_cache=True)
    optic_graph = extract_graded_optic_lobe_circuit(
        mb_graph, min_hop2_synapses=5, min_hop3_synapses=15, use_cache=True
    )
    orig_optic_fp = optic_graph.fingerprint
    orig_mb_fp = mb_graph.fingerprint

    opt_rew, rep_opt = rewire_graded_optic_lobe_degree_preserving(optic_graph, seed=1337)
    mb_rew, rep_mb = rewire_mb_visual_pathways_degree_preserving(mb_graph, seed=1337)

    assert rep_opt["in_degree_exact_match"] is True
    assert rep_opt["out_degree_exact_match"] is True
    assert rep_opt["n_residual_self_loops"] == 0
    assert rep_opt["orig_n_edges"] == rep_opt["rewired_n_edges"]
    assert rep_opt["orig_total_abs_synapses"] == rep_opt["rewired_total_abs_synapses"]
    assert rep_opt["edge_overlap_fraction"] < 0.10
    assert opt_rew.fingerprint != orig_optic_fp
    assert optic_graph.fingerprint == orig_optic_fp

    assert rep_mb["in_degree_exact_match"] is True
    assert rep_mb["out_degree_exact_match"] is True
    assert rep_mb["total_synapses_preserved"] is True
    assert rep_mb["n_plastic_edges_preserved"] is True
    assert mb_rew.fingerprint != orig_mb_fp
    assert mb_graph.fingerprint == orig_mb_fp


def test_milestone4_fixation_lclplc_and_bidirectional_dop1r2(real_visual_mb_graph) -> None:
    """Verify biological saccadic fixation, real FlyWire LC/LPLC optic lobe, and Handler (2019) Dop1R1/Dop1R2 timing polarity."""
    from digital_drosophila.connectome.loader import extract_bilateral_optic_mb_circuit
    from digital_drosophila.connectome.optic_lobe import (
        extract_graded_optic_lobe_circuit,
        validate_graded_optic_lobe,
    )
    from digital_drosophila.sensory_encoding.fixation import (
        apply_photoreceptor_light_adaptation,
        apply_saccadic_fixation,
    )
    from digital_drosophila.simulation.sparse_engine import SparseLIFEngine

    # 1. Biological saccadic fixation centers a shifted bounded object without shifting full-field splits
    obj = np.zeros((16, 16), dtype=np.float64)
    obj[2:6, 2:6] = 1.0  # shifted top-left
    centered = apply_saccadic_fixation(obj)
    yy, xx = np.mgrid[0:16, 0:16]
    cy = float(np.sum(yy * centered) / np.sum(centered))
    cx = float(np.sum(xx * centered) / np.sum(centered))
    assert abs(cy - 7.5) < 0.75 and abs(cx - 7.5) < 0.75, f"Fixation failed to center object: ({cx:.2f}, {cy:.2f})"

    half_field = make_benchmark_patterns(size=16)["top_bright"]
    assert np.array_equal(apply_saccadic_fixation(half_field), half_field), "Full-field illumination must not be shifted"

    adapted = apply_photoreceptor_light_adaptation(obj)
    assert 0.35 <= float(np.mean(adapted)) <= 0.65

    # 2. Real FlyWire v783 LC/LPLC/MeTu/LT optic lobe extraction & validation
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_lc = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=True)
    val_lc = validate_graded_optic_lobe(opt_lc, mb)
    assert val_lc["passed"] is True
    assert opt_lc.n_neurons >= 15000

    # 3. Handler et al. (2019) exact timing polarity: US->CS drives Dop1R2 LTP (>1.0), CS->US drives Dop1R1 LTD (<1.0)
    pl_bi = DopaminePlasticityParameters(
        enabled=True, eta_ltd=0.14, eta_ltp_backward=0.18, dopamine_threshold=0.50, efficacy_max=2.0
    )
    eng = SparseLIFEngine(real_visual_mb_graph, plasticity_params=pl_bi, seed=42)
    vis_in = {int(i): 160.0 for i in real_visual_mb_graph.populations.visual_inputs[:40]}
    dan_in = {int(i): 180.0 for i in real_visual_mb_graph.populations.pam_dans[:30]}

    # Backward US -> CS: DAN fires BEFORE visual CS -> must potentiate (> 1.0) via Dop1R2!
    eng.reset_fast_dynamics(clear_traces=True)
    eng.run(60.0, poisson_rates_hz=dan_in, enable_plasticity=True)
    eng.run(140.0, poisson_rates_hz=vis_in, enable_plasticity=True)
    eff_back = eng.state.synaptic_efficacy[real_visual_mb_graph.plastic_edge_mask]
    assert int(np.sum(eff_back > 1.01)) > 20, f"Expected Dop1R2 backward LTP potentiation, max={eff_back.max():.4f}"

    # Forward CS -> US: visual CS fires BEFORE DAN -> must depress (< 1.0) via Dop1R1!
    eng2 = SparseLIFEngine(real_visual_mb_graph, plasticity_params=pl_bi, seed=42)
    eng2.reset_fast_dynamics(clear_traces=True)
    eng2.run(140.0, poisson_rates_hz=vis_in, enable_plasticity=True)
    eng2.run(100.0, poisson_rates_hz={**vis_in, **dan_in}, enable_plasticity=True)
    eff_fwd = eng2.state.synaptic_efficacy[real_visual_mb_graph.plastic_edge_mask]
    assert int(np.sum(eff_fwd < 0.99)) > 20, f"Expected Dop1R1 forward LTD depression, min={eff_fwd.min():.4f}"


def test_milestone5_central_brain_flyspeak_and_games(tmp_path) -> None:
    """Verify real FlyWire Central-Brain circuit, FlySpeak encoding/decoding, causal plasticity & game."""
    from digital_drosophila.communication.flyspeak import FlySpeakBrainSession
    from digital_drosophila.connectome.central_brain import (
        extract_bilateral_central_brain_circuit,
        validate_central_brain_circuit,
    )
    from digital_drosophila.games.central_brain_games import MultimodalContextualChoiceGame
    from digital_drosophila.user_interface.api import FlySpeakAskRequest, api_flyspeak_ask

    # 1. Validate real FlyWire v783 downstream Central-Brain circuit
    cb = extract_bilateral_central_brain_circuit(min_mbon_synapses=35, use_cache=True)
    val = validate_central_brain_circuit(cb)
    assert val["valid"] is True
    assert val["all_root_ids_proofread_flywire_v783"] is True
    assert val["n_spiking_neurons"] >= 8500
    assert val["n_real_glomeruli"] >= 80
    assert val["n_cb_approach"] >= 40 and val["n_cb_avoidance"] >= 40

    # 2. FlySpeak deterministic combinatorial glomerulus encoding & stopword stripping
    sess = FlySpeakBrainSession(circuit=cb, enable_graded_optic=False, seed=42)
    stim_q = sess.encoder.encode_text("Is safe berry?")
    assert stim_q.tokens == ("safe", "berry")
    assert len(stim_q.glomeruli_activated) >= 6
    assert stim_q.n_olfactory_pns_driven > 0

    # 3. End-to-end 5-layer propagation, biological PAM/PPL1 learning & SHA-256 reload
    sess.calibrate_baseline(probe_words=("p1", "p2"))
    for _ in range(3):
        sess.teach_text("honey", valence="reward", backward_prime_ms=30.0)
        sess.teach_text("fire", valence="punishment", backward_prime_ms=30.0)
    r_h = sess.ask_text("honey").response
    r_f = sess.ask_text("fire").response
    assert r_h.region_spikes["ALPN"] > 0 and r_h.region_spikes["Olfactory_KC"] > 0
    assert r_h.region_spikes["MBON"] > 0 and r_h.region_spikes["SMP"] > 0
    assert r_h.mbon_valence_index > r_f.mbon_valence_index
    assert r_h.cb_valence_index > r_f.cb_valence_index

    sess.save_memory("test_m5_ckpt", checkpoint_dir=tmp_path)
    sess2 = FlySpeakBrainSession(circuit=cb, enable_graded_optic=False, seed=777)
    sess2.load_memory("test_m5_ckpt", checkpoint_dir=tmp_path)
    assert np.allclose(sess.engine.state.synaptic_efficacy, sess2.engine.state.synaptic_efficacy)

    # 4. Closed-loop choice game round + rule flip
    game = MultimodalContextualChoiceGame(session=sess2, deliver_dopamine=True, seed=101, use_visual=False)
    rec = game.play_round(stimulus_ms=120.0, reinforcement_ms=100.0)
    assert rec.chosen_slot in ("A", "B")
    assert game.flip_rules() is True

    # 5. FastAPI FlySpeak handler direct smoke test
    body = api_flyspeak_ask(FlySpeakAskRequest(text="safe berry", duration_ms=100.0))
    assert "response" in body and "brain_reply" in body["response"]






