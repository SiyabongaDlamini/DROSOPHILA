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

