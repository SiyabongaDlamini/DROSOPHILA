"""Whole-brain (139,255-neuron, 15.09M-edge) FlyWire v783 memory & throughput benchmark.

Measures real RAM footprint, CSR construction time, and spiking simulation throughput
for the complete adult female Drosophila melanogaster connectome on the local machine.
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from digital_drosophila.biological_models.parameters import LIFNeuronParameters
from digital_drosophila.data.downloader import DEFAULT_RAW_DIR


def benchmark_whole_brain_flywire_v783(
    duration_ms: float = 50.0,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict:
    """Load all 139,255 FlyWire v783 neurons and 15.09M directed connections and time sparse LIF stepping."""
    t0 = time.perf_counter()
    con = pd.read_parquet(
        raw_dir / "Connectivity_783.parquet",
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"],
    )
    comp = pd.read_csv(raw_dir / "Completeness_783.csv")
    n_neurons = int(max(len(comp), int(con["Presynaptic_Index"].max()) + 1, int(con["Postsynaptic_Index"].max()) + 1))
    n_edges = int(len(con))
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    lif = LIFNeuronParameters(dt_ms=0.1)
    weights = con["Excitatory x Connectivity"].to_numpy(dtype=np.float32) * np.float32(lif.w_syn_mv)
    pre = con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    # Outgoing CSR: row = pre, col = post -> slicing W_out[spiked] touches ONLY active rows!
    W_out = sparse.csr_matrix((weights, (pre, post)), shape=(n_neurons, n_neurons), dtype=np.float32)
    del con, weights, pre, post
    t_csr = time.perf_counter() - t1

    # Simulate realistic sensory drive (100 random sensory neurons at 100 Hz)
    rng = np.random.default_rng(42)
    dt = lif.dt_ms
    n_steps = int(round(duration_ms / dt))
    dlen = max(1, int(round(lif.tau_delay_ms / dt)))
    ref_steps = int(round(lif.tau_ref_ms / dt))
    decay_v = np.float32(np.exp(-dt / lif.tau_m_ms))
    decay_g = np.float32(np.exp(-dt / lif.tau_syn_ms))
    g_to_v = np.float32((lif.tau_syn_ms / (lif.tau_m_ms - lif.tau_syn_ms)) * (decay_v - decay_g))

    v = np.full(n_neurons, lif.v_rest_mv, dtype=np.float32)
    g = np.zeros(n_neurons, dtype=np.float32)
    ref = np.zeros(n_neurons, dtype=np.int16)
    dbuf = np.zeros((dlen, n_neurons), dtype=np.float32)
    dcur = 0

    stim_idx = rng.choice(n_neurons, size=100, replace=False).astype(np.int32)
    stim_prob = 100.0 * dt * 1e-3
    stim_w = np.float32(lif.w_syn_mv * lif.poisson_weight_factor)

    total_spikes = 0
    t2 = time.perf_counter()
    for _ in range(n_steps):
        inc = dbuf[dcur]
        if inc.any():
            g += inc
            inc.fill(0.0)

        active = ref == 0
        if not active.all():
            ref[~active] -= 1
        v[active] = np.float32(lif.v_rest_mv) + (v[active] - np.float32(lif.v_rest_mv)) * decay_v + g[active] * g_to_v
        g[active] *= decay_g

        hits = rng.random(len(stim_idx)) < stim_prob
        if hits.any():
            v[stim_idx[hits]] += stim_w

        spiked = np.flatnonzero(v >= np.float32(lif.v_thresh_mv))
        if len(spiked):
            total_spikes += int(len(spiked))
            v[spiked] = np.float32(lif.v_reset_mv)
            g[spiked] = 0.0
            ref[spiked] = ref_steps
            dest_slot = (dcur + dlen - 1) % dlen
            # Event-sparse propagation: slice ONLY spiked rows of W_out
            sub = W_out[spiked]
            if sub.nnz:
                np.add.at(dbuf[dest_slot], sub.indices, sub.data)

        dcur = (dcur + 1) % dlen

    t_sim = time.perf_counter() - t2
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    projected_1s_wall = t_sim * (1000.0 / duration_ms)

    return {
        "n_neurons": n_neurons,
        "n_edges": n_edges,
        "duration_ms": duration_ms,
        "total_spikes": total_spikes,
        "load_time_s": round(t_load, 3),
        "csr_build_time_s": round(t_csr, 3),
        "sim_wall_time_s": round(t_sim, 3),
        "projected_1s_bio_wall_time_s": round(projected_1s_wall, 3),
        "peak_rss_mb": round(max_rss_mb, 1),
    }


if __name__ == "__main__":
    res = benchmark_whole_brain_flywire_v783(duration_ms=50.0)
    print(json.dumps(res, indent=2))
