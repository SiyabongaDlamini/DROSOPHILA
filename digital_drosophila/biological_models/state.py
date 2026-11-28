"""Mutable biological neural state and synaptic efficacy, strictly separated from anatomy.

Fundamental Principle
---------------------
The FlyWire v783 anatomical connectome (neuron root IDs, directed edges, anatomical
synapse counts, predicted neurotransmitters) is IMMUTABLE. Learning operates solely
by modifying the dimensionless synaptic efficacy multipliers ``synaptic_efficacy``
(initialized to ``1.0``) and evolving intracellular / membrane state variables
(``v_mv``, ``g_mv``, ``refractory_steps``, ``eligibility``, ``dopamine``).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from digital_drosophila.biological_models.parameters import LIFNeuronParameters


@dataclass
class BiologicalBrainState:
    """Complete mutable dynamical and plastic state of a simulated biological circuit."""

    connectome_fingerprint: str
    n_neurons: int
    n_edges: int
    n_plastic_edges: int
    sim_time_ms: float
    step_count: int

    # Per-neuron electrical / intracellular state
    v_mv: np.ndarray               # shape (n_neurons,), float64
    g_mv: np.ndarray               # shape (n_neurons,), float64
    refractory_steps: np.ndarray   # shape (n_neurons,), int32
    eligibility: np.ndarray        # shape (n_neurons,), float64 (presynaptic KC Ca2+ trace)
    dopamine: np.ndarray           # shape (n_neurons,), float64 (local DA trace at MBONs)

    # Synaptic delay ring buffer: shape (delay_slots, n_neurons), float64
    delay_buffer: np.ndarray
    delay_cursor: int

    # Mutable synaptic efficacy multiplier aligned with edge array: shape (n_edges,), float64
    synaptic_efficacy: np.ndarray

    @classmethod
    def initialize(
        cls,
        connectome_fingerprint: str,
        n_neurons: int,
        n_edges: int,
        n_plastic_edges: int,
        lif_params: LIFNeuronParameters,
    ) -> "BiologicalBrainState":
        """Create a naive (untrained) resting biological state."""
        delay_steps = max(1, int(round(lif_params.tau_delay_ms / lif_params.dt_ms)))
        return cls(
            connectome_fingerprint=connectome_fingerprint,
            n_neurons=n_neurons,
            n_edges=n_edges,
            n_plastic_edges=n_plastic_edges,
            sim_time_ms=0.0,
            step_count=0,
            v_mv=np.full(n_neurons, lif_params.v_rest_mv, dtype=np.float64),
            g_mv=np.zeros(n_neurons, dtype=np.float64),
            refractory_steps=np.zeros(n_neurons, dtype=np.int32),
            eligibility=np.zeros(n_neurons, dtype=np.float64),
            dopamine=np.zeros(n_neurons, dtype=np.float64),
            delay_buffer=np.zeros((delay_steps, n_neurons), dtype=np.float64),
            delay_cursor=0,
            synaptic_efficacy=np.ones(n_edges, dtype=np.float64),
        )

    def reset_fast_dynamics(self, lif_params: LIFNeuronParameters, clear_traces: bool = True) -> None:
        """Reset membrane potentials and synaptic currents between trials while PRESERVING learned synaptic efficacy."""
        self.v_mv.fill(lif_params.v_rest_mv)
        self.g_mv.fill(0.0)
        self.refractory_steps.fill(0)
        self.delay_buffer.fill(0.0)
        self.delay_cursor = 0
        if clear_traces:
            self.eligibility.fill(0.0)
            self.dopamine.fill(0.0)

    def clone(self) -> "BiologicalBrainState":
        """Return a deep copy of the entire biological state."""
        return BiologicalBrainState(
            connectome_fingerprint=self.connectome_fingerprint,
            n_neurons=self.n_neurons,
            n_edges=self.n_edges,
            n_plastic_edges=self.n_plastic_edges,
            sim_time_ms=self.sim_time_ms,
            step_count=self.step_count,
            v_mv=self.v_mv.copy(),
            g_mv=self.g_mv.copy(),
            refractory_steps=self.refractory_steps.copy(),
            eligibility=self.eligibility.copy(),
            dopamine=self.dopamine.copy(),
            delay_buffer=self.delay_buffer.copy(),
            delay_cursor=self.delay_cursor,
            synaptic_efficacy=self.synaptic_efficacy.copy(),
        )
