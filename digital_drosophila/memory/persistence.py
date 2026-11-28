"""Persistent biological memory checkpointing and restart recovery.

Strict Separation Principle
---------------------------
1. **Immutable Anatomy** (``data/raw/``): Original FlyWire v783 tables, read-only.
2. **Biological Brain State Checkpoints** (``memory/checkpoints/``): Mutable neural
   membrane states, synaptic efficacy multipliers, eligibility traces, and dopamine
   traces serialized with a mandatory SHA-256 connectome fingerprint so a learned
   state can NEVER be silently loaded onto a mismatched circuit.
3. **External Experiment Logs** (``experiments/logs/``): Kept strictly separate from
   internal biological memory.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from digital_drosophila.biological_models.state import BiologicalBrainState

DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"


def save_biological_state(
    state: BiologicalBrainState,
    checkpoint_name: str,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    metadata: Optional[dict[str, Any]] = None,
) -> tuple[Path, Path]:
    """Save biological brain state (.npz) and sidecar metadata (.json)."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    npz_path = checkpoint_dir / f"{checkpoint_name}.npz"
    meta_path = checkpoint_dir / f"{checkpoint_name}.json"

    np.savez_compressed(
        npz_path,
        v_mv=state.v_mv,
        g_mv=state.g_mv,
        refractory_steps=state.refractory_steps,
        eligibility=state.eligibility,
        dopamine=state.dopamine,
        delay_buffer=state.delay_buffer,
        synaptic_efficacy=state.synaptic_efficacy,
    )

    efficacy = state.synaptic_efficacy
    payload = {
        "schema_version": "1.0",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "connectome_fingerprint": state.connectome_fingerprint,
        "n_neurons": int(state.n_neurons),
        "n_edges": int(state.n_edges),
        "n_plastic_edges": int(state.n_plastic_edges),
        "sim_time_ms": float(state.sim_time_ms),
        "step_count": int(state.step_count),
        "delay_cursor": int(state.delay_cursor),
        "efficacy_summary": {
            "mean": float(np.mean(efficacy)) if len(efficacy) else 1.0,
            "min": float(np.min(efficacy)) if len(efficacy) else 1.0,
            "max": float(np.max(efficacy)) if len(efficacy) else 1.0,
            "n_modified": int(np.sum(np.abs(efficacy - 1.0) > 1e-6)),
        },
        "user_metadata": metadata or {},
    }
    meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return npz_path, meta_path


def load_biological_state(
    checkpoint_name: str,
    expected_connectome_fingerprint: str,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
) -> tuple[BiologicalBrainState, dict[str, Any]]:
    """Restore a BiologicalBrainState after verifying exact anatomical connectome fingerprint."""
    checkpoint_dir = Path(checkpoint_dir)
    npz_path = checkpoint_dir / f"{checkpoint_name}.npz"
    meta_path = checkpoint_dir / f"{checkpoint_name}.json"

    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Checkpoint {checkpoint_name!r} not found in {checkpoint_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["connectome_fingerprint"] != expected_connectome_fingerprint:
        raise ValueError(
            "Connectome anatomical fingerprint mismatch! Refusing to load learned biological "
            f"state onto a different anatomical graph: checkpoint={meta['connectome_fingerprint'][:16]}... "
            f"!= current={expected_connectome_fingerprint[:16]}..."
        )

    with np.load(npz_path) as data:
        state = BiologicalBrainState(
            connectome_fingerprint=meta["connectome_fingerprint"],
            n_neurons=int(meta["n_neurons"]),
            n_edges=int(meta["n_edges"]),
            n_plastic_edges=int(meta["n_plastic_edges"]),
            sim_time_ms=float(meta["sim_time_ms"]),
            step_count=int(meta["step_count"]),
            v_mv=np.array(data["v_mv"], dtype=np.float64),
            g_mv=np.array(data["g_mv"], dtype=np.float64),
            refractory_steps=np.array(data["refractory_steps"], dtype=np.int32),
            eligibility=np.array(data["eligibility"], dtype=np.float64),
            dopamine=np.array(data["dopamine"], dtype=np.float64),
            delay_buffer=np.array(data["delay_buffer"], dtype=np.float64),
            delay_cursor=int(meta["delay_cursor"]),
            synaptic_efficacy=np.array(data["synaptic_efficacy"], dtype=np.float64),
        )
    return state, meta


def list_checkpoints(checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR) -> list[dict[str, Any]]:
    """Return metadata summaries for all saved biological state checkpoints."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return []
    out = []
    for meta_path in sorted(checkpoint_dir.glob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["checkpoint_name"] = meta_path.stem
            out.append(meta)
        except json.JSONDecodeError:
            continue
    return out
