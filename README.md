# Project Digital Drosophila

**Building a Learning Biological Intelligence Platform From the Real Adult *Drosophila melanogaster* Brain (FlyWire v783)**

Project Digital Drosophila uses the real, proofread adult fruit fly whole-brain connectome (**FlyWire FAFB v783**, 139,255 neurons, >15M directed synaptic connections) as the unmodified biological computational core and builds a two-way human-to-brain communication, sensory encoding, biological dopaminergic learning, output decoding, and persistent memory platform around it.

## Fundamental Principles

1. **Preserve the Original Brain:** All neurons (`root_id`), directed connections, anatomical synapse counts, and verified neurotransmitter signs come verbatim from FlyWire v783 (`Zenodo 10676866` + `flyconnectome/flywire_annotations`). No synthetic neurons, no invented connections, no conventional deep learning / backpropagation replacement.
2. **Strict Separation of Anatomy, Efficacy, and State:**
   - **Immutable Anatomy:** `digital_drosophila/data/raw/` (checksummed, read-only) & `digital_drosophila/connectome/`
   - **Mutable Biological State & Synaptic Efficacy:** `digital_drosophila/biological_models/state.py` & `digital_drosophila/memory/checkpoints/` (SHA-256 connectome-fingerprinted)
   - **External Experiment Logs & Decoding:** Strictly separated and auditable (`digital_drosophila/experiments/logs/`).
3. **No Virtual Fly Body:** We focus strictly on digital perception, associative learning, memory, decision-making, games, and human-interactive outputs.
4. **Scientific Integrity:** Every biophysical parameter, data limitation (including the Eckstein et al. 2024 EM neurotransmitter CNN artifact on Kenyon cells resolved via experimentally verified `known_nt`), and experimental measurement is documented with references and negative controls.

## Architecture

```text
digital_drosophila/
├── data/               # Automated MD5-verified FlyWire v783 downloader & dataset manifest
├── connectome/         # Real FlyWire v783 loader, Visual-MB extractor, biological validator
├── biological_models/  # Literature-grounded LIF & 3-factor MB plasticity parameters + state
├── simulation/         # Event-sparse CSR LIF engine + reference Brian2 backend (Shiu 2024)
├── sensory_encoding/   # Retinotopic ON/OFF visual encoder & symbolic sensory transducer
├── communication/      # Two-way BrainInterface protocol (input -> spikes -> feedback -> readout)
├── reinforcement/      # Biological PAM (reward) & PPL1 (punishment) DAN stimulation controller
├── learning/           # 8-step associative conditioning harness + no-dopamine control
├── memory/             # SHA-256 verified persistent biological state save/restore
├── output_decoding/    # Transparent read-only Approach vs. Avoidance MBON valence decoder
├── games/              # Experiment E: Closed-loop Pattern Choice Game
├── experiments/        # End-to-end benchmark suite (Experiments A, B, C, D, E, G)
├── user_interface/     # Interactive FastAPI + Web Workbench
├── visualization/      # Publication-grade scientific benchmark plots
├── tests/              # Automated pytest verification suite
└── documentation/      # Comprehensive Technical Research Report
```

## Quickstart

```bash
# 1. Create environment & install dependencies
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Download and MD5-verify real FlyWire v783 core datasets (~155 MB)
PYTHONPATH=. .venv/bin/python -m digital_drosophila.data.downloader --tier core

# 3. Run Phase 1–7 biological validation, Brian2 cross-validation, and Experiments A–G (3,125-neuron unilateral Visual-MB)
PYTHONPATH=. .venv/bin/python -m digital_drosophila.experiments.cli benchmark

# 4. Run Milestone 2 bilateral 2-hop Optic-MB (7,877 neurons), 4-class compartmental recognition & reversal learning
PYTHONPATH=. .venv/bin/python -m digital_drosophila.experiments.cli milestone2

# 5. Run Milestone 3 Hybrid Graded-Potential Optic Lobe (12,965 neurons, Lappalainen 2024) + Bilateral Spiking MB (18,650 unique neurons)
PYTHONPATH=. .venv/bin/python -m digital_drosophila.experiments.cli milestone3

# 6. Run Milestone 3.5 Rigor Suite (reload audit, N=64 stats, UCI digits, silhouettes & degree-preserving shuffled connectome)
PYTHONPATH=. .venv/bin/python -m digital_drosophila.experiments.cli milestone35

# 7. Run Milestone 4 Unseen UCI Handwritten Digits (0,1,4,7), Warped Silhouettes (±2px, ±15°), LC/LPLC (22,102 neurons) & Controls
PYTHONPATH=. .venv/bin/python -m digital_drosophila.experiments.cli milestone4

# 8. Run Milestone 5 Downstream Central-Brain (19,655 neurons), FlySpeak Human<->Fly Protocol & Closed-Loop Multimodal Game
PYTHONPATH=. .venv/bin/python -m digital_drosophila.experiments.cli milestone5

# 9. Run automated verification suite (10/10 pytest)
PYTHONPATH=. .venv/bin/pytest -v

# 10. Launch the interactive biological training & FlySpeak communication platform
PYTHONPATH=. .venv/bin/uvicorn digital_drosophila.user_interface.api:app --host 0.0.0.0 --port 8000
```

## Documentation

- Full Technical Research Report (covering all 18 scientific & engineering sections + empirical results): [`digital_drosophila/documentation/RESEARCH_REPORT.md`](digital_drosophila/documentation/RESEARCH_REPORT.md)

## Primary Scientific References

- Dorkenwald et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature 634:124–138. (`Zenodo 10676866`)
- Schlegel et al. (2024). *Whole-brain annotation and multi-connectome cell typing of Drosophila.* Nature 634:139–152.
- Matsliah et al. (2024). *Neuronal parts list and wiring diagram for a visual system.* Nature 634:166–180.
- Shiu et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature 634:210–219.
- Lappalainen et al. (2024). *Connectome-constrained networks predict neural activity across the fly visual system.* Nature 634:1132–1140.
- Eckstein et al. (2024). *Neurotransmitter classification from electron microscopy images at synaptic sites in Drosophila melanogaster.* Cell 187:2574–2594.
- Barnstedt et al. (2016). *Memory-relevant mushroom body output synapses are cholinergic.* Neuron 89:1237–1247.
- Aso et al. (2014). *Mushroom body output neurons encode valence and guide memory-based action selection in Drosophila.* eLife 3:e04580.
- Hige et al. (2015). *Heterosynaptic plasticity underlies aversive olfactory learning in Drosophila.* Neuron 88:985–998.
- Hattori et al. (2017). *Representations of novelty and familiarity in a mushroom body compartment.* Cell 169:956–969.
- Handler et al. (2019). *Distinct dopamine receptor pathways underlie the temporal sensitivity of associative learning.* Cell 178:60–75.
- Eschbach et al. (2020). *Recurrent architecture for adaptive regulation of learning in the insect brain.* Nature Neuroscience 23:544–555.
- Olsen, Bhandawat & Wilson (2010). *Divisive normalization in olfactory population codes.* Neuron 66:287–299.
- Litwin-Kumar et al. (2017). *Optimal degrees of synaptic connectivity.* Neuron 93:1153–1164.
- Turrigiano (2008). *The self-tuning neuron: synaptic scaling of excitatory synapses.* Cell 135:422–435.
