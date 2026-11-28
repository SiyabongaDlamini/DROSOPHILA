# Biological Evidence, Assumptions, Missing Parameters & Limitations

This ledger enforces Section 11 (Scientific Integrity) of Project Digital Drosophila by explicitly distinguishing direct biological observations from literature-derived biophysical parameters, engineering approximations, and open experimental hypotheses.

---

## 1. Direct Connectome Measurements (FlyWire FAFB v783)

| Property | Source | Status |
|---|---|---|
| Neuron identities (`root_id`, 139,255 proofread neurons) | Zenodo `10676866` (`proofread_root_ids_783.npy`) | **DIRECT EM MEASUREMENT** (MD5 verified) |
| Directed synaptic connectivity & synapse counts (15,091,983 edges) | FlyWire v783 (`Connectivity_783.parquet` / `proofread_connections_783.feather`) | **DIRECT EM MEASUREMENT** |
| Cell types, classes, super_classes, 3D anchor & soma coordinates | `flyconnectome/flywire_annotations` (`Supplemental_file1_neuron_annotations.tsv`) | **EXPERT-CURATED EM ANNOTATION** (Schlegel et al. 2024; Matsliah et al. 2024) |
| Experimentally verified neurotransmitters (`known_nt`) | Barnstedt et al. 2016; Johard et al. 2008; Aso et al. 2019 | **DIRECT EXPERIMENTAL GROUND TRUTH** |

### Real Data Integrity Finding (Resolved)
During automated biological validation of our downloaded FlyWire v783 files, our validator detected that the raw EM cleft CNN classifier (`top_nt`, Eckstein et al., *Cell* 2024) mispredicts **5,172 of 5,177 Kenyon cells (99.9%) as `dopamine`**, whereas the ground-truth `known_nt` column records **100% of Kenyon cells (5,177 / 5,177) as `acetylcholine`** (citing Barnstedt et al. 2016 immuno/RNAi and Aso et al. 2019 scRNA-seq).  
**Resolution:** [`resolve_effective_nt`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/connectome/loader.py) strictly prioritizes experimentally verified `known_nt` before falling back to CNN `top_nt`, while preserving both original columns untouched for full auditability.

---

## 2. Literature-Grounded Biophysical Parameters (Not Directly in EM)

| Parameter | Value | Scientific Reference | Classification |
|---|---|---|---|
| Resting / Reset potential ($v_{\text{rest}}, v_{\text{reset}}$) | $-52.0\text{ mV}$ | Kakaria & de Bivort (2017) | **ELECTROPHYSIOLOGY** |
| Spiking threshold ($v_{\text{th}}$) | $-45.0\text{ mV}$ | Kakaria & de Bivort (2017) | **ELECTROPHYSIOLOGY** |
| Membrane time constant ($\tau_m$) | $20.0\text{ ms}$ | Kakaria & de Bivort (2017) | **ELECTROPHYSIOLOGY** |
| Synaptic current decay ($\tau_s$) | $5.0\text{ ms}$ | Jürgensen et al. (2021); Shiu et al. (2024) | **MODEL FIT** |
| Refractory period ($\tau_{\text{ref}}$) | $2.2\text{ ms}$ | Lazar et al. (2021) | **ELECTROPHYSIOLOGY** |
| Synaptic transmission delay ($\tau_{\text{delay}}$) | $1.8\text{ ms}$ | Paul et al. (2015) | **ELECTROPHYSIOLOGY** |
| Base unitary synaptic weight ($w_{\text{syn}}$) | $0.275\text{ mV}$ / synapse | Shiu et al. (2024) | **MODEL FIT** |
| Glutamate central-brain sign | Inhibitory ($-1$) | Liu & Wilson (2013) (`GluClα`) | **ELECTROPHYSIOLOGY** |
| KC eligibility trace decay ($\tau_e$) | $1500\text{ ms}$ | Handler et al. (2019) | **ELECTROPHYSIOLOGY / MODEL FIT** |
| Phasic dopamine decay ($\tau_d$) | $200\text{ ms}$ | Cohn et al. (2015); Handler et al. (2019) | **MODEL FIT** |

---

## 3. Explicit Engineering Approximations & Open Scientific Limitations

1. **Point-Neuron LIF Approximation:** All neurons in the subcircuit are simulated as single-compartment LIF units (`Shiu et al. 2024`). Dendritic cable attenuation, multi-compartmental local integration (especially inside the giant APL neurite tree), and graded non-spiking potentials (common in early optic lobe neurons) are not yet modeled.
2. **Retinotopic Front-End Transducer:** Because our initial subcircuit begins at real visual projection / visual-to-KC input neurons (251 cells) rather than all 77,541 optic lobe interneurons, [`RetinotopicVisualEncoder`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/sensory_encoding/visual_encoder.py) translates 2D image luminance into ON/OFF Poisson firing rates mapped via rank-normalized real FlyWire `(pos_x, pos_y)` coordinates. It is a fixed sensory transducer with zero learned parameters.
3. **Compartmental Dopamine Plasticity Rates ($\eta_{\text{LTD}}$, $\eta_{\text{rec}}$):** While the *direction* (forward pairing -> LTD via `Dop1R1`, unpaired dopamine -> recovery via `Dop1R2`) and *anatomical targets* (real FlyWire `DAN -> MBON` and `KC -> MBON` edges) are empirically grounded, the exact dimensionless learning rate $\eta_{\text{LTD}} = 0.09$ is calibrated to achieve measurable learning within 6–8 conditioning trials (matching fly behavioral single-to-few-trial conditioning speed, Aso & Rubin 2016).
4. **Missing Non-Synaptic Biology:** Gap junctions (innexins), neuropeptide co-transmitters (sNPF, nitric oxide, tachykinin), homeostatic intrinsic excitability scaling, and multi-stage long-term memory consolidation (cAMP/CREB protein synthesis) are not yet included.
5. **Subcircuit vs. Whole Brain Honesty:** Our learning experiments currently execute on the validated **3,125-neuron right-hemisphere Visual-to-Mushroom Body subcircuit** (2.24% of all 139,255 FlyWire neurons). Whole-brain scaling is benchmarked separately in [`whole_brain_benchmark.py`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/simulation/whole_brain_benchmark.py) and remains Phase 10 work.
