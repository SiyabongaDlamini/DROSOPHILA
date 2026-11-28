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
| Graded optic lobe passive time constant ($\tau_{\text{opt}}$) | $20.0\text{ ms}$ (`dt = 2.0 ms`, `settle = 100 ms`) | Lappalainen et al. (*Nature* 2024, `PPNeuronIGRSynapses`) | **BIOPHYSICAL MODEL** |
| Graded optic conductance normalization (`synaptic_gain`) | $0.65$ (row-normalized EM synapse ratios + NT signs) | Lappalainen et al. (2024); Matsliah et al. (2024) | **MODEL FIT** |
| Graded-to-spiking VPN transfer (`vpn_max_rate_hz`) | $160\text{ Hz}$ concave Hill/sqrt f-I on excitatory VPNs | Lappalainen et al. (2024); Shiu et al. (2024) | **BRIDGE APPROXIMATION** |

---

## 3. Explicit Engineering Approximations & Open Scientific Limitations

1. **Hybrid Graded-to-Spiking Architecture (Milestone 3 Upgrade):**
   - In Milestone 3, the 3-hop upstream Optic Lobe (`12,965` real FlyWire v783 neurons: `6,426` Layer-0 early optic inputs, `6,087` Layer-1 transmedullary interneurons, `452` Layer-2 VPN bridge outputs; `684,639` edges; `2,405,338` synapses) is modeled with **continuous graded membrane potentials** ($\tau \frac{dv_i}{dt} = -v_i + \sum_j w_{ij} \max(0, v_j) + I_{\text{retinal}, i}$, Lappalainen et al., *Nature* 2024), directly resolving the spiking bottleneck of early visual interneurons.
   - Downstream central-brain Mushroom Body neurons (`7,877` bilateral MB circuit; **18,650 unique real FlyWire v783 neurons combined**) remain single-compartment spiking LIF units (`Shiu et al. 2024`). Dendritic cable attenuation and multi-compartmental local integration inside the giant APL neurite tree remain future upgrades.
   - **Important Scientific Honesty Note on Graded Optic Normalization:** Unlike Lappalainen et al. (2024), which trained cell-type resting potentials and synaptic scaling scalars via task-driven gradient descent on optic-flow motion estimation, our engine uses **zero backpropagation and zero learned weights** in the optic lobe: every `w_ij` preserves exact FlyWire v783 EM synapse ratios and verified neurotransmitter signs (`ACh = +1`, `GABA/Glut = -1`), with uniform postsynaptic conductance normalization (`synaptic_gain = 0.65`) and canonical ON/OFF polarity assignments (`L1/Mi1/Tm3/R7/R8/Dm8` = ON; `L2/L3/Mi9/Tm1/Tm2/Tm4/Tm9` = OFF).
2. **Retinotopic Front-End Transducer:** Both [`RetinotopicVisualEncoder`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/sensory_encoding/visual_encoder.py) (unilateral/bilateral spiking modes) and [`GradedOpticVisualEncoder`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/sensory_encoding/graded_visual_encoder.py) (hybrid graded-optic mode) map 2D image luminance onto real FlyWire `(pos_x, pos_y, pos_z)` coordinates per hemisphere using fixed quantile tiling with zero learned parameters.
3. **Compartmental Dopamine Plasticity Rates ($\eta_{\text{LTD}}$, $\eta_{\text{rec}}$):** While the *direction* (forward pairing -> LTD via `Dop1R1`, unpaired dopamine -> recovery via `Dop1R2`) and *anatomical targets* (real FlyWire `DAN -> MBON` and `KC -> MBON` edges) are empirically grounded, the exact dimensionless learning rates and phasic dopamine threshold (`dopamine_threshold`) are calibrated to achieve measurable few-trial conditioning (Aso & Rubin 2016) while preventing tonic spontaneous `KC -> DAN` recurrent loops from inducing drift in the absence of external reinforcement.
4. **Missing Non-Synaptic Biology:** Gap junctions (innexins), neuropeptide co-transmitters (sNPF, nitric oxide, tachykinin), homeostatic intrinsic excitability scaling, and multi-stage long-term memory consolidation (cAMP/CREB protein synthesis) are not yet included.
5. **Subcircuit vs. Whole Brain Honesty:**
   - Phase 1–7 benchmarks execute on the validated **3,125-neuron unilateral right-hemisphere Visual-MB subcircuit** (2.24% of FlyWire v783).
   - Milestone 2 expands to the validated **7,877-neuron bilateral 2-hop Optic-Lobe-to-Mushroom-Body circuit** (5.66% of FlyWire v783, 100% of the adult bilateral Mushroom Body).
   - Milestone 3 couples the **12,965-neuron 3-hop Graded-Potential Optic Lobe** directly into the **7,877-neuron Spiking Bilateral MB** (`452/452` exact `root_id` VPN bridge alignment), totaling **18,650 unique real FlyWire v783 neurons** (13.39% of the adult fruit fly brain) and **1,301,591 edges** (`4,235,719` synapses) running end-to-end on CPU.
   - Whole-brain 138,639-neuron / 15.09M-edge execution is benchmarked separately in [`whole_brain_benchmark.py`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/simulation/whole_brain_benchmark.py) and remains GPU-acceleration work.
6. **Multi-Class Familiarity & Excitatory Action-Selection Compartmental Plasticity:**
   - In Milestones 2–3.5 (Experiments H and H2), 4 mutually disjoint real FlyWire `DAN_type -> MBON_type` compartments used single-compartment familiarity LTD (`Hattori et al., Cell 2017`).
   - In Milestone 4, to eliminate low-firing-rate (`0 Hz` rheobase) winner-take-all collapse under high KC overlap, we implemented **Handler et al. (*Cell* 2019)** exact temporal bidirectional plasticity (`da_primed` driving Backward US→CS `Dop1R2` LTP vs. `da_new = max(0, da - da_primed)` driving Forward CS→US `Dop1R1` LTD), **Eschbach et al. (*Nature Neurosci* 2020)** single-compartment RPE gating in excitatory action-selection readout (`mode="approach"`, where the LIF `0 Hz` floor acts as a noise gate rather than a false-positive attractor), purity-balanced DAN burst thresholding (`dopamine_threshold = 2.40`), epoch-level metaplasticity consolidation (`lr_decay = 0.35`), and **Turrigiano (*Cell* 2008)** end-of-epoch cell-autonomous L2 dendritic-branch synaptic scaling (`epoch_homeostasis_rate = 0.35`).
7. **Milestone 4 Zero-Parameter Peripheral Visual Reflexes & `LC/LPLC` Expansion (`22,102` Neurons):**
   - [`fixation.py`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/sensory_encoding/fixation.py) adds zero-parameter **saccadic center-of-mass fixation** (Heisenberg & Wolf 1984; Kim et al. 2015) for bounded foreground objects and **photoreceptor light adaptation** (Laughlin 1981), while [`graded_optic_engine.py`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/simulation/graded_optic_engine.py) adds optic-glomerulus subtractive lateral inhibition (Klapoetke et al. 2022) and **Olsen, Bhandawat & Wilson (*Neuron* 2010) calyx divisive normalization** (scaling bridged VPN rates by real anatomical `VPN -> Visual KC` synapse counts so every stimulus delivers constant total excitatory calyx drive; zero learned weights, zero class labels).
   - [`optic_lobe.py`](file:///home/antigravity/SiyabongaDlamini/DROSOPHILA/digital_drosophila/connectome/optic_lobe.py) (`include_lc_lplc=True`) incorporates `1,175` real FlyWire v783 `LC`/`LPLC`/`MeTu`/`LT` visual projection neurons into Layer 1 (`16,417` optic neurons, **`22,102` unique real FlyWire neurons combined**, `15.87%` of the adult brain).
   - **Honest Scientific Note on Train-Only Innate Recruitment & Shuffled-Connectome Reservoir Effect:** Milestone 4 binds each class to its naturally most responsive real visual MBON compartment (`PAM01->MBON27`, `PAM08->MBON05`, `PAM12->MBON09`, `PPL103->MBON32`) using training probes only — applied identically to Naive, Trained, Strict No-DA, and Shuffled Connectome controls. Crucially, under calyx divisive normalization + RPE bidirectional perceptron plasticity, degree-preserving rewiring expands Visual KC participation-ratio dimensionality (`PR_dim`: `5.60 → 9.64`, Litwin-Kumar et al. 2017) and achieves `79.7%` vs. real FlyWire's `65.6%` on non-ecological handwritten digits, whereas real FlyWire outperforms rewiring on ecological/spatial geometry (`89.1%` vs. `28.1%` in M3.5; `75.0%` vs. `64.1%` / `81.2%` vs. `54.7%` on warped silhouettes).
