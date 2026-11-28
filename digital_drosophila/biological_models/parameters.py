"""Literature-grounded biophysical parameters for adult Drosophila LIF & Mushroom Body circuits.

Every parameter explicitly distinguishes:
- ``DIRECT_EM``: Measured directly from FlyWire v783 electron microscopy.
- ``ELECTROPHYSIOLOGY``: Grounded in published Drosophila intracellular recordings.
- ``MODEL_FIT``: Fitted in published whole-brain / circuit models (e.g., Shiu et al. 2024).
- ``HYPOTHESIS``: Working biological/engineering approximation requiring experimental calibration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LIFNeuronParameters:
    """Leaky Integrate-and-Fire neuron parameters following Shiu et al. (Nature 2024).

    References
    ----------
    - Kakaria & de Bivort (2017) Front Behav Neurosci 11:8 (v_rest, v_reset, v_thresh, tau_m)
    - Jurgensen et al. (2021) Neuromorph Comput Eng 1:024008 (tau_syn)
    - Lazar et al. (2021) eLife 10:e62362 (tau_ref)
    - Paul et al. (2015) Front Cell Neurosci 9:29 (tau_delay)
    - Shiu et al. (2024) Nature 634:210-219 (w_syn, poisson_weight_factor)
    """

    dt_ms: float = 0.1
    v_rest_mv: float = -52.0         # ELECTROPHYSIOLOGY (Kakaria & de Bivort 2017)
    v_reset_mv: float = -52.0        # ELECTROPHYSIOLOGY (Kakaria & de Bivort 2017)
    v_thresh_mv: float = -45.0       # ELECTROPHYSIOLOGY (Kakaria & de Bivort 2017)
    tau_m_ms: float = 20.0           # ELECTROPHYSIOLOGY (C_m * R_m = 2 nF * 10 MOhm)
    tau_syn_ms: float = 5.0          # MODEL_FIT (Jurgensen et al. 2021; Shiu et al. 2024)
    tau_ref_ms: float = 2.2          # ELECTROPHYSIOLOGY (Lazar et al. 2021)
    tau_delay_ms: float = 1.8        # ELECTROPHYSIOLOGY (Paul et al. 2015)
    w_syn_mv: float = 0.275          # MODEL_FIT (Shiu et al. 2024 unitary synapse weight)
    poisson_weight_factor: float = 250.0  # MODEL_FIT (Shiu et al. 2024 sensory input drive)
    mbon_tonic_drive_mv: float = 4.5  # ELECTROPHYSIOLOGY (Hige et al. 2015: ~5-15 Hz spontaneous MBON baseline)
    central_tonic_drive_mv: float = 0.0  # ELECTROPHYSIOLOGY (Optional subthreshold/tonic drive for downstream SMP/CRE/LAL disinhibition; 0.0 = off)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DopaminePlasticityParameters:
    """Three-factor dopamine-gated KC->MBON synaptic plasticity parameters.

    Biological mechanism:
    - Active Kenyon cells (KCs) accumulate a presynaptic eligibility trace ``e_i``
      modeling intracellular Ca2+ / Rutabaga adenylyl cyclase priming (tau_e ~ 1-2 s).
    - Compartment-matched dopaminergic neurons (PAM for reward, PPL1 for punishment)
      release dopamine ``d_c`` (tau_d ~ 150-300 ms).
    - Suprathreshold phasic coincidence of ``e_i`` and ``d_c > dopamine_threshold``
      (Dop1R1 pathway) depresses KC->MBON synaptic efficacy ``m_ij`` (Hige et al. 2015;
      Cohn et al. 2015; Handler et al. 2019).
    - Unpaired dopamine (Dop1R2 pathway) slowly restores depressed synapses toward
      baseline ``m_0 = 1.0`` (Handler et al. 2019; Berry et al. 2018).
    """

    enabled: bool = True
    tau_eligibility_ms: float = 1500.0   # ELECTROPHYSIOLOGY / MODEL_FIT (Handler et al. 2019)
    tau_dopamine_ms: float = 200.0       # MODEL_FIT (phasic DAN release decay)
    dopamine_threshold: float = 0.35     # MODEL_FIT (Dop1R1 phasic burst threshold above tonic KC->DAN baseline)
    eta_ltd: float = 0.14                # HYPOTHESIS (Dop1R1 forward CS->US depression rate)
    eta_ltp_backward: float = 0.0        # HYPOTHESIS (Handler 2019 Dop1R2 backward US->CS potentiation rate; 0 = legacy)
    homeostasis_rate: float = 0.0        # HYPOTHESIS (Turrigiano 2008 / MBON cell-autonomous synaptic scaling; 0 = off)
    eta_unpaired_recovery: float = 0.002 # HYPOTHESIS (slow Dop1R2 recovery on unpaired DA)
    efficacy_min: float = 0.05           # MODEL_FIT (preserve nonzero anatomical floor)
    efficacy_max: float = 1.50           # MODEL_FIT (upper bound on efficacy modulation)
    efficacy_baseline: float = 1.0       # Baseline anatomical synapse weight multiplier
    eligibility_spike_inc: float = 1.0
    dopamine_spike_inc: float = 1.0
    eligibility_cap: float = 5.0
    dopamine_cap: float = 5.0

    def to_dict(self) -> dict:
        return asdict(self)


# Neurotransmitter fast ionotropic sign convention following Eckstein et al. (Cell 2024)
# and Shiu et al. (Nature 2024). Note: dopamine, serotonin, and octopamine are primarily
# metabotropic neuromodulators; in Shiu et al. (2024), excitatory vs inhibitory sign is
# assigned to ACh (+1), GABA (-1), Glut (-1), and modulatory transmitters are tracked explicitly.
NEUROTRANSMITTER_SIGNS: dict[str, int] = {
    "acetylcholine": +1,
    "ach": +1,
    "gaba": -1,
    "glutamate": -1,
    "glut": -1,
    "dopamine": 0,       # Modulatory: drives three-factor plasticity in MB compartments
    "da": 0,
    "serotonin": 0,      # Modulatory
    "ser": 0,
    "octopamine": 0,     # Modulatory
    "oct": 0,
}

# Canonical Mushroom Body compartment valence assignments from optogenetic activation
# studies (Aso et al., eLife 2014b, DOI: 10.7554/eLife.04580; Li et al., eLife 2020).
# PAM (reward) DANs predominantly innervate avoidance-MBON compartments (gamma4, gamma5,
# beta'2, beta2) so reward-induced LTD depresses avoidance -> promotes APPROACH.
# PPL1 (punishment) DANs predominantly innervate approach-MBON compartments (gamma1pedc,
# gamma2alpha'1, alpha2, alpha3) so punishment-induced LTD depresses approach -> promotes AVOIDANCE.
MBON_APPROACH_KEYWORDS: tuple[str, ...] = (
    "MBON05",   # gamma4>gamma1gamma2 (inhibitory; functionally interacts with approach)
    "MBON07",   # alpha1 (glutamatergic/appetitive)
    "MBON08",   # gamma1pedc>alpha/beta
    "MBON09",   # gamma3beta'1 (GABAergic approach)
    "MBON11",   # gamma1pedc>alpha/beta (classic strong approach MBON, Aso et al. 2014b)
    "MBON12",   # gamma2alpha'1 (cholinergic approach MBON, Aso et al. 2014b)
    "MBON13",   # alpha'2
    "MBON14",   # alpha3 (approach/novelty)
    "MBON18",   # alpha2sc (cholinergic approach)
    "MBON19",   # alpha2p3p (cholinergic approach)
    "MBON20",   # gamma1gamma2
    "MBON21",   # gamma4gamma5 (approach)
)

MBON_AVOIDANCE_KEYWORDS: tuple[str, ...] = (
    "MBON01",   # gamma5beta'2a (glutamatergic strong avoidance MBON, Aso et al. 2014b)
    "MBON02",   # beta2beta'2a (glutamatergic avoidance)
    "MBON03",   # beta'2mp (glutamatergic avoidance)
    "MBON04",   # beta'2mp_bilateral (glutamatergic avoidance)
    "MBON06",   # beta1>alpha (glutamatergic avoidance)
    "MBON15",   # alpha'1 (cholinergic avoidance)
    "MBON16",   # alpha'3ap
    "MBON17",   # alpha'3m
)
