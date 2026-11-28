"""Authoritative manifest of publicly available FlyWire v783 biological connectome datasets.

All primary datasets are preserved unmodified in ``digital_drosophila/data/raw/``.
Every entry records its provenance, license, expected byte size, checksum (where published),
and scientific citation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata for a single upstream connectome dataset file."""

    key: str
    filename: str
    url: str
    source: str
    license: str
    expected_size_bytes: Optional[int]
    md5: Optional[str]
    tier: str  # "core", "full_connections", "synapses_3d"
    description: str
    citation: str


FLYWIRE_V783_MANIFEST: dict[str, DatasetSpec] = {
    "proofread_root_ids_783": DatasetSpec(
        key="proofread_root_ids_783",
        filename="proofread_root_ids_783.npy",
        url="https://zenodo.org/api/records/10676866/files/proofread_root_ids_783.npy/content",
        source="Zenodo Record 10676866 (FlyWire v783.0)",
        license="CC-BY-4.0",
        expected_size_bytes=1_114_168,
        md5="e0e6c19732fd8c7a4e39a2d170105421",
        tier="core",
        description="Official NumPy array of all 139,255 proofread FlyWire v783 neuron root IDs.",
        citation="Dorkenwald et al. (2024) Nature 634:124-138; doi:10.5281/zenodo.10676866",
    ),
    "neuron_annotations_783": DatasetSpec(
        key="neuron_annotations_783",
        filename="Supplemental_file1_neuron_annotations.tsv",
        url="https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv",
        source="GitHub flyconnectome/flywire_annotations (v783)",
        license="CC-BY-4.0",
        expected_size_bytes=None,  # Living curated table updated post-Schlegel 2024
        md5=None,
        tier="core",
        description=(
            "Systematic whole-brain neuron annotations for FlyWire v783: flow, super_class, "
            "cell_class, cell_sub_class, cell_type, hemibrain_type, hemisphere side, "
            "top predicted neurotransmitter (top_nt) & confidence, 3D anchor and soma coordinates."
        ),
        citation=(
            "Schlegel et al. (2024) Nature 634:139-152; Matsliah et al. (2024) Nature 634:166-180; "
            "Eckstein et al. (2024) Cell 187:2574-2594"
        ),
    ),
    "neuropil_count_pre_783": DatasetSpec(
        key="neuropil_count_pre_783",
        filename="per_neuron_neuropil_count_pre_783.feather",
        url="https://zenodo.org/api/records/10676866/files/per_neuron_neuropil_count_pre_783.feather/content",
        source="Zenodo Record 10676866 (FlyWire v783.0)",
        license="CC-BY-4.0",
        expected_size_bytes=16_853_770,
        md5="90fcdb42c1ba05ed92820840fa1e6ba0",
        tier="core",
        description="Per-neuron presynaptic synapse counts stratified across all 78 FlyWire neuropil regions.",
        citation="Dorkenwald et al. (2024) Nature 634:124-138; doi:10.5281/zenodo.10676866",
    ),
    "connectivity_783_parquet": DatasetSpec(
        key="connectivity_783_parquet",
        filename="Connectivity_783.parquet",
        url="https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/Connectivity_783.parquet",
        source="GitHub philshiu/Drosophila_brain_model (FlyWire v783 processed connectivity)",
        license="MIT (derived from FlyWire v783 CC-BY-4.0)",
        expected_size_bytes=100_804_642,
        md5=None,
        tier="core",
        description=(
            "Compact Parquet table of directed FlyWire v783 neuronal connections with signed "
            "synapse weights and neurotransmitter polarity prepared for whole-brain LIF simulation."
        ),
        citation="Shiu et al. (2024) Nature 634:210-219; Dorkenwald et al. (2024) Nature 634:124-138",
    ),
    "completeness_783_csv": DatasetSpec(
        key="completeness_783_csv",
        filename="Completeness_783.csv",
        url="https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/Completeness_783.csv",
        source="GitHub philshiu/Drosophila_brain_model (FlyWire v783 neuron index)",
        license="MIT (derived from FlyWire v783 CC-BY-4.0)",
        expected_size_bytes=3_327_347,
        md5=None,
        tier="core",
        description="Neuron completeness index mapping FlyWire v783 root IDs to contiguous simulation indices.",
        citation="Shiu et al. (2024) Nature 634:210-219",
    ),
    "proofread_connections_783": DatasetSpec(
        key="proofread_connections_783",
        filename="proofread_connections_783.feather",
        url="https://zenodo.org/api/records/10676866/files/proofread_connections_783.feather/content",
        source="Zenodo Record 10676866 (FlyWire v783.0)",
        license="CC-BY-4.0",
        expected_size_bytes=852_022_274,
        md5="f48f972d262323a102aed49af1396b8a",
        tier="full_connections",
        description=(
            "Full Zenodo FlyWire v783 proofread edge table (~852 MB) including per-neuropil "
            "synapse counts and average neurotransmitter probabilities (ACh, GABA, Glut, DA, Ser, Oct)."
        ),
        citation="Dorkenwald et al. (2024) Nature 634:124-138; doi:10.5281/zenodo.10676866",
    ),
    "neuropil_count_post_783": DatasetSpec(
        key="neuropil_count_post_783",
        filename="per_neuron_neuropil_count_post_783.feather",
        url="https://zenodo.org/api/records/10676866/files/per_neuron_neuropil_count_post_783.feather/content",
        source="Zenodo Record 10676866 (FlyWire v783.0)",
        license="CC-BY-4.0",
        expected_size_bytes=233_843_050,
        md5="bb5999f10920ade803d9f37097a43a56",
        tier="full_connections",
        description="Per-neuron postsynaptic synapse counts stratified across all 78 FlyWire neuropils.",
        citation="Dorkenwald et al. (2024) Nature 634:124-138; doi:10.5281/zenodo.10676866",
    ),
    "flywire_synapses_783": DatasetSpec(
        key="flywire_synapses_783",
        filename="flywire_synapses_783.feather",
        url="https://zenodo.org/api/records/10676866/files/flywire_synapses_783.feather/content",
        source="Zenodo Record 10676866 (FlyWire v783.0)",
        license="CC-BY-4.0",
        expected_size_bytes=9_492_998_242,
        md5="f8f1b97c9d4b0ea9b4c8b287f6b99091",
        tier="synapses_3d",
        description=(
            "Complete 3D synapse table (~9.49 GB, >50M synaptic clefts) with pre/post coordinates "
            "and per-synapse neurotransmitter prediction scores (Buhmann 2021 + Eckstein 2024)."
        ),
        citation="Buhmann et al. (2021) Nat Methods 18:771-781; Eckstein et al. (2024) Cell 187:2574-2594",
    ),
}
