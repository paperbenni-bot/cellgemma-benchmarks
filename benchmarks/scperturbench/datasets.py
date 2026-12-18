"""Dataset specifications for scPerturBench genetic single-gene slices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import ARTIFACTS_DIR


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    display_name: str
    split_id: str
    figshare_url: str
    figshare_doi: str
    zenodo_record: str
    h5ad_relpath: str
    gz_relpath: str
    reference_dataset_name: str
    modality: str
    modality_caveat: str
    extra_caveats: tuple[str, ...] = ()

    def h5ad_path(self, artifacts_dir: Path | None = None) -> Path:
        base = artifacts_dir or ARTIFACTS_DIR
        return base / self.h5ad_relpath

    def gz_path(self, artifacts_dir: Path | None = None) -> Path:
        base = artifacts_dir or ARTIFACTS_DIR
        return base / self.gz_relpath


ADAMSON = DatasetSpec(
    key="adamson",
    display_name="Adamson",
    split_id="adamson_seed1",
    figshare_url="https://ndownloader.figshare.com/files/51510131",
    figshare_doi="10.6084/m9.figshare.28147883",
    zenodo_record="14638780",
    h5ad_relpath="adamson/Adamson.h5ad",
    gz_relpath="Adamson.h5ad.gz",
    reference_dataset_name="Adamson",
    modality="CRISPRi knockdown",
    modality_caveat=(
        "Adamson is CRISPRi Perturb-seq in K562 cells; CellGemma's genetic prompt "
        "format ('Gene knockdown: <kg sentence>') matches the knockdown modality."
    ),
    extra_caveats=(
        "Adamson is outside CellGemma's 10 named fine-tuning corpora, but K562 is a "
        "cell context seen in CellGemma training; interpret as held-out-perturbation/"
        "assay evaluation rather than fully unseen-context generalization.",
    ),
)

PAPALEXI = DatasetSpec(
    key="papalexi",
    display_name="Papalexi",
    split_id="papalexi_seed1",
    figshare_url="https://ndownloader.figshare.com/files/51510116",
    figshare_doi="10.6084/m9.figshare.28147883",
    zenodo_record="14638780",
    h5ad_relpath="papalexi/Papalexi.h5ad",
    gz_relpath="Papalexi.h5ad.gz",
    reference_dataset_name="Papalexi",
    modality="CRISPR knockout",
    modality_caveat=(
        "Papalexi 2021 is an ECCITE-seq CRISPR knockout screen in THP-1 cells, while "
        "CellGemma's genetic prompt interface only exposes 'Gene knockdown: <kg sentence>'. "
        "We therefore describe all perturbations in the CellGemma knockdown text format; "
        "this modality approximation is a caveat for interpretation."
    ),
    extra_caveats=(
        "Papalexi's allowed GEARS perturbation set is small: 21 target genes after the "
        "default GO/essential-gene filter (14 train / 2 val / 5 test), so fewer than "
        "20 train perturbations exist; all non-test allowed perturbations are generated.",
        "The train-split target MARCH8 is absent from kg_sentences.json; its prompt uses "
        "the explicit fallback text 'Gene knockdown: MARCH8' and is excluded from no "
        "evaluation test set (all 5 test targets have KG sentences).",
    ),
)

FRANGIEH = DatasetSpec(
    key="frangieh",
    display_name="Frangieh",
    split_id="frangieh_seed1",
    figshare_url="https://ndownloader.figshare.com/files/51510113",
    figshare_doi="10.6084/m9.figshare.28147883",
    zenodo_record="14638780",
    h5ad_relpath="frangieh/Frangieh.h5ad",
    gz_relpath="Frangieh.h5ad.gz",
    reference_dataset_name="Frangieh",
    modality="CRISPR knockout",
    modality_caveat=(
        "Frangieh 2021 is a Perturb-CITE-seq CRISPR knockout screen in patient-derived "
        "melanoma cells, while CellGemma only exposes 'Gene knockdown: <kg sentence>'. "
        "Prompts use the knockdown text format; treat modality transfer as an approximation."
    ),
    extra_caveats=(
        "Frangieh's raw h5ad contains three treatment contexts (Control, IFNγ, Co-culture) "
        "for each perturbation. Following the scPerturBench perturbation-genetic scripts, "
        "we pool cells across these conditions: control pseudobulk is computed from all "
        "control cells and each perturbation's ground-truth mean pools its cells across "
        "all three contexts. CellGemma's prompt format has no slot for these treatment "
        "conditions; this context pooling is a benchmark-inherited caveat.",
        "Frangieh has 5093 of 5124 panel genes present in kg_sentences.json and all "
        "selected test/train target genes have KG sentences; prompt parsing drops "
        "tokens outside the 5124-gene benchmark panel.",
    ),
)

DATASETS: dict[str, DatasetSpec] = {
    ADAMSON.key: ADAMSON,
    PAPALEXI.key: PAPALEXI,
    FRANGIEH.key: FRANGIEH,
}


def get_dataset_spec(key: str) -> DatasetSpec:
    if key not in DATASETS:
        raise KeyError(f"unknown dataset key {key!r}; choose from {sorted(DATASETS)}")
    return DATASETS[key]
