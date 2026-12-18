"""Configuration and paths for the scPerturBench Adamson slice."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SPLITS_DIR = REPO_ROOT / "splits"
REPORTS_DIR = REPO_ROOT / "reports"

MODEL_WEIGHTS_DIR = Path("/home/bioarmbox/models/cellgemma/weights")
KG_SENTENCES_PATH = MODEL_WEIGHTS_DIR / "kg_sentences.json"

BIFROST_COMPLETIONS_URL = "http://127.0.0.1:8081/v1/completions"
BIFROST_HEALTH_URL = "http://127.0.0.1:8081/health"
MODEL_ID = "cellgemma/cellgemma-e4b"
BIFROST_API_KEY = "local"
LLAMA_HEALTH_URL = "http://127.0.0.1:8090/health"

ADAMSON_FIGSHARE_URL = "https://ndownloader.figshare.com/files/51510131"
ADAMSON_FIGSHARE_DOI = "10.6084/m9.figshare.28147883"
ADAMSON_ZENODO_RECORD = "14638780"
GEARS_GENE2GO_URL = "https://dataverse.harvard.edu/api/access/datafile/6153417"
GEARS_ESSENTIAL_PERT_GENES_URL = "https://dataverse.harvard.edu/api/access/datafile/6934320"
SCPERTURBENCH_SEED1_RESULTS_URL = (
    "https://raw.githubusercontent.com/bm2-lab/scPerturBench/"
    "63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/"
    "Results/Genetic_perturbation/all_dataset_genetic_seed1.csv"
)

DATASET_NAME = "Adamson"
SPLIT_ID = "adamson_seed1"
SPLIT_SEED = 1
TRAIN_GENE_SET_SIZE = 0.8
VAL_GENE_SET_SIZE = 0.9

GENERATION_TEMPERATURE = 0.7
GENERATION_TOP_P = 0.95
GENERATION_TOP_K = 64
GENERATION_MAX_TOKENS_FULL = 8192
GENERATION_MAX_TOKENS_SMOKE = 1024
STOP_TOKENS = ["<turn|>", "<eos>"]

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# CellGemma decoder task one-hot for mean-global residual task (12 features total:
# 4 sequence features + 8 task features; baseline expression is appended as 13th).
MEAN_GLOBAL_TASK_ONE_HOT: tuple[float, ...] = (0.0,) * 7 + (1.0,)
DECODER_INPUT_DIM = 12
DECODER_HIDDEN_DIMS: tuple[int, ...] = (32, 32, 32)
DECODER_MAX_EXP_ARG = 88.0
DECODER_OVERPREDICTION_ALPHA = 50.0
