# External Benchmark Survey for CellGemma E4B

**Survey date:** 2026-12-18
**Scope:** Which external, reproducible benchmarks are scientifically sensible for
`google/cellgemma-e4b` (model revision `6212145e0131d3744171739ea5232afc6aaa7c76`,
released 2026-12-01), with a fair, leakage-controlled execution plan.
**Status:** Survey written before execution. Execution updates (2026-12-18):
Adamson, Papalexi, and Frangieh seed-1 first slices completed under the
leakage-controlled harness (see `reports/scperturbench_*_seed1.md`); all three
are single-draw adapted-metric slices with train-only decoders, not official
scPerturBench submissions.

CellGemma is a two-stage system:

1. **Stage 1 (LLM):** takes exact prompt template
   (`preamble -> perturbation metadata -> Source: -> Mean Global prediction: -> Target:`)
   and generates ranked residual DEG tokens (`+GENE` / `-GENE`).
2. **Stage 2 (ExpressionDecoder):** dataset-specific small MLP that maps ranked
   residual tokens plus baseline expression to continuous expression/LFC.
   Shipped decoders exist for 13 datasets:
   `tahoe, l1000, emeraldbay, sciplex, nadig/replogle (hepg2, jurkat, k562, rpe1), vcc, norman, parse, dong, tisch`.

Fair evaluation constraints used throughout this survey:

- **Do not use shipped decoders on new-assay or overlapping evaluation data.**
  They were trained on CellGemma's own training partitions and do not transfer
  across assay/normalization changes (model card §5; also confirmed by 2026 audits).
- **Prefer benchmark-defined train/test splits.** Where a benchmark requires a
  decoder, train a fresh decoder **only on the benchmark train split**, with no
  test-condition expression or labels.
- **Evaluate against simple baselines** (control/no-change, mean-shift, and the
  prompt prior supplied to CellGemma), not only a single correlation number.
- **Do not repeat OpenProblems perturbation prediction** (`paperbenni-bot/cellgemma-openproblems`,
  previously negative due to target/output/assay mismatch).

---

## 1. Comparison table

| Benchmark | Task / target | Native fit for CellGemma | Data access, license, size | Labels / splits | Metrics / code | Compute cost (Jetson Orin Q8_0) | Leakage risk | Recommendation |
|---|---|---|---|---|---|---|---|---|
| **scPerturBench** (Wei et al., *Nature Methods* 2026, `bm2-lab/scPerturBench`) | 29 datasets; (a) cellular-context generalization (i.i.d. and o.o.d., 12 datasets); (b) perturbation generalization: genetic single/combo and chemical single/combo (17 datasets). Target: single-cell expression distributions / condition means + DEGs. | **Good.** Single-cell Perturb-seq/chemical screens with baseline controls, perturbation labels, and standard gene symbols. Stage-1 prompt maps directly; Stage-2 needs a new train-only decoder for non-CellGemma datasets. | Figshare/Zenodo, no gating. Cellular: 12 `.h5ad.gz`, **1.91 GB** compressed (`10.6084/m9.figshare.28143422`, `10.5281/zenodo.14607156`). Perturbation: 17 `.h5ad.gz`, **7.49 GB** compressed (`10.6084/m9.figshare.28147883`, `10.5281/zenodo.14638780`). Zenodo files **CC-BY-4.0**; code **GPL-3.0**; optional Podman image 40 GB (CPA-only 12 GB). | **All test labels public** (full expression matrices). Cellular i.i.d.: `iid_test` train/test column in h5ad. Cellular o.o.d.: leave-one-`condition1` (cell context) out. Genetic perturbation: GEARS `simulation` split, 80% train genes, seeds 1/2/3 (+ 50/25/25 combo split). Chemical: `split_ood_multi_task{seed}` column, seeds 1/2/3. | MSE, Pearson Δ (`pearson_distance`), E-distance, Wasserstein, symmetric KL (`log2(x+1)`), Common-DEGs; top-100 and top-5000 DEG subsets (`pertpy.tools.Distance`). Scripts: `Perturbation_generalization/calPerformance_genetic.py`, `calPerformance_chemical.py`, `Cellular_context_generalization/o.o.d./calPerformance.py`. No unified model API; output contract is `result.h5ad` with `Expcategory` = `control/ stimulated/ imputed`. | Small clean single-gene slice (Adamson seed 1): **~2 h** for 15 test perturbations + **~2 h** for 20 train perturbations for decoder = **~4 h** one 8192-token draw; full train decoder **~8–10 h**; 3 seeds ×3. Much larger for full-cell datasets and Replogle-essential (~300+ test genes/seed: >1 day). | **High if using overlapping datasets or shipped decoders.** Direct overlap with CellGemma training: `sciplex3*` (SciPlex 3), `Norman`, `Replogle_K562essential`, `Replogle_RPE1essential`; related K562 screens `Replogle_exp6/7/8` (medium). Non-overlap perturbation datasets: `Adamson`, `Frangieh`, `TianActivation`, `TianInhibition`, `Papalexi`, `Wessels`, `Schmidt` (cell-line contexts like K562 may still appear in CellGemma pretraining/fine-tuning, so call these held-out-perturbation/assay rather than fully novel biology). | **PRIMARY — run now.** Start with Adamson seed 1, then Papalexi seed 1 and Frangieh seed 1, using new train-only decoders and baselines. Skip overlapping datasets as fair tests. |
| **PerturBench** (Wu et al., NeurIPS 2025 D&B, `altoslabs/perturbench`) | 6 curated datasets (Norman19, Srivatsan20/SciPlex3, Frangieh21, McFalineFigueroa23, Jiang24, OP3). Tasks: covariate transfer (cell type/treatment), combination prediction, data scaling/imbalance. Target: predicted perturbed single-cell expression; condition means/LogFC + rank ordering. | **Moderate-good.** Same Perturb-seq/chemical data modalities; needs a custom adapter to output predicted AnnData for `Evaluator`; full-rank metrics are a useful complement. | Hugging Face `altoslabs/perturbench`, **CC-BY-4.0**; code GitHub **BSD-3-Clause**. 7 processed `.h5ad.gz` files total **~26 GB compressed** (Frangieh21 1.05 GB; Srivatsan20 0.41 GB; Norman19 0.40 GB; OP3 3.13 GB; McFaline23 5.55 GB; Jiang24 15.23 GB) + split CSVs (~0.06 GB). Also `lamin.ai/altoslabs/perturbench`. | **All labels public.** Fixed saved split CSVs for Frangieh21/Jiang24/McFaline23/OP3; deterministic generated splits (seed 42; held-out covariate fractions) for Srivatsan20/Norman19. Splits named in README and HF repo. | `Evaluator` class with aggregation × metric pipelines: `average`/`logfc`/`logp`/`var`/`pca_average`/`pca`/`scores` × `cosine`/`pearson`/`rmse`/`mse`/`mae`/`r2_score`/`top_k_recall`/`mmd`, plus optional **rank metrics** (ranking of perturbations; catches mode collapse). Default 6-pipeline recipe in `configs/data/evaluation/default.yaml`. | Frangieh21 fixed split has 23,740 test cells across multiple perturbations (paper held out 70% of perturbations in co-culture treatment; likely ~170 test perturbations → **~17–22 h** per 8192-token draw on Orin; or ~2 h for a 15-perturbation integration pilot). Jiang24/McFaline23 much heavier. | Same as scPerturBench: Norman19 and Srivatsan20 directly overlap CellGemma fine-tuning; Frangieh21/Jiang24/McFaline23/OP3 are outside the 10 named corpora, but cell-line contexts may overlap pretraining. Do not use shipped decoders anywhere. | **SECONDARY.** Legitimate fixed benchmark with useful rank metrics; Frangieh21 is its only small non-overlap dataset, and it duplicates scPerturBench's Frangieh dataset. Run after the scPerturBench slice if a second framework is wanted. |
| **Virtual Cell Challenge (VCC) 2026** (`virtualcellchallenge.org`, `ArcInstitute/cell-eval2`) | Closed zero-shot challenge: predict CRISPRi knockdown responses in 6 unseen human cell lines (validation: Cal-33, HeLa, Jurkat; test: AC16, MOLM13, U-87MG), 300 target genes/context, 18,533 genes, 10x Flex + Ultima UG100. Target: raw-count single-cell matrix (400 cells × 300 perturbations × 3 contexts = 360,000 cells). | **Moderate conceptually** (CRISPRi knockdown + baseline control cells matches CellGemma's genetic modality), **but not direct:** requires synthetic single-cell raw counts and an external new-assay decoder; CellGemma outputs ranked residual tokens, not count matrices. Shipped `vcc` decoder is for 2025 H1 hESC, not 2026 Flex lines. | Challenge closed 2026-11-05; winners announced 2026-11-19. **Ground truth (validation/test labels), reference anchors, and scored data are NOT public as of 2026-12-18** (paper: withheld; annotate.bio lists dataset as “not yet public”). Only control bundles via account/API key: validation controls ~630 MiB, final controls ~615 MiB (`vcc-cli` PyPI; 18,400 NGT cells/context from 46 guides). 2025 data (H1 hESC, train/val/test) is public via Arc Virtual Cell Atlas, **CC0**. | Validation/test **labels withheld**; scoring server-side only, final phase blind; no local scoring reference bundle. 2026 panel excluded targets of Replogle/Nadig essential screens (to prevent carry-over), but label access is the blocker. | `cell-eval2` (MIT code) VCC 2026 preset: 6 anchored metrics — PDS cosine, unbiased capped MSE, DE direction fidelity, DE direction reach, DE significance Jaccard, DE LFC NMAE; 0 = cell-context mean, 1 = split-half replicate. Submission validation via `vcc prep`/`vcc submit`; single `.vcc` file. | Not runnable locally without labels. Submission generation would itself require 360,000 predicted cells × 18,533 genes (sparse, ≤1M counts/cell), far beyond a local single-model Stage-1 run without a full cell generator. | **High / blocked.** Shipped `vcc` decoder was trained on 2025 VCC H1 hESC data; 2026 is a different assay/cell context (10x Flex, six lines) and model card says decoders do not transfer across assays. Also CellGemma trained on 2025 VCC and Replogle/Nadig screens. | **SKIP for now (blocked).** Revisit only if Arc releases 2026 ground truth/reference bundles or next challenge provides labels; not actionable on 2026-12-18. |
| **VCC 2025** (older VCC) | Same-context H1 hESC CRISPRi: train 150 genes, val 50, test 100; predict held-out perturbation responses in same cell line (3' scRNA-seq). | Moderate; CellGemma's `vcc` decoder and 2025 `VCC` benchmark setting are built on this exact dataset. | Public since 2025 via Arc Virtual Cell Atlas, **CC0**; ~33 GB raw files (`adata_Training/Validation/Test.h5ad` + gene/pert files). | All labels public, including 100 test genes. | VCC 2025 metrics (PDS L1, MAE, DE overlap) via `cell-eval`/`cell-eval2` v1 profile. | Could be run (~100 test genes × generation), but already reported by CellGemma authors (Pearson Δ 0.156 ± 0.016 vs 0.108 MS); not independent. | **High for independence:** CellGemma fine-tuned on VCC 2025 training split and evaluated/reported on VCC 2025 test split; shipped `vcc` decoder was trained on that training partition. | **SKIP (redundant / sanity only).** Useful at most to verify local serving reproduction, not as external evidence. |
| **OpenProblems perturbation prediction / KaggleCrossCell / KaggleCrossPatient** | Dense `clipped_sign_log10_pval` significance matrices (5,317 genes × cell type × compound); pseudobulk/cell-type level. | **Poor** (target, output, assay mismatch; no PBMC decoder matched). Already run by this project. | Public Kaggle/OpenProblems; also included as two cellular-context datasets in scPerturBench. | Public labels/splits; previously used. | OpenProblems metrics; previous run negative. | Negative result already obtained. | High mismatch + prior negative. | **SKIP — do not repeat.** |
| **CellGemma own 32-split protocol** (technical report) | 10 public datasets, 32 held-out settings (unseen pert./cell/MoA/donor/cell line/combo/treatment; TISCH2 within/cross study). Target: Pearson Δ, DEG R²/overlap, MMD, Wasserstein, etc. | **Exact native** (same model/decoders/format), but **in-domain** and not independently split-verified. | Report PDF (`storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf`, DOI `10.64898/2026.12.02.770332`); HF model repo has weights/decoders/`controls_sample.json`/`kg_sentences.json`, **no official split manifest or eval code** (HF discussion #1 unanswered). Independent reproduction `ingenix/cellgemma-reproduction` (Apache-2.0) provides code + split JSON (7 exact, 9 eqm6_locked, 9 eqm6_partial, 7 proxy); raw upstream data **1.1–315 GB per dataset** (Tahoe ~315 GB, Parse 212 GB, LINCS 70–110 GB). | Splits partly undocumented; reproduction recovers entities via NNLS inversion of `mean_delta_global.json`; shared-control caveats in Tahoe, LINCS, small Dong/Parse contexts. | Paper metrics (Pearson Δ, DEG R²/overlap/PR/ROC-AUC/direction, MMD, Wasserstein) + cell-eval. Reproduction artifacts include Pop Δ/Pair Δ/Prior m16/UB_sh and diagnostics. | One small setting (e.g., Norman both-genes-unseen, 10 test conditions) is ~1 h generation after ~1 GB download; full 32 settings is weeks of Orin time and downloads >600 GB. | **High for an external claim** (in-domain; decoders trained on training partitions; split reconstruction imperfect; upstream archive mismatches; reproduction found 35.2% decoder wrong-sign outputs and official decoding trailing prompt prior under Pair Δ). | **SKIP as primary; optional tiny sanity/leakage check only.** Useful to validate local pipeline/decoder quirks, not as independent benchmark. |
| **scPerturb** (Peidli et al., *Nature Methods* 2024) | Harmonized database of perturbation scRNA-seq datasets (44+ datasets, multiple modalities). | Data resource, not a fixed benchmark. | Zenodo `10.5281/zenodo.10044268`; dataset-specific licenses; h5ad files. | No benchmark-defined train/test splits/metrics. | No standard evaluation harness. | Only relevant to build custom splits. | Depends on source datasets; many overlap CellGemma training. | **SKIP as standalone benchmark**; use only as data source for a new custom slice if needed. |
| **PertDiffBench** (Song et al., 2026; NeurIPS 2025 workshop) | Diffusion-model benchmark; 11 tasks (known condition, cross cell type/species, unseen MOA, temporal, noise, encoder) across 8 datasets (Kang IFN-β, sci-Plex, Ramaiahgari, sci-fate, Hagai species). Target: single-cell expression distribution. | **Low** — designed for diffusion/VAE baselines; CellGemma is not a diffusion model and would need a custom adapter; datasets mostly cytokine/chemical/cross-species, small gene panels (e.g., 1,000–3,000 HVG). | GitHub `ZijunSong/PertDiffBench`; data download instructions; no clear top-level license on repo metadata (as of 2026-12-18); smaller datasets. | Task-specific train/test h5ad files; labels public. | MAE, Pearson Δ, top-k DEG Pearson, MMD, energy distance; baseline comparison. | Small per task (~minutes-hours for CellGemma on 1k–3k genes if adapter written). | Kang/sci-Plex overlap CellGemma training corpora (`parse`/`dong`? Kang is separate PBMC IFN dataset; sci-Plex is SciPlex 3 overlap); small gene panel mismatch. | **SKIP / low priority.** Workshop-stage and diffusion-focused; not a good primary test of CellGemma's native capability. |
| **scArchon** (Radig et al., *Genome Biology* 2026) | Snakemake benchmarking platform; 6 small datasets (Kang, H. Poly, TCDD, Species, Glioblastoma, IFN-α), chemical/infection perturbagen; 9 VAE/OT tools. Target: predicted single-cell state across unseen covariate folds. | **Low-moderate** — non-genetic perturbations only; mostly mouse/chemical/infection data; no CRISPRi. Could test CellGemma chemical/cytokine heads but datasets largely outside its decoders. | GitHub `hdsu-bioquant/scArchon`, Docker images; data public via paper links. | Covariate leave-one-out folds defined in pipeline; labels public. | R² top HVG, Wasserstein, t-test score, top-20 DEG overlap, GO enrichment overlap; composite rank. | Small data, but containers/tools; CellGemma adapter would need prompt/decoder work. | Overlap with CellGemma: TCDD? (not in 10), Kang (PBMC IFN, similar to Parse/Dong but not same), sci-Plex not in its 6; moderate. | **SKIP / low priority.** Designed for chemical/infection VAE tools; weak fit to CellGemma's perturbation scope and no genetic CRISPRi. |
| **scDrugPerturb-Bench** (Li et al., bioRxiv 2026-08-19, v2) | Mechanism-annotated chemical drug benchmark: 181 datasets, 423 cases, 717 key genes, 2.5M cells, 101 drugs; 10 splits; Mechanism Fidelity Score + expression metrics. Target: drug-response signatures/pathway direction. | **Moderate** for chemical branch; literature-curated mechanism genes are valuable, but huge and chemical-only; data/code availability not yet verified as a turnkey package (preprint). | Preprint `10.64898/2026.08.19.745729`; check code/data release before use. | Ten splits spanning OOD drug/cell/tissue/pair/source; labels public per paper (availability needs verification). | 7 expression-similarity + 6 mechanism-fidelity metrics. | Large (181 datasets, 2.5M cells). | Chemical training overlap possible with CellGemma's 4 drug screens; need held-out/assay-matched subsets. | **WATCH / low priority now.** Interesting mechanism metric; revisit after primary slice if chemical mechanism fidelity becomes the question. |

*Access date for all web links/DOIs in this document: 2026-12-18.*

---

## 2. Prioritized recommendation

### Run now (primary): scPerturBench, perturbation-generalization genetic single-gene track

**Why:** It is a peer-reviewed, maintained benchmark (Nature Methods 2026) with
public preprocessed `.h5ad` files, public all-label ground truth, fixed
seeds/splits, and a defined evaluation codebase. Its perturbation-generalization
track matches CellGemma's native task exactly (baseline cell expression +
perturbation -> predicted perturbation response). Crucially, it contains
multiple datasets **outside CellGemma's 10 fine-tuning corpora** where we can
train a fresh decoder on the fine-tuning split and obtain a genuinely new
perturbation/assay evaluation without using shipped decoders.

**First datasets (in order):**

1. **Adamson** (K562 CRISPRi Perturb-seq; seed 1; **15 test perturbations**;
   369 MB compressed). Best native fit: CRISPRi knockdown in human K562, input
   prompt uses `Gene knockdown: <kg_sentences.json[GENE]>`; clean non-overlap
   dataset programmatically (not in CellGemma's 10 datasets). This is the
   first execution slice below.
2. **Papalexi** (THP-1 CRISPR KO; seed 1; **5 test perturbations**; 108 MB).
   Tiny, cheap replication/smoke; assay is CRISPR KO rather than CRISPRi, record
   that caveat; still non-overlap perturbation dataset.
3. **Frangieh** (patient-derived melanoma CRISPR KO; seed 1; **31 test
   perturbations**; 669 MB). Larger, includes treatment context (`none`,
   `IFNγ`, `co-culture`); non-overlap; also the bridge dataset to PerturBench.

**Avoid as fair external tests:** `sciplex3*` (SciPlex3 in CellGemma training),
`Norman` (in training), `Replogle_K562essential` / `Replogle_RPE1essential`
(in training), and `Replogle_exp6/7/8` (K562-related screens; use only as
secondary/leakage-flagged comparisons). Avoid the huge Replogle essential
screens as a first slice (~300 test genes/seed; >1 day generation per draw).

### Run second (secondary): PerturBench, covariate-transfer on Frangieh21

**Why:** It is a true fixed benchmark (NeurIPS 2025 D&B) with a persistent
`Evaluator`, fixed public splits, and rank-based metrics that complement
scPerturBench's distribution/DEG metrics. Its cleanest non-overlapping dataset
is **Frangieh21** (1.05 GB), but that duplicates the scPerturBench Frangieh
dataset with a different split (treatment-context transfer vs unseen-gene
split), and its official test split is much larger/more expensive (~23,740
test cells; likely ~170 test perturbations, ~17–22 h per 8192-token draw).
Therefore: **run scPerturBench Adamson first; only run PerturBench Frangieh21
afterward if a second framework is actually needed.** If budget is tight, add
Frangieh seed 1 to scPerturBench instead (same biological dataset, 31 vs ~170
test perturbations, ~5× cheaper) and optionally apply PerturBench rank metrics
to the same predictions as a diagnostic.

### Skip / do not prioritize now

- **VCC 2026:** closed; ground truth, reference anchors and scored data are
  **not public** as of 2026-12-18; only account-gated control `.h5ad` bundles;
  no local scoring possible. Shipped `vcc` decoder is for 2025 H1 hESC/old
  assay, not 2026 Flex lines.
- **VCC 2025:** public, but CellGemma authors already trained/evaluated on its
  official train/test split; reproducing it is at most a local serving sanity
  check, not independent evidence.
- **OpenProblems:** already run negative; do not repeat.
- **scPerturb / scArchon / PertDiffBench / scDrugPerturb-Bench:** not
  appropriate first tests (resource, low fit, diffusion/workshop scope, or
  unverified chemical-only data release).
- **Full CellGemma 32-split protocol:** no official split manifest/eval code;
  in-domain; data footprint enormous; independent reproduction has caveats.
  Optional single-setting sanity check only.

---

## 3. Detailed benchmark findings

### 3.1 scPerturBench

- **Paper:** Wei et al., “Benchmarking algorithms for generalizable single-cell
  perturbation response prediction,” *Nature Methods* **23**, 451–464 (2026),
  published online 2025-12-11, DOI `10.1038/s41592-025-02980-0`.
- **Code:** <https://github.com/bm2-lab/scPerturBench> (pinned commit for this
  survey: `63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77`, 2026-10-22; GPL-3.0).
  Note the README warning: CPA genetic results were retracted due to test-cell
  leakage and have been removed from current summaries; use corrected scripts.
- **Data:** Figshare cellular `10.6084/m9.figshare.28143422` (12 files,
  1.91 GB), Figshare perturbation `10.6084/m9.figshare.28147883` (17 files,
  7.49 GB); Zenodo mirrors `10.5281/zenodo.14607156` and
  `10.5281/zenodo.14638780` (CC-BY-4.0). Podman image 40 GB (full) / 12 GB
  (CPA-only), optional.
- **Scenarios:**
  - **Cellular context generalization:** 12 datasets. i.i.d. uses the
    `iid_test` train/test cell split already stored in each h5ad; o.o.d. holds
    out each `condition1` (cell context) in turn and trains on the other
    contexts.
  - **Perturbation generalization — genetic:** 9 single-perturbation datasets
    and 4 combinatorial datasets. Split is generated by GEARS
    `PertData.prepare_split(split='simulation', seed=s, train_gene_set_size=0.8)`
    for seeds 1, 2, 3; combinatorial datasets further split double perturbations
    50% train / 25% test / 25% validation.
  - **Perturbation generalization — chemical:** single and combinatorial
    SciPlex3 variants (`sciplex3_A549`, `sciplex3_K562`, `sciplex3_MCF7`,
    `sciplex3_comb`), using precomputed `split_ood_multi_task{seed}` columns
    (single: `train`/`ood`; combo: 50/25/25 train/test/val).
- **Dataset list and overlap with CellGemma's 10 fine-tuning datasets:**

| scPerturBench dataset | Size (compressed) | CellGemma overlap / leakage status |
|---|---:|---|
| Cellular: `sciplex3` | 27.5 MB | **Direct overlap** (SciPlex 3); avoid fair test |
| Cellular: `Afriat`, `crossSpecies`, `TCDD`, `crossPatient`, `Haber`, `McFarland`, `Parekh`, `kangCrossCell`, `kangCrossPatient` | 19.9–886.9 MB each | Not in CellGemma's 10 fine-tuning corpora; mostly immune/species/chemical/infection context; possible pretraining unperturbed overlap |
| Cellular: `KaggleCrossCell`, `KaggleCrossPatient` | 77.7 / 83.4 MB | OpenProblems-derived; previously negative task/mismatch; avoid |
| Genetic single: `Adamson` | 369.1 MB | **Clean** (not in CellGemma 10; K562 context seen); 15 test perturbations/seed |
| Genetic single: `Frangieh` | 669.4 MB | **Clean** dataset (not in CellGemma 10); 31 test perturbations/seed |
| Genetic single: `Papalexi` | 108.4 MB | **Clean** (not in CellGemma 10); 5 test perturbations/seed |
| Genetic single: `TianActivation`, `TianInhibition` | 136.7 / 263.4 MB | **Clean** datasets (human neurons; not in CellGemma 10); 19 / 36 test perturbations/seed |
| Genetic single: `Replogle_exp7`, `Replogle_exp8` | 236.9 / 163.1 MB | Related K562 screens (Replogle 2020; not named corpora, but K562 and overlapping lab lineage); medium leakage risk |
| Genetic single: `Replogle_K562essential`, `Replogle_RPE1essential` | 2415.4 / 1458.0 MB | **Direct overlap** (Replogle 2022 essential screens used by CellGemma `k562`/`rpe1`); avoid fair test |
| Genetic combo: `Norman` | 494.4 MB | **Direct overlap** (CellGemma Norman); avoid fair test |
| Genetic combo: `Wessels` | 97.3 MB | Clean dataset (Cas13 Perturb-seq); combo/test split complex; later |
| Genetic combo: `Schmidt` | 254.7 MB | Clean dataset (primary T-cell CRISPRa/i); later |
| Genetic combo: `Replogle_exp6` | 121.7 MB | Related K562 combinatorial screen; medium risk |
| Chemical: `sciplex3_A549`, `sciplex3_K562`, `sciplex3_MCF7`, `sciplex3_comb` | 94.2–285.5 MB | **Direct overlap** (SciPlex3); avoid fair test |

- **Input/output format expected by the benchmark:**
  - Each dataset is an `.h5ad` with 5,000 HVGs, normalized (`normalize_total(1e4)` + `log1p`),obs metadata (`condition1`/`condition2` for cellular context; `perturbation`/`condition` for perturbation datasets; `control` label; `Expcategory` added by method outputs).
  - Methods write `result.h5ad` (or `<perturb>_imputed.h5ad`) containing
    `Expcategory` in {`control`, `stimulated`, `imputed`}; ground-truth test
    cells are `stimulated`; predicted cells are `imputed`; evaluator compares
    distributions and DEG sets using `pertpy.tools.Distance`.
  - `calDEG` generates `DEG_hvg5000.pkl` with per-perturbation t-test rankings
    (`pvals_adj`, `foldchanges`, `scores`); evaluation uses top 100 and top
    5000 DEG subsets.
- **Metrics:** `mse`, `pearson_distance` (PCC-Δ), `edistance`,
  `sym_kldiv` (`log2(x+1)`), `wasserstein`, and Common-DEGs (`DEG_score`);
  results tables also include `ac_score`. Results CSVs are committed in
  `Results/` and can be used to verify our adapter reproduces baseline numbers
  (e.g., `baseReg`/`baseMLP`/`trainMean` on Adamson seed 1).
- **Plugging in CellGemma:** there is no unified model API. The minimal adapter
  should:
  1. Build prompts from benchmark control cells (control means or sampled
     control cells) and perturbation names using the exact CellGemma prompt
     template; use `Gene knockdown: <kg_sentences.json[target]>` for genetic
     tests and `Drug name / Drug SMILES / Concentration: ...` for chemical.
  2. Call Bifrost (`http://127.0.0.1:8081/v1/completions`, model
     `cellgemma/cellgemma-e4b`) with the exact Gemma 4 turn wrapper,
     `temperature=0.7`, `max_new_tokens=8192` for official comparisons; parse
     `+GENE/-GENE` with deduplication/rank preservation.
  3. Write predicted means/distributions into `result.h5ad` in the exact
     `Expcategory` contract (or separate outputs plus a small scorer adapting
     `calPerformance_genetic.py`). `calPerformance_genetic.py` has hard-coded
     `/home/project/Pertb_benchmark/DataSet2` paths, so either mirror that
     layout or port the 6 metric calls into our own scorer and cross-check
     against a baseline row.
- **Leakage/fairness:** **do not** use the released CellGemma decoders or
  `mean_delta_global.json` for external datasets; fit any decoder and the
  prompt mean-shift prior strictly from the train split. Even non-overlap
  datasets may share cell-line contexts with CellGemma's pretraining/Tahoe
  fine-tuning; report this as held-out perturbation/assay evaluation rather
  than claiming unseen cell-line generalization. Report the token-level and
  decoded-gene stability (multiple seeds) because audits show stochasticity and
  decoder sign issues.

### 3.2 Virtual Cell Challenge 2026 and older VCC

**Status on 2026-12-18:** **2026 VCC is finished and blocked for local
evaluation.**

- Timeline: validation data/live leaderboard opened 2026-08-20; final test
  set released 2026-10-22; final submissions closed 2026-11-05; winners
  announced 2026-11-19.
- Task: zero-shot CRISPRi knockdown prediction in six unseen cell lines
  profiled with 10x Flex + Ultima UG100. Validation lines Cal-33 (head/neck
  SCC), HeLa (cervical adenocarcinoma), Jurkat (T-cell leukemia); final test
  lines AC16 (cardiomyocyte), MOLM13 (AML), U-87MG (glioblastoma). Per context:
  300 perturbation targets (129 shared between validation and test panels),
  18,533-gene axis, 400 cells per perturbation; controls 18,400 cells from 46
  non-targeting guides. No training set was released; participants could use
  any public/private data.
- Submission: one `.vcc` file with raw integer counts, 300 × 400 × 3 =
  360,000 cells (max 1e6 counts/cell; density cap 4.75e9 entries; no control
  cells). Scored server-side with `cell-eval2` VCC 2026 preset: six metrics
  (`pds_cosine`, `expr_mse_unbiased_capped_norm`,
  `de_wilcoxon_direction_fidelity_yield_raw`,
  `de_wilcoxon_direction_reach_raw`, `de_wilcoxon_sig_jaccard`,
  `de_wilcoxon_lfc_nmae`), anchored 0 = context mean response, 1 = replicate
  split-half; target genes excluded; final phase blind. `vcc-cli` (PyPI)
  requires a challenge account/API key; controls bundles ~630 MiB validation,
  ~615 MiB final.
- **Data/labels availability:** Truth tables and reference anchor bundles are
  **not released** (Arc: measurements withheld as ground truth; annotate.bio
  lists the dataset “not yet public”; wrap-up only points to the Arc Virtual
  Cell Atlas, which currently lists 2025 data). Therefore **no honest local
  scoring is possible** right now; only controls can be downloaded (and only
  with challenge credentials).
- **Relation to shipped `vcc` decoder and leakage:** CellGemma's `vcc`
  decoder and fine-tuning split come from the **2025 VCC H1 hESC** CRISPRi
  dataset (3' single-cell assay, same cell line). The 2026 data are different
  cell lines and a different probe-based Flex assay; model card §5 explicitly
  says decoders do not transfer across assays/normalization. The 2026 panel
  also excluded targets of the four Replogle/Nadig essential screens to prevent
  carry-over, but CellGemma was trained on those screens plus 2025 VCC; any
  attempt to score 2026 via shipped decoder would be invalid. Even with labels,
  a new cross-assay decoder or count-level generator would be required.
- **Older VCC:** VCC 2025 data are now public via Arc Virtual Cell Atlas
  (CC0; train/val/test including 100 test perturbations). CellGemma's report
  used exactly this 2025 test split (`VCC Unseen gene KD`, Pearson Δ 0.156)
  and trained its `vcc` decoder on the 2025 training partition; re-running is
  a reproduction/sanity check, not independent evidence. VCC 2025's older
  metrics also have documented shortcut issues (fixed in cell-eval2 VCC 2026).
- **Recommendation:** **skip now.** Monitor Arc Virtual Cell Atlas / VCC site
  for a 2026 ground-truth/reference release; revisit only if labels become
  public and a count-level CellGemma adapter can be built. Not a first
  benchmark.

### 3.3 PerturBench

- **Paper/code:** Wu et al., “PerturBench: Benchmarking Machine Learning Models
  for Cellular Perturbation Analysis,” NeurIPS 2025 Datasets & Benchmarks;
  arXiv `2408.10609` (v4, 2025-10-24). Code:
  <https://github.com/altoslabs/perturbench> (commit
  `c84038bc1ea409aa54f3832cfa6f34f5059adf0c`, 2026-08-10; BSD-3-Clause).
  Lamin lineage re-curation blog 2026-05-12:
  <https://blog.lamin.ai/perturbench>.
- **Is it a fixed benchmark or a framework?** Both: a modular model-development
  framework **and** a fixed set of curated datasets/splits/metrics with public
  leaderboard-style results. Not merely a resource like scPerturb.
- **Datasets/tasks/splits:** 6 curated datasets (Norman19, Srivatsan20
  SciPlex3, Frangieh21, McFalineFigueroa23, Jiang24, OP3) on Hugging Face
  `altoslabs/perturbench` (CC-BY-4.0); ~26 GB compressed total; fixed split
  CSV files publicly included for Frangieh21/Jiang24/McFaline23/OP3 and
  deterministic splitter configs (seed 42) for Srivatsan20/Norman19. Tasks are
  covariate transfer (cell type/treatment), combination prediction, data
  scaling and imbalance. All labels available. Metrics are configurable
  aggregation × distance pipelines plus optional rank metrics; `Evaluator`
  class accepts predicted AnnData for custom models.
- **Fit/leakage:** Same overlap map as scPerturBench: Norman19 and Srivatsan20
  overlap CellGemma training; Frangieh21 is the smallest clean non-overlap
  dataset, but is also in scPerturBench; Jiang24 (15 GB) and McFaline23
  (5.55 GB) are heavy; OP3 (3.1 GB) is chemical/OpenProblems-adjacent.
- **Recommendation:** **secondary.** Use Frangieh21 saved split if a second
  framework is wanted; otherwise skip and focus on scPerturBench.

### 3.4 Other open benchmarks/frameworks

- **scPerturb** (`projects.sanderlab.org/scperturb`, Zenodo
  `10.5281/zenodo.10044268`): harmonized resource of 44+ perturbation datasets,
  not a fixed benchmark with splits/metrics; useful as a data index only.
- **PertDiffBench** (Song et al., bioRxiv 2026-06-13, DOI
  `10.64898/2026.06.13.732013`; GitHub `ZijunSong/PertDiffBench`): NeurIPS
  2025 workshop benchmark for diffusion models; 11 tasks / 8 datasets
  (Kang, sci-Plex, Ramaiahgari, sci-fate, Hagai species). Low fit for
  CellGemma; small HVG panels and diffusion-specific baselines.
- **scArchon** (Radig et al., *Genome Biology* 27:162, 2026-05-12;
  `hdsu-bioquant/scArchon`): Snakemake/Docker platform for 9 non-genetic
  perturbation tools on 6 small datasets (Kang, H. Poly, TCDD, Species,
  Glioblastoma, IFN-α). Mostly chemical/infection/mouse contexts; low fit to
  CellGemma's CRISPRi/Perturb-seq focus.
- **scDrugPerturb-Bench** (Li et al., bioRxiv 2026-08-19 v2,
  `10.64898/2026.08.19.745729`): 181 chemical datasets / 423 mechanism-annotated
  cases / 2.5M cells; introduces Mechanism Fidelity Score. Potentially useful
  for mechanism-aware chemical evaluation later, but chemical-only and data/code
  packaging should be verified before investing.
- **OpenProblems / KaggleCrossCell / KaggleCrossPatient:** already evaluated
  negatively in `cellgemma-openproblems`; do not repeat.

### 3.5 CellGemma's own 32-split protocol

- **Where:** Technical report PDF
  <https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf>
  (DOI `10.64898/2026.12.02.770332`); HF model repo
  <https://huggingface.co/google/cellgemma-e4b> contains only weights,
  tokenizer, 13 decoders, `controls_sample.json`, `kg_sentences.json`.
  **No official split manifest JSON/CSV or benchmark evaluation code is
  published**; HF discussion #1 requests exact held-out IDs and remains
  unanswered by Google (community has posted an independent reconstruction).
- **Independent reproduction:** HF model
  `ingenix/cellgemma-reproduction` (Apache-2.0; code + frozen split manifest
  only, no data/weights): reconstructs all 32 settings with provenance
  **7 exact** (entities named verbatim in report), **18 recovered via NNLS
  inversion** of `decoders/*/mean_delta_global.json` (9 `eqm6_locked`, 9
  `eqm6_partial`), and **7 proxy** deterministic holdouts. It includes dataset
  builders for all 10 upstream sources (raw sizes: Norman 1.1 GB, Dong 2.6 GB,
  SciPlex3 3.0 GB, TISCH2 11 GB, Nadig/Replogle 19 GB, VCC 33 GB, EmeraldBay
  54 GB, LINCS 70–110 GB, Parse 212 GB, Tahoe ~315 GB). Reported results on
  H100: `Pop Δ` 0.285 vs `Prior m16` 0.254; `Pair Δ` official decoding 0.351
  vs prior 0.360 (15/32 wins); 35.2% decoder wrong-sign rate; known shared
  control pools and upstream archive mismatches for Tahoe/EmeraldBay/LINCS/TISCH.
- **Is it worth running?** Not as a primary external benchmark: it is
  in-domain (CellGemma trained on all 10 datasets, decoders on training
  partitions), split manifests are unofficial/reconstructed, and data costs are
  huge. It is useful as a **local sanity/leakage check** (e.g., reproduce one
  exact small setting after the primary external slice; check prompt formatting
  and decoder behavior; document wrong-sign/prior-tracking behavior). Do not
  download Tahoe/Parse/LINCS for this purpose.

### 3.6 Recent independent audits/preprints (2026)

All below are independent of Google DeepMind and were accessed 2026-12-18.

| Audit / preprint | Scope & key finding | Implication for our benchmark plan |
|---|---|---|
| **Pham et al., “Mechanistic out-of-distribution audit of static-prior anchoring and post-hoc calibration in CellGemma”** (bioRxiv `10.64898/2026.12.06.771668`, v2 2026-12-14; code `github.com/phamlam25/CellGemma-OOD-Audit`) | Preregistered OOD audit across 5 human cohorts (225,517 cells, 63 units): KOLF2.1J iPSC CRISPRi, GSE292402 pancreatic, GSE165897 ovarian, GSE205506 CRC, Tabula Sapiens. Two-stage CellGemma is statistically indistinguishable from its static `Mean_Global_Prior` (Spearman r 0.0642 vs 0.0640), trails population mean-shift (−0.1435) and Geneformer (−0.1540), has low two-draw self-consistency (token Jaccard 0.1121), hallucinates null effects (L2 2.0088 on Noisy_Null) and Stage-2 prior anchoring masks Stage-1 collapse. | Include prompt-prior and mean-shift baselines; evaluate inert/weak perturbations; report stochastic stability; do not trust shipped decoders OOD; train new decoder only on matched train data. |
| **Dong et al., “Dose moves the output, not the accuracy: a pre-registered in-domain test of a cell-perturbation foundation model”** (bioRxiv `10.64898/2026.12.16.774690`, v2 2026-12-17) | In-domain `tahoe`/A549 test: 40 L1000 GSE70138 compounds × 6 concentrations (0.04–10 µM), 546 runs. Concentration field changes predictions strongly (mean Jaccard 0.112 across 0.04→10 µM vs 0.602 across seeds) but dose-matching advantage over other doses is ~0.0023 (95% CI −0.0024–0.0071; p=0.145); measured z-score AUC ~0.515 flat across dose. | Concentration token is not calibrated as a dose; if we evaluate chemical screens, stratify/report dose and do not claim dose accuracy from Stage-2 decoder alone. Genetic first slice avoids this issue. |
| **Rocha-Gomes, “Benchmark Shortcuts, Literature Bias, and Clinical Confounding in Virtual-Cell Foundation Models”** (bioRxiv `10.64898/2026.12.06.771718`; code `github.com/jonugos/virtual-cell-audit`) | Forensic audit of published tables, 13 decoders, KG, 1,250 live 4-bit cells: 79.39% of reported gain over direct MLP is formulation asymmetry (split-specific prior 70.9% + α=50 shrinkage 8.5%), not 4.5B backbone; pre-filtering weak perturbations inflates inert FP-DEGs 12.4–52.7×; KG 93.4% relies on PubMed text mining with hub vs dark-genome cliff (r 0.457 vs 0.178); TISCH2 clinical pairs confounded (74.8% non-longitudinal surrogates); 4-bit CellGemma tracks prior and has 35% wrong-sign decoder issues in independent reconstruction. | Always report equal-prior baselines (prompt prior, mean shift, control); include unfiltered/inert conditions and DEG/rank metrics; do not trust TISCH clinical claims; use robust ground truth and leakage checks. |
| **Dong et al., “How the ground truth is defined decides the verdict on a cell-perturbation foundation model”** (bioRxiv `10.64898/2026.12.04.771352`, v1 2026-12-05) | Reproductive toxicology domain (mouse Sertoli Invs KO; PFAS study; 19 local inferences). Same predictions score 0.312/0.743/0.528 across three seeds under pre-specified definition; matched perturbation below control mean under 3 definitions; 68–87% of predicted down genes are input top-expressed genes (input echo); threshold and seed dominate. | Report threshold, evaluable gene count, multiple negative/inert controls, and multi-seed stability; do not report a single correlation/threshold score. |
| **Lee, “Rank correlation conceals the numerical instability of gene lists reported by virtual-cell models”** (bioRxiv `10.64898/2026.12.05.771555`, v2 2026-12-08) | Changing numerical precision leaves rank correlation >0.94 in every input cell while named gene sets change: Jaccard ~0.30 on motor-neuron inputs, ~0.52 on K562; linear baseline unaffected; half-precision fails for Gemma 4 models. | Evaluate named-gene overlap/DEG metrics and repeated draws; do not rely on rank correlation alone; keep model precision fixed/recorded (our Q8_0/bf16 distinction). |
| **Zahran, “Auditing CellGemma for Cancer Persister Pre-Sensitization: OOD Generalization Limits, SMILES Name-Blinding, and Trimetazidine Profiling”** (alphaXiv `2612.cellgemma-cancer-persister-trimetazidine-audit`, 2026-12-12) | 21-drug A549 Tahoe screen, 108 runs: in-distribution controls separate, but unseen pan-HDAC inhibitor Vorinostat collapsed (+0.05 vs Belinostat +6.21); unseen trimetazidine signal survived SMILES-only name blinding (Jaccard 0.563), suggesting structure-driven inference; large OOD clf. | Reinforces unseen-compound split and name-blinding/structure checks; relevant if we add chemical tests later. |
| **Mukhatyar, “Evaluating the Migration–Myelination Trade-Off Hypothesis and Zero-Shot Calibration Boundaries in Peripheral Nerve Repair with CellGemma”** (engrXiv `10.31224/8981`, 2026-12-10) | Primary Schwann/macrophage retrospective case study; 900 draws; conditioned K562 prior caused cross-lineage leakage (mitigated with Δ̄=0); CRISPRa/CRISPRi self-knockdown failures and negative-mean comparator calibration issues. | Confirms disease/cell-type OOD is hard and prior/decoder choice changes verdict; supports using train-only priors and negative controls. |
| **AuditCell V2** (ChemRxiv `10.26434/chemrxiv.15013466/v2`) | Title/abstract report SMILES serialization non-invariance, residual sparsity, Stage-2 sign inversion, external reference alignment for CellGemma. | Additional reason to check token/decoder sign consistency and chemistry input canonicalization in any chemical slice. |

**Overall audit takeaway:** Run a **new-assay, non-overlapping perturbation
benchmark with fixed external splits, a train-only decoder, explicit
mean-shift/prompt-prior/control baselines, DEG/rank/stability metrics, and
inert/negative controls**. That is precisely the scPerturBench
perturbation-generalization design proposed below.

---

## 4. Concrete first execution slices

### 4.1 PRIMARY — scPerturBench perturbation generalization, genetic single, Adamson seed 1

**Goal:** Get a fair, leakage-controlled CellGemma result on one unseen-gene
split of a non-overlapping CRISPRi Perturb-seq dataset, with
`CellGemma + train-only decoder` and baselines, in ~4–5 h on the Orin.

**Repos / data URLs:**

- Code: <https://github.com/bm2-lab/scPerturBench> at commit
  `63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77` (GPL-3.0).
- Data file: `Adamson.h5ad.gz` (369,137,596 bytes):
  <https://ndownloader.figshare.com/files/51510131> (from Figshare
  `10.6084/m9.figshare.28147883`; Zenodo mirror `10.5281/zenodo.14638780`,
  CC-BY-4.0).
- Optional next files: `Papalexi.h5ad.gz` (108,404,992 bytes, Figshare file
  `51510116`) and `Frangieh.h5ad.gz` (669,363,848 bytes, file `51510113`).
- Local model: Bifrost at `http://127.0.0.1:8081` model
  `cellgemma/cellgemma-e4b` backed by llama.cpp Q8_0 (`:8090`); exact prompt
  builder from `/home/bioarmbox/models/cellgemma/run_inference.py`; gene
  sentences from `/home/bioarmbox/models/cellgemma/weights/kg_sentences.json`.
  Do **not** call `/predict` with a shipped decoder for this dataset.

**Exact dataset/split:**

- Dataset: scPerturBench `Adamson` (K562 CRISPRi Perturb-seq, 5,000 HVGs,
  log1p-normalized `X`, control label `control`/`ctrl`).
- Split: GEARS simulation split, **seed 1**, `train_gene_set_size=0.8`, as in
  `Perturbation_generalization/Genetic/linearModel.py` and `myGears.py`.
  Expected **15 test single-gene perturbations** for seed 1 (verified from
  `Results/Genetic_perturbation/genetic_single_performance_top100.csv`:
  675 rows = 3 seeds × 15 methods × 15 test ops). Freeze and save the train/test
  gene lists and SHA-256 of the split manifest before any generation. Use only
  seed 1 for the first slice; seeds 2 and 3 later if budget allows.
- Preflight: verify HVG gene symbols are uppercase HGNC and match CellGemma
  vocabulary/`kg_sentences.json`; check coverage of test genes; record missing
  genes. Use 5,000-HVG panel as the evaluation gene axis (discard generated
  tokens outside the panel; scoring is over panel genes/DEG subsets exactly as
  scPerturBench).

**Expected input/output:**

- Input per perturbation: exact CellGemma prompt:
  - preamble verbatim from model card;
  - `Gene knockdown: <kg_sentences.json[GENE]>`;
  - `Source: <top 1,000 expressed >0 genes from control profile>`;
  - `Mean Global prediction: <top 1,000 genes of max(0, ctrl + train_only_mean_delta)>`;
  - `Target: `;
  - wrapped as `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`
    (`add_special_tokens=False`).
  Baseline profile: control pseudobulk mean expression from Adamson controls
  (optionally repeat with held-out control cells for uncertainty); compute
  `train_only_mean_delta` as mean over **training** perturbation condition
  deltas vs control only; never use test genes/conditions or shipped
  `mean_delta_global.json`.
- Stage-1 generation: Bifrost text completion, `temperature=0.7`, `top_p=0.95`,
  `top_k=64`, `max_new_tokens=8192`, stop tokens `<turn|>`/`<eos>`, one draw
  per condition for the first slice (record seed; optionally 3 draws on test
  set for variance later). Parse `+GENE`/`-GENE` preserving rank; keep first
  occurrence.
- Output files on disk (per run, versioned):
  - `splits/adamson_seed1.json` (train/test genes);
  - `raw/adamson/<perturbation>.json` (prompt hash, generated tokens/text,
    timing);
  - `predictions/adamson/result.h5ad` with `Expcategory`
    (`control` = held-out control test cells, `stimulated` = ground-truth test
    cells, `imputed` = predicted cells) and perturbation labels, matching
    scPerturBench `calPerformance_genetic.py`;
  - `metrics/adamson_seed1_metrics.json` with per-perturbation and aggregate
    MSE, Pearson Δ, E-distance, Wasserstein, symmetric KL, DEG overlap@100/5000,
    plus control/mean-shift/trainMean/baseReg/baseMLP references and reported
    `Results/` baseline values.

**Train decoder without leakage:**

- Stage-1-only diagnostic (cheap, no decoder): convert generated ranked tokens
  to signed residual vector over 5,000 HVGs using fixed rank weights
  (`1/sqrt(rank+1)`, sign from `+/-`), optionally rescale by train-only mean
  shift L2; evaluate pseudobulk vs ground truth. This tests Stage 1 alone.
- Fresh ExpressionDecoder (recommended final result):
  1. For each **training** perturbation (or deterministic 20-training-gene
     subset if time-limited; full set if overnight), generate Stage-1 output
     with the same prompt/decoding and compute ground-truth residual on train
     split only (condition mean minus control mean, in benchmark log1p space).
  2. Build per-gene feature rows `[sign, rank, N_up, N_down, 8 task-type one-hot,
     baseline_expression]` only for genes emitted in the generated list (or
     top-ranked ground-truth genes for comparison), target = train residual.
  3. Fit the 13→32→32→32→1 MLP with BatchNorm, ReLU, CellGemma's bounded
     exponential non-negativity and asymmetric MSE (overprediction weight
     α=50) on training perturbations only; use a subset of train perturbations
     for early stopping; fix seeds; never inspect test conditions.
  4. For test perturbations, apply decoder to generated features and form
     `predicted_expr = baseline + residual`; predicted LFC =
     `predicted_expr - ctrl`. For single-cell distribution metrics, generate
     synthetic `imputed` cells per condition around predicted mean using
     control-cell variance (as `generateExp` in
     `Perturbation_generalization/Chemical/chemical_baseMLP.py`) or by adding
     predicted LFC to held-out test control cells; feed `result.h5ad` to the
     evaluator.

**Evaluation commands / metrics:**

- Generate DEG tables: port `myUtil.calDEG` (`sc.tl.rank_genes_groups` t-test,
  BH, fold changes) or use `calDEG` on the prepared h5ad to produce
  `DEG_hvg5000.pkl`; ensure top-100 and top-5000 lists match baseline scripts.
- Run adapted scorer derived from
  `Perturbation_generalization/calPerformance_genetic.py` (or place files under
  its expected `/home/project/Pertb_benchmark/DataSet2/Adamson/...` tree in a
  container/symlink):
  ```bash
  # proposed; adapter/evaluator wiring is the next task after this survey
  OPENBLAS_NUM_THREADS=20 JAX_PLATFORMS=cpu \
    python Perturbation_generalization/calPerformance_genetic.py
  ```
  Official evaluator calls `pertpy.tools.Distance` for `mse`,
  `pearson_distance`, `edistance`, `sym_kldiv`, `wasserstein` on top-100 and
  top-5000 DEG subsets and reports DEG overlap; compare ranks/scores against
  committed `Results/Genetic_perturbation/*seed1.csv` baseline rows
  (`trainMean`, `baseReg`, `baseMLP`, etc.).
- Also compute simple pseudobulk baselines directly (control/no-change,
  train-only mean-shift, prompt-prior), and report multiple seeds/draws on test
  set later to quantify instability.

**Expected runtime (Jetson AGX Orin, Q8_0 llama.cpp, one stream):**

- Download + split/preflight: 5–15 min (369 MB download; h5ad/gene mapping).
- Smoke: 2 conditions × 1,024 tokens ≈ 1–3 min.
- Full official 8192-token generation: ~5.8–7.5 min/prediction at 18–24 tok/s
  (50 W–MAXN).
  - 15 test perturbations, 1 draw: **~1.5–1.9 h**.
  - 20 training perturbations for decoder: **~1.9–2.5 h**.
  - Total first slice (test + 20-train decoder): **~3.5–4.5 h**.
  - Full 67-train decoder: **~8–10 h**.
  - 3 seeds full: ~11–27 h depending on decoder strategy.
- Evaluation (E-distance/Wasserstein/pertpy on 15 conditions): minutes on CPU/GPU.
- Multi-draw (M=16 like CellGemma report) is 16× cost (~2.5+ days) and is
  **not** part of the first slice; do 1 draw then optionally 3 draws on a
  subset for stability.

**Required dependencies:**

- Python 3.11/3.12 via `uv`; `anndata`, `h5py`, `scanpy`, `numpy`, `pandas`,
  `scipy`, `scikit-learn`, `torch` + `safetensors` (decoder), `pertpy`
  (official Distance metrics; pin versions in a lockfile), `gears`/PertData
  (or reimplement and verify seed-1 split against GEARS), `requests`/urllib.
- Local CellGemma venv (`/home/bioarmbox/models/cellgemma/.venv`) already has
  torch/anndata/h5py/tokenizers; create a separate uv env for benchmark
  dependencies rather than modifying the model venv.
- Bifrost/llama.cpp service already running at `:8081`; no model fine-tuning
  required.

**Next two datasets (same harness):** `Papalexi` seed 1 (5 test perturbations,
108 MB; ~2.5–3 h with 20-train decoder or ~1 h if decoder reused/lightweight)
and `Frangieh` seed 1 (31 test perturbations, 669 MB; ~3–4 h test-only). Avoid
`sciplex3*`, `Norman`, and Replogle essential screens for fair claims.

---

### 4.2 SECONDARY — PerturBench covariate transfer, Frangieh21 fixed split

**Goal:** Only if a second benchmark framework is desired after the primary
slice, evaluate CellGemma on PerturBench's fixed Frangieh21 covariate-transfer
split with rank metrics. This uses the same biological dataset as scPerturBench
Frangieh but a different split/task, so it answers a different question
(treatment-context transfer vs unseen-gene generalization).

**Repos / data URLs:**

- Code: <https://github.com/altoslabs/perturbench> at commit
  `c84038bc1ea409aa54f3832cfa6f34f5059adf0c` (BSD-3-Clause).
- Data:
  `https://huggingface.co/datasets/altoslabs/perturbench/resolve/main/frangieh21_processed.h5ad.gz`
  (1,050,470,579 bytes, CC-BY-4.0) and
  `https://huggingface.co/datasets/altoslabs/perturbench/resolve/main/frangieh21_split.csv`
  (3,748,887 bytes; 218,331 cells: 171,478 train / 23,113 val / 23,740 test).
- Reference splits/configs: `src/perturbench/configs/data/frangieh21.yaml`
  (`perturbation_key: condition`, delimiter `+`, control `control`,
  `covariate_keys: [treatment]`), `splitter/saved_split`.

**Exact dataset/split/input/output:**

- Task: covariate transfer across treatments (`none`, `IFNγ`, `co-culture`) in
  melanoma cells; use official saved `frangieh21_split.csv` as-is; test split is
  23,740 cells. Enumerate unique test `(condition, treatment)` groups from the
  h5ad after download (expected many perturbations, likely ~170 in co-culture).
- CellGemma prompts: `Gene knockdown: <kg_sentences.json[gene]>` (Frangieh is
  CRISPR KO; record this as a modality approximation), `Source` top-1,000 from
  control profile of the test treatment context, `Mean Global prediction` from
  a **train-only** mean shift computed on train split/conditions only. Generate
  one prediction per test condition (or per test condition × treatment group as
  required by the benchmark), 8192 tokens, T=0.7.
- Output: predicted AnnData(s) aligned to observed control/test cells with
  columns expected by `perturbench` `Evaluator`; pass predictions + observed
  data to `Evaluator` (default evaluation pipelines in
  `configs/data/evaluation/default.yaml`: RMSE average + rank, PCA cosine +
  rank, logFC cosine + rank, scores R2/top-k recall, PCA MMD + rank). Train a
  fresh ExpressionDecoder on train split only (same leakage rules as 4.1); do
  not use shipped decoders. Report rank metrics alongside correlation/RMSE;
  include mean-shift/control/prompt-prior baselines.

**Expected runtime / dependencies:**

- Download 1.05 GB + split validation: ~5–15 min.
- Full test split (~170 test perturbations × 8192 tokens × 5.8–7.5 min):
  **~17–22 h** for one draw on Orin. Start with a **15–20 perturbation
  integration pilot (~2–2.5 h)** to verify prompt/adapter/Evaluator, then run
  full split overnight if needed. Training decoder on train-split conditions
  adds a few hours of Stage-1 generation unless a deterministic subset is used
  (document protocol); reuse scPerturBench Frangieh seed-1 runs only for
  diagnostics, not as a substitute for the official PerturBench split.
- Dependencies: `perturbench` package (install `-e .`), `hydra-core`,
  `lightning`, `anndata`, `scanpy`, `torch`, `scikit-learn`, `scipy`,
  `pandas`, plus CellGemma/Bifrost as above.

---

### 4.3 OPTIONAL sanity check — CellGemma own protocol (one small exact setting)

Only if needed to verify local serving/decoder behavior after the external
slice; **not a scientific benchmark**.

- Use `ingenix/cellgemma-reproduction` (`splits/cellgemma_splits.json`) and one
  small, low-download setting: **Norman both-genes-unseen**
  (`eqm6_locked`, 10 test conditions; raw Norman GSE133344 ~1.1 GB) or, if VCC
  2025 data are already mirrored, `vcc/unseen_gene` (exact, 100 test genes,
  ~33 GB — heavier). Do not download Tahoe/Parse/LINCS for this.
- Reproduce decoder/prompt output using CellGemma's own protocol (shipped
  Norman/VCC decoder is acceptable here because this is a reproduction check,
  not an external fair claim) and check: (a) prompt/gene formatting matches
  report; (b) decoder wrong-sign rate (reproduction reports ~35% overall and
  ~42–45% on Norman/Parse/EmeraldBay); (c) `Pop Δ` vs `Pair Δ` and prompt-prior
  baseline. Expected runtime ~1–2 h generation on Orin for 10–100 conditions;
  download 1.1 GB for Norman.

---

## 5. Blockers / open questions

1. **VCC 2026 labels are unavailable** as of 2026-12-18; do not plan a run
   unless Arc publishes ground truth + reference/anchor bundles or reopens
   scoring. Even then, a count-level CellGemma adapter/new cross-assay decoder
   would be required.
2. **No official CellGemma 32-split manifest/eval code**; independent
   reconstruction is usable for sanity only and has provenance caveats
   (7 exact / 18 recovered / 7 proxy).
3. **Assay/gene-panel mismatch for scPerturBench:** benchmark files have 5,000
   HVGs, while CellGemma was trained on a 19,881-gene vocabulary. Prompt
   `Source:` and scoring are therefore restricted to the benchmark panel;
   document this and check HGNC symbol coverage in `kg_sentences.json` during
   preflight.
4. **Stochasticity/decoder sign issues:** audits report low draw-to-draw
   overlap, static-prior dominance, and ~35% decoder wrong-sign outputs in the
   independent reproduction. Report multiple draws/seeds or at least quantify
   variability and token/DEG stability; never report only rank correlation.
5. **Context leakage is not fully eliminable:** Adamson/Papalexi/Frangieh are
   outside the 10 named fine-tuning corpora, but their cell lines/genes may
   appear in CellGemma pretraining or other screens. Present results as
   held-out-perturbation/assay evaluation with explicit caveats, not proof of
   novel-context generalization.

---

## 6. Link / access log (all accessed 2026-12-18)

- scPerturBench repo: <https://github.com/bm2-lab/scPerturBench>
  (commit `63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77`).
- scPerturBench paper: <https://www.nature.com/articles/s41592-025-02980-0>
  (DOI `10.1038/s41592-025-02980-0`).
- scPerturBench data: Figshare
  <https://doi.org/10.6084/m9.figshare.28143422>,
  <https://doi.org/10.6084/m9.figshare.28147883>; Zenodo
  <https://zenodo.org/records/14607156>,
  <https://zenodo.org/records/14638780> (CC-BY-4.0).
- scPerturBench results website:
  <https://bm2-lab.github.io/scPerturBench-reproducibility/>.
- PerturBench repo: <https://github.com/altoslabs/perturbench>
  (commit `c84038bc1ea409aa54f3832cfa6f34f5059adf0c`); paper
  <https://arxiv.org/abs/2408.10609>; data
  <https://huggingface.co/datasets/altoslabs/perturbench> (CC-BY-4.0); lineage
  blog <https://blog.lamin.ai/perturbench>.
- VCC: <https://virtualcellchallenge.org/> (datasets, evaluation, terms),
  <https://vcc-cli-wiki.virtualcellchallenge.org/>,
  <https://github.com/ArcInstitute/cell-eval2> (MIT; commit
  `551849dc25354dff724edceb39a6108d997bf876`), 2026 metrics preprint
  <https://doi.org/10.64898/2026.11.17.767214>, wrap-up
  <https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up>, Arc
  Virtual Cell Atlas <https://arcinstitute.org/tools/virtualcellatlas>.
- CellGemma report:
  <https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf>
  (DOI `10.64898/2026.12.02.770332`); model
  <https://huggingface.co/google/cellgemma-e4b> (revision
  `6212145e0131d3744171739ea5232afc6aaa7c76`); discussion
  <https://huggingface.co/google/cellgemma-e4b/discussions/1>;
  reproduction <https://huggingface.co/ingenix/cellgemma-reproduction>.
- Audits: <https://doi.org/10.64898/2026.12.06.771668>,
  <https://doi.org/10.64898/2026.12.16.774690>,
  <https://doi.org/10.64898/2026.12.06.771718>,
  <https://github.com/jonugos/virtual-cell-audit>,
  <https://doi.org/10.64898/2026.12.04.771352>,
  <https://doi.org/10.64898/2026.12.05.771555>,
  <https://www.alphaxiv.org/abs/2612.cellgemma-cancer-persister-trimetazidine-audit>,
  <https://doi.org/10.31224/8981>,
  <https://doi.org/10.26434/chemrxiv.15013466/v2>.
- Other benchmarks/resources: scPerturb
  <https://doi.org/10.5281/zenodo.10044268>;
  PertDiffBench <https://github.com/ZijunSong/PertDiffBench>,
  <https://doi.org/10.64898/2026.06.13.732013>;
  scArchon <https://doi.org/10.1186/s13059-026-04104-z>;
  scDrugPerturb-Bench <https://doi.org/10.64898/2026.08.19.745729>;
  OpenProblems perturbation prediction
  <https://openproblems.bio/benchmarks/perturbation_prediction> (already run,
  negative).
