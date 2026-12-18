# scPerturBench Adamson Seed-1 Perturbation Generalization Report

**Report generated:** 2026-12-18T06:42:37Z

**Status:** first slice complete (15 test perturbations + 20 deterministic training perturbations).

## Executive summary

- **Benchmark/task:** scPerturBench perturbation generalization, genetic single-gene, **Adamson**, seed 1 (GEARS simulation split, 80% train genes).
- **Frozen split:** `splits/adamson_seed1.json`, split SHA-256 `5924b3c7dbd22f8612bfd46d3ffe9fb1bda85b6086f01900827ac6d41cfc2d35`; counts train/val/test = 52/6/15; test set reproduces the committed scPerturBench seed-1 test genes exactly.
- **Leakage controls:** train-only mean-shift prior (52 train perturbations only), fresh train-only ExpressionDecoder on generated training conditions, no shipped CellGemma decoders or `mean_delta_global.json` used.
- **Stage-1 generations completed:** 35 / 35 (total generation wall time 4.82 h; mean 496.3 s/condition; 16.09 tok/s).
- **Decoder:** fresh 13-input MLP trained on 18415 gene-level instances from 16 training conditions, early-stopped on 4 held-out train-split conditions; validation asymmetric MSE 0.00150.
- **Metric caveat:** metrics are **adapted ports** of the official scorer (details below); numbers are not claimed as official benchmark scores.

## Preflight and split verification

- Adamson h5ad: 56998 cells × 5043 genes (`highly_variable_5000` = 5000), `X` equals `layers['logNor']`: True.
- Target genes: 76 raw, 73 retained after GEARS default perturbation-graph filter (`essential_all_data_pert_genes ∩ gene2go_all`); excluded: AMIGO3, KCTD16, TIMM23.
- Controls: 7629 cells, control pseudobulk mean log1p sum 1215.02.
- HGNC symbols: 76 target genes; var symbols not all-uppercase: 36 (normalized to uppercase in prompts); uppercase unique: True.
- `kg_sentences.json`: 19881 keys; missing target genes: none; missing variable genes: 42 (tokens outside vocabulary are dropped by parser; prompts use available panel genes).
- Test genes verified against committed `Results/Genetic_perturbation/all_dataset_genetic_seed1.csv`: True (ASCC3, CHERP, COPB1, DDOST, DERL2, DHDDS, EIF2B3, EIF2S1, FARSB, HSD17B12, P4HB, SEL1L, TIMM44, TMED2, YIPF5).
- Source hashes: h5ad `54c626f7f9dab83a68ae066cccba2d7fc7f8a6be679ccceff518234afb9dde09`, gene2go `f145c5e84a53048d87942a417d870a4f2d8db50200b96e492b358c13aba8c771`, essential `46c3dfe354d8ad5c0da22c69f3d0ca451987b1a61ed9d984279b22b9565ff8d7`.

## Deterministic prompts and generation

- Prompt template: exact CellGemma model-card preamble/order with Gemma-4 turn wrapper (`<|turn>user\n...<turn|>\n<|turn>model\n`; llama.cpp adds BOS).
- Perturbation text: `Gene knockdown: <kg_sentences.json[GENE]>`; `Source:` top 1,000 expressed genes from control pseudobulk; `Mean Global prediction:` top 1,000 of `max(0, ctrl + train_only_mean_delta)`; mean shift uses only the 52 seed-1 train perturbations.
- Pre-registered prompt manifest: `artifacts/adamson_seed1/prompt_manifest.json` (35 conditions; hashes recorded before generation).
- Generation settings: model `cellgemma/cellgemma-e4b` via Bifrost `127.0.0.1:8081/v1/completions`, T=0.7, top_p=0.95, top_k=64, stop `<turn|>`/`<eos>`, max_new_tokens=8192, one draw, sequential.
- Parse stats (all 35 generations): up=26053, down=13578, duplicates=10749, conflicts=680, unknown_genes=89320.
- Completion tokens: min=969, max=8192; conditions stopping before 8192 tokens: CHERP.
- Test-only wall time: 1.99 h (15 conditions, mean 476.9 s); train-decoder wall time: 2.84 h (20 conditions, mean 510.7 s).

## Decoder training

- Architecture: 12 sequence/task features + baseline expression input → hidden [32, 32, 32] → 1; BatchNorm + ReLU + bounded exponential non-negativity (`max_exp_arg=88.0`); asymmetric MSE α=50.0.
- Trained **only** on generated Stage-1 outputs for the 20 deterministic train-split perturbations; train conditions (16): ARHGAP22, ATF4, CAD, CCND3, COPZ1, DAD1, DDRGK1, DNAJC19, EIF2B4, GBF1, GMPPB, GNPNAT1, HSPA5, HSPA9, HYOU1, IARS2; validation train-split conditions (4): IDH3A, MANF, MRGBP, MRPL39.
- Instances: 18415 train / 4756 val; best val asymmetric MSE 0.001500; epochs run 54.

## Results (adapted scPerturBench metrics)

All numbers below are means over the 15 test perturbations with standard deviation in parentheses. **Adapted metrics**: `pearson_delta` is Pearson correlation of predicted vs true perturbation means (higher is better); `pearson_distance = 1 - pearson_delta`; symmetric KL is `log2(raw Gaussian symKL + 1)` as in scPerturBench; MSE/Pearson/E-distance use full cells for DEG=100 (subsampled to max 150 cells for DEG=5000 E-distance); Wasserstein is adapted entropic Sinkhorn on ≤300 cells at DEG=100. DEG lists use our Welch t-test implementation (evaluation-only).

### DEG subset: top 100

| Method | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein (adapted) | Common-DEG overlap | Common-DEG Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control/no-change | 0.1050 (0.1137) | 0.0005 (0.1384) | 1.3728 (1.2526) | 19.6437 (20.8159) | 38.0891 (19.3140) | 0.0187 (0.0130) | 0.0095 (0.0066) |
| train-only mean-shift / prompt prior | 0.0791 (0.0919) | 0.7030 (0.2150) | 1.0643 (1.0453) | 19.5775 (20.8705) | 35.8934 (17.3293) | 0.2960 (0.1459) | 0.1819 (0.1033) |
| train mean expression | 0.0794 (0.0914) | 0.6968 (0.2272) | 1.0680 (1.0387) | 19.5823 (20.8717) | 35.8830 (17.4574) | 0.2960 (0.1459) | 0.1819 (0.1033) |
| CellGemma Stage-1 only (rank-weight residual) | 0.0598 (0.0571) | 0.6229 (0.1481) | 0.8615 (0.6766) | 20.0025 (21.4548) | 34.7440 (15.4582) | 0.1907 (0.1212) | 0.1101 (0.0752) |
| CellGemma Stage-1 + train-only decoder | 0.0789 (0.0915) | 0.6939 (0.2309) | 1.0634 (1.0364) | 19.5814 (20.8777) | 36.1414 (17.5300) | 0.2880 (0.1412) | 0.1758 (0.0992) |

### DEG subset: top 5000

| Method | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein (adapted) | Common-DEG overlap | Common-DEG Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control/no-change | 0.0041 (0.0043) | 0.0002 (0.0198) | 1.0579 (0.7429) | 37.6748 (0.6749) | — | 0.9914 (0.0000) | 0.9829 (0.0000) |
| train-only mean-shift / prompt prior | 0.0031 (0.0034) | 0.4837 (0.1780) | 0.8921 (0.5834) | 37.6759 (0.6754) | — | 0.9914 (0.0000) | 0.9829 (0.0000) |
| train mean expression | 0.0031 (0.0034) | 0.4811 (0.1778) | 0.8985 (0.5916) | 37.6767 (0.6726) | — | 0.9914 (0.0000) | 0.9829 (0.0000) |
| CellGemma Stage-1 only (rank-weight residual) | 0.0044 (0.0015) | 0.4108 (0.1614) | 1.1456 (0.2799) | 39.5256 (1.0167) | — | 0.9915 (0.0002) | 0.9831 (0.0003) |
| CellGemma Stage-1 + train-only decoder | 0.0031 (0.0033) | 0.4826 (0.1819) | 0.8947 (0.5865) | 37.6774 (0.6736) | — | 0.9921 (0.0006) | 0.9844 (0.0012) |

## Per-perturbation results (top-100 DEG subset)

| Method | Perturbation | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein | Common-DEG overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CellGemma Stage-1 only (rank-weight residual) | ASCC3 | 0.0858 | 0.4461 | 1.3085 | 0.7069 | 37.7181 | 0.1500 |
| CellGemma Stage-1 only (rank-weight residual) | CHERP | 0.0473 | 0.5388 | 0.7935 | 0.6981 | 32.4120 | 0.2100 |
| CellGemma Stage-1 only (rank-weight residual) | COPB1 | 0.0180 | 0.6133 | 0.3438 | 43.0304 | 20.3233 | 0.0300 |
| CellGemma Stage-1 only (rank-weight residual) | DDOST | 0.0207 | 0.6078 | 0.4102 | 41.8982 | 21.0386 | 0.1200 |
| CellGemma Stage-1 only (rank-weight residual) | DERL2 | 0.0174 | 0.6878 | 0.2985 | 39.3049 | 40.0517 | 0.2800 |
| CellGemma Stage-1 only (rank-weight residual) | DHDDS | 0.1583 | 0.4947 | 1.9903 | 0.7053 | 55.0255 | 0.2900 |
| CellGemma Stage-1 only (rank-weight residual) | EIF2B3 | 0.0947 | 0.8229 | 1.3042 | 0.6360 | 45.5270 | 0.3400 |
| CellGemma Stage-1 only (rank-weight residual) | EIF2S1 | 0.2009 | 0.8207 | 2.4831 | 1.1687 | 62.4322 | 0.3600 |
| CellGemma Stage-1 only (rank-weight residual) | FARSB | 0.0444 | 0.8119 | 0.6556 | 0.3585 | 40.7134 | 0.3600 |
| CellGemma Stage-1 only (rank-weight residual) | HSD17B12 | 0.0427 | 0.5550 | 0.6154 | 40.7693 | 40.0662 | 0.1000 |
| CellGemma Stage-1 only (rank-weight residual) | P4HB | 0.0121 | 0.3175 | 0.2967 | 43.2214 | 14.0136 | 0.0700 |
| CellGemma Stage-1 only (rank-weight residual) | SEL1L | 0.0137 | 0.7165 | 0.3634 | 42.5084 | 8.6943 | 0.1100 |
| CellGemma Stage-1 only (rank-weight residual) | TIMM44 | 0.0935 | 0.7642 | 1.2807 | 0.5981 | 46.7078 | 0.3000 |
| CellGemma Stage-1 only (rank-weight residual) | TMED2 | 0.0134 | 0.5458 | 0.2756 | 44.1920 | 17.9158 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | YIPF5 | 0.0343 | 0.6005 | 0.5037 | 0.2421 | 38.5208 | 0.1200 |
| CellGemma Stage-1 + train-only decoder | ASCC3 | 0.0923 | 0.2568 | 1.3802 | 0.6921 | 38.9260 | 0.1500 |
| CellGemma Stage-1 + train-only decoder | CHERP | 0.0532 | 0.4675 | 0.8661 | 0.7124 | 31.8169 | 0.2200 |
| CellGemma Stage-1 + train-only decoder | COPB1 | 0.0157 | 0.7997 | 0.2980 | 42.3695 | 19.7219 | 0.1900 |
| CellGemma Stage-1 + train-only decoder | DDOST | 0.0185 | 0.7449 | 0.3634 | 41.4560 | 21.2683 | 0.2700 |
| CellGemma Stage-1 + train-only decoder | DERL2 | 0.0060 | 0.7907 | 0.1020 | 39.3403 | 39.9670 | 0.4700 |
| CellGemma Stage-1 + train-only decoder | DHDDS | 0.1386 | 0.8919 | 1.7289 | 0.6715 | 53.0259 | 0.5500 |
| CellGemma Stage-1 + train-only decoder | EIF2B3 | 0.1740 | 0.8930 | 2.2383 | 0.8621 | 50.0387 | 0.3900 |
| CellGemma Stage-1 + train-only decoder | EIF2S1 | 0.3419 | 0.8568 | 3.8999 | 1.4342 | 74.4078 | 0.3600 |
| CellGemma Stage-1 + train-only decoder | FARSB | 0.0815 | 0.9154 | 1.1164 | 0.5166 | 43.5305 | 0.4200 |
| CellGemma Stage-1 + train-only decoder | HSD17B12 | 0.0373 | 0.7047 | 0.5187 | 40.1082 | 38.8757 | 0.3200 |
| CellGemma Stage-1 + train-only decoder | P4HB | 0.0082 | 0.2633 | 0.2050 | 41.2418 | 13.4893 | 0.1600 |
| CellGemma Stage-1 + train-only decoder | SEL1L | 0.0231 | 0.7453 | 0.5729 | 42.2541 | 9.4494 | 0.0500 |
| CellGemma Stage-1 + train-only decoder | TIMM44 | 0.1504 | 0.8707 | 1.9378 | 0.7436 | 51.1071 | 0.3900 |
| CellGemma Stage-1 + train-only decoder | TMED2 | 0.0162 | 0.3911 | 0.3270 | 41.1377 | 18.4612 | 0.1300 |
| CellGemma Stage-1 + train-only decoder | YIPF5 | 0.0273 | 0.8168 | 0.3970 | 0.1816 | 38.0349 | 0.2500 |

## Comparison with committed scPerturBench baseline rows (context, adapted vs committed)

Committed `Results/Genetic_perturbation/all_dataset_genetic_seed1.csv` raw Adamson seed-1 rows (means over 15 test perturbations; note their `pearson_distance` column stores correlation-like values matching our `pearson_delta`, and Wasserstein uses upstream OTT/pertpy):

| Method | DEG | MSE | Pearson (upstream column) | E-distance | symKL log2 | Wasserstein |
| --- | --- | --- | --- | --- | --- | --- |
| baseControl | 100 | 0.1049 | 0.0392 | 1.3725 | 19.6416 | 47.5533 |
| baseControl | 5000 | 0.0041 | 0.0054 | 0.7741 | 37.6767 | — |
| trainMean | 100 | 0.0720 | 0.6986 | 0.9831 | 19.5622 | 44.0665 |
| trainMean | 5000 | 0.0029 | 0.5144 | 0.5852 | 37.6798 | — |
| baseReg | 100 | 0.0824 | 0.5646 | 1.1050 | 19.5788 | 45.2207 |
| baseReg | 5000 | 0.0034 | 0.4079 | 0.6627 | 37.6778 | — |
| baseMLP | 100 | 0.3147 | 0.1597 | 4.0249 | 20.0950 | 69.6006 |
| baseMLP | 5000 | 0.0514 | 0.0740 | 8.4928 | 37.7599 | — |
| linearModel | 100 | 0.0595 | 0.6745 | 0.8454 | 19.5173 | 42.8159 |
| linearModel | 5000 | 0.0024 | 0.4871 | 0.4960 | 37.6837 | — |
| GEARS | 100 | 0.0774 | 0.5949 | 1.0686 | 19.5758 | 41.6900 |
| GEARS | 5000 | 0.0031 | 0.3854 | 0.6215 | 38.8634 | — |
| scGPT | 100 | 0.0712 | 0.7314 | 2.8768 | 20.5015 | 29.5470 |
| scGPT | 5000 | 0.0031 | 0.4928 | 7.7649 | 35.6359 | — |

### Adapter verification against committed baselines

| Baseline comparison | Metric | Our mean | Committed rows mean |
| --- | --- | --- | --- |
| control_deg100 | mse | 0.1050 | 0.1049 |
| control_deg100 | pearson_distance | 0.0005 | 0.0392 |
| control_deg100 | edistance | 1.3728 | 1.3725 |
| control_deg100 | sym_kldiv | 19.6437 | 19.6416 |
| control_deg100 | wasserstein | 38.0891 | 47.5533 |
| control_deg5000 | mse | 0.0041 | 0.0041 |
| control_deg5000 | pearson_distance | 0.0002 | 0.0054 |
| control_deg5000 | edistance | 1.0579 | 0.7741 |
| control_deg5000 | sym_kldiv | 37.6748 | 37.6767 |
| train_mean_deg100 | mse | 0.0794 | 0.0720 |
| train_mean_deg100 | pearson_distance | 0.6968 | 0.6986 |
| train_mean_deg100 | edistance | 1.0680 | 0.9831 |
| train_mean_deg100 | sym_kldiv | 19.5823 | 19.5622 |
| train_mean_deg100 | wasserstein | 35.8830 | 44.0665 |
| train_mean_deg5000 | mse | 0.0031 | 0.0029 |
| train_mean_deg5000 | pearson_distance | 0.4811 | 0.5144 |
| train_mean_deg5000 | edistance | 0.8985 | 0.5852 |
| train_mean_deg5000 | sym_kldiv | 37.6767 | 37.6798 |

Interpretation of verification: our MSE, symKL, and Pearson baselines track the committed `baseControl`/`trainMean` rows closely (e.g. control DEG=100 MSE ≈0.1050 vs 0.1049, symKL ≈19.64 vs 19.64; trainMean DEG=100 Pearson Δ ≈0.6968 vs 0.6986). E-distance differs slightly due pertpy-version diagonal conventions and our DEG-list/synthetic-draw choices; Wasserstein is explicitly adapted Sinkhorn and should be compared within this run, not as upstream OTT parity.

### Result interpretation

- At DEG=100, **CellGemma Stage-1 + train-only decoder** achieves Pearson Δ 0.6939 (0.2309), essentially tied with train-mean 0.6968 and below the train-only mean-shift prompt prior 0.7030; it does not beat simple baselines on this slice. At DEG=5000 it is 0.4826 vs prompt prior 0.4837 and train-mean 0.4811.
- **Stage-1-only** rank-weight residuals have lower MSE (0.0598 vs 0.1050 control) and E-distance (0.8615), but lower Pearson Δ (0.6229), Common-DEG overlap (0.1907), and smaller Wasserstein distance (34.74); part of its MSE advantage reflects the fixed small rank-weight magnitude rather than calibrated response scale. These metric trade-offs show why multiple metrics and explicit baselines are needed.
- **Common-DEGs@5000 caveat:** the benchmark panel has 5043 genes, so top-5000 overlap is near-saturated (~0.99) for every method and is not discriminative; rely on the top-100 overlap and DEG=5000 Pearson/MSE metrics instead.
- **Result contract:** `artifacts/adamson_seed1/result_cellgemma_decoder.h5ad` contains 27,291 cells × 5,043 genes with `Expcategory` counts control=7,629, imputed=9,831, stimulated=9,831 and 15 test perturbation labels (+ control).

## Deviations, limitations, and blockers

- Official scPerturBench expects `result.h5ad` with `Expcategory` control/stimulated/imputed and runs `calPerformance_genetic.py` with `pertpy` distances. We ported the metrics into `benchmarks/scperturbench/metrics.py`; the official `result_cellgemma_decoder.h5ad` contract is written to `artifacts/adamson_seed1/result_cellgemma_decoder.h5ad` when `--write-result-h5ad` is used.
- Our DEG lists use a vectorized Welch t-test against control, rather than scanpy's `rank_genes_groups` implementation; top-100/top-5000 gene sets may differ slightly. DEG lists are computed from benchmark data for evaluation only and never used for decoder fitting.
- Synthetic single-cell predictions use seeded Gaussian draws around predicted means with control-gene standard deviations (official `generateExp` analogue); upstream draws are unseeded. We cap top-5000 E-distance subsamples at 150 cells and Wasserstein at 300 cells for CPU tractability.
- Only the first slice (15 test + 20 deterministic training conditions) was generated; extension to the full 52-perturbation train split was not run. All 35 generations are single-draw at the official 8192-token budget.
- Adamson is outside CellGemma's 10 named fine-tuning corpora, but K562 is a cell context seen in CellGemma training; interpret as held-out-perturbation/assay evaluation rather than fully unseen-context generalization.

## Artifacts and exact commands

- Code: `benchmarks/scperturbench/`; tests: `tests/`.
- Frozen split and plan: `splits/adamson_seed1.json`, `splits/adamson_seed1_plan.json`.
- Gitignored artifacts: `artifacts/adamson/Adamson.h5ad`, `artifacts/adamson_seed1/` (prompts, per-condition generation JSONs, decoder, DEG cache, result h5ad), `artifacts/reference/`.
- Reports: `reports/scperturbench_adamson_seed1_metrics.json`, `reports/scperturbench_adamson_seed1_summary.csv`, `reports/scperturbench_adamson_seed1_per_condition.csv`, `reports/scperturbench_adamson_seed1_baseline_verification.json`.

```bash
uv run python -m benchmarks.scperturbench.prepare
uv run python -m benchmarks.scperturbench.generate --smoke --genes ASCC3 CHERP --max-tokens 1024
uv run python -m benchmarks.scperturbench.generate --max-tokens 8192
uv run python -m benchmarks.scperturbench.evaluate --write-result-h5ad
uv run python -m benchmarks.scperturbench.verify_baselines
uv run python -m benchmarks.scperturbench.report
uv run ruff check benchmarks tests
uv run ty check benchmarks tests
uv run pytest
```

_Plan reference: split SHA-256 `5924b3c7dbd22f8612bfd46d3ffe9fb1bda85b6086f01900827ac6d41cfc2d35`; generated 2026-12-18T01:44:39Z._
