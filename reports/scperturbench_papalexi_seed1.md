# scPerturBench Papalexi Seed-1 Perturbation Generalization Report

**Report generated:** 2026-12-18T07:44:00Z

**Status:** first slice complete (21 / 21 generations: 5 test, 14 decoder-train, 2 extra non-test).

## Executive summary

- **Benchmark/task:** scPerturBench perturbation generalization, genetic single-gene, **Papalexi**, seed 1 (GEARS simulation split, 80% train genes).
- **Modality / caveat:** CRISPR knockout. Papalexi 2021 is an ECCITE-seq CRISPR knockout screen in THP-1 cells, while CellGemma's genetic prompt interface only exposes 'Gene knockdown: <kg sentence>'. We therefore describe all perturbations in the CellGemma knockdown text format; this modality approximation is a caveat for interpretation.
- **Frozen split:** `splits/papalexi_seed1.json`, split SHA-256 `7ac139705369cfae4956644aa2d7d3759626cef0cd8ff4edc66bdd1813c77006`; counts train/val/test = 14/2/5; test set reproduces the committed scPerturBench seed-1 test genes exactly.
- **Leakage controls:** train-only mean-shift prior (train split only), fresh train-only ExpressionDecoder on generated training conditions, no shipped CellGemma decoders or `mean_delta_global.json` used.
- **Stage-1 generations completed:** 21 / 21 (total generation wall time 0.83 h; mean 142.9 s/condition; 16.04 tok/s).
- **Decoder:** fresh 13-input MLP trained on 3341 gene-level instances from 12 training conditions, early-stopped on 2 held-out train-split conditions; validation asymmetric MSE 0.01937.
- **Metric caveat:** metrics are **adapted ports** of the official scorer (details below); numbers are not claimed as official benchmark scores.

## Preflight and split verification

- Papalexi h5ad: 20343 cells × 5013 genes (`highly_variable_5000` = 5000), `X` equals `layers['logNor']`: True.
- Target genes: 25 raw, 21 retained after GEARS default perturbation-graph filter (`essential_all_data_pert_genes ∩ gene2go_all`); excluded: CAV1, CD86, PDCD1LG2, TNFRSF14.
- Controls: 2000 cells, control pseudobulk mean log1p sum 956.26.
- HGNC symbols: 25 target genes; var symbols not all-uppercase: 87 (normalized to uppercase in prompts); uppercase unique: True.
- `kg_sentences.json`: 19881 keys; missing target genes: ['MARCH8']; missing variable genes: 1167 (tokens outside vocabulary are dropped by parser; prompts use available panel genes).
- Prompt KG fallback handling: missing prompt targets=['MARCH8']; fallback used for=['MARCH8'] (prompt text `Gene knockdown: <SYMBOL>` when no KG sentence exists).
- Test genes verified against committed `Results/Genetic_perturbation/all_dataset_genetic_seed1.csv`: True (IFNGR1, IRF7, JAK2, MYC, NFKBIA).
- Source hashes: h5ad `7a6d47124a06c14da4410b62be7904dbef4a3d0b8713394061def2a8ff1b728f`, gene2go `f145c5e84a53048d87942a417d870a4f2d8db50200b96e492b358c13aba8c771`, essential `46c3dfe354d8ad5c0da22c69f3d0ca451987b1a61ed9d984279b22b9565ff8d7`.

## Deterministic prompts and generation

- Prompt template: exact CellGemma model-card preamble/order with Gemma-4 turn wrapper (`<|turn>user\n...<turn|>\n<|turn>model\n`; llama.cpp adds BOS).
- Perturbation text: `Gene knockdown: <kg_sentences.json[GENE]>` (or explicit symbol fallback when KG sentence absent); `Source:` top 1,000 expressed genes from control pseudobulk; `Mean Global prediction:` top 1,000 of `max(0, ctrl + train_only_mean_delta)`; mean shift uses only the 14 seed-1 train perturbations.
- Pre-registered prompt manifest: `artifacts/papalexi_seed1/prompt_manifest.json` (21 conditions; hashes recorded before generation).
- Requested decoder-train count: 20; decoder-train selected: 14; extra non-test prompts: 2; shortfall: 4.
- Generation settings: model `cellgemma/cellgemma-e4b` via Bifrost `127.0.0.1:8081/v1/completions`, T=0.7, top_p=0.95, top_k=64, stop `<turn|>`/`<eos>`, max_new_tokens=8192, one draw, sequential.
- Parse stats (all 21 generations): up=5144, down=410, duplicates=2939, conflicts=74, unknown_genes=15568.
- Completion tokens: min=7, max=8192; conditions stopping before 8192 tokens: BRD4, CMTM6, CUL3, ETV7, IFNGR1, IFNGR2, IRF1, IRF7, JAK2, NFKBIA, POU2F2, SPI1, STAT1, STAT2, STAT3, UBE2L6.
- Early-EOS / short-output caveat: 16 / 21 generations terminated before the 8192-token cap; the decoder training set and evaluation therefore reflect the model's actual early-stopping behavior on this dataset, and short outputs yield fewer emitted genes/decoder instances.
- Test-only wall time: 0.15 h (5 conditions, mean 105.0 s); train-decoder wall time: 0.69 h (14 conditions, mean 176.3 s); extra non-test wall time: 0.00 h (2 conditions).

## Decoder training

- Architecture: 12 sequence/task features + baseline expression input → hidden [32, 32, 32] → 1; BatchNorm + ReLU + bounded exponential non-negativity (`max_exp_arg=88.0`); asymmetric MSE α=50.0.
- Trained **only** on generated Stage-1 outputs for the 14 deterministic train-split perturbations; fit conditions (12): ATF2, BRD4, CMTM6, CUL3, ETV7, IRF1, MARCH8, POU2F2, SMAD4, SPI1, STAT2, STAT3; validation train-split conditions (2): STAT5A, UBE2L6.
- Extra non-test prompts generated but **not** used in decoder fitting: IFNGR2, STAT1.
- Instances: 3341 train / 1164 val; best val asymmetric MSE 0.019365; epochs run 74.

## Results (adapted scPerturBench metrics)

All numbers below are means over the test perturbations with standard deviation in parentheses. **Adapted metrics**: `pearson_delta` is Pearson correlation of predicted vs true perturbation means (higher is better); `pearson_distance = 1 - pearson_delta`; symmetric KL is `log2(raw Gaussian symKL + 1)` as in scPerturBench; MSE/Pearson/E-distance use full cells for DEG=100 (subsampled to max 150 cells for DEG=5000 E-distance); Wasserstein is adapted entropic Sinkhorn on ≤300 cells at DEG=100. DEG lists use our Welch t-test implementation (evaluation-only).

### DEG subset: top 100

| Method | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein (adapted) | Common-DEG overlap | Common-DEG Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control/no-change | 0.1755 (0.2294) | -0.0957 (0.3565) | 1.8972 (2.2828) | 25.6858 (22.5191) | 48.7639 (41.6311) | 0.0140 (0.0055) | 0.0071 (0.0028) |
| train-only mean-shift / prompt prior | 0.1650 (0.2193) | 0.3536 (0.3809) | 1.7928 (2.2064) | 25.6772 (22.5496) | 47.9145 (40.4296) | 0.1500 (0.1151) | 0.0844 (0.0660) |
| train mean expression | 0.1647 (0.2206) | 0.4409 (0.2979) | 1.7823 (2.2244) | 25.6736 (22.5413) | 48.9133 (41.6254) | 0.1500 (0.1151) | 0.0844 (0.0660) |
| CellGemma Stage-1 only (rank-weight residual) | 0.1635 (0.2172) | 0.3821 (0.2530) | 1.7825 (2.1891) | 25.6993 (22.5711) | 47.3847 (39.8748) | 0.1440 (0.1092) | 0.0805 (0.0622) |
| CellGemma Stage-1 + train-only decoder | 0.1658 (0.2198) | 0.3162 (0.3755) | 1.8044 (2.2106) | 25.6752 (22.5434) | 47.7998 (40.0714) | 0.1460 (0.1062) | 0.0815 (0.0607) |

### DEG subset: top 5000

| Method | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein (adapted) | Common-DEG overlap | Common-DEG Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control/no-change | 0.0056 (0.0059) | 0.0021 (0.0456) | 1.2819 (0.9498) | 38.1313 (1.7437) | — | 0.9974 (0.0000) | 0.9948 (0.0000) |
| train-only mean-shift / prompt prior | 0.0055 (0.0057) | 0.2229 (0.1604) | 1.2711 (0.9472) | 38.1316 (1.7464) | — | 0.9974 (0.0000) | 0.9948 (0.0000) |
| train mean expression | 0.0055 (0.0057) | 0.2323 (0.1616) | 1.2614 (0.9481) | 38.1259 (1.7376) | — | 0.9974 (0.0000) | 0.9948 (0.0000) |
| CellGemma Stage-1 only (rank-weight residual) | 0.0062 (0.0056) | 0.1672 (0.1119) | 1.3730 (0.9371) | 38.2454 (1.9903) | — | 0.9974 (0.0000) | 0.9948 (0.0000) |
| CellGemma Stage-1 + train-only decoder | 0.0055 (0.0057) | 0.2243 (0.1648) | 1.2550 (0.9395) | 38.1341 (1.7418) | — | 0.9974 (0.0000) | 0.9948 (0.0000) |

## Per-perturbation results (top-100 DEG subset)

| Method | Perturbation | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein | Common-DEG overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CellGemma Stage-1 only (rank-weight residual) | IFNGR1 | 0.3513 | 0.2309 | 3.6613 | 0.9555 | 83.5117 | 0.2200 |
| CellGemma Stage-1 only (rank-weight residual) | IRF7 | 0.0024 | 0.5275 | 0.0571 | 41.0569 | 16.6035 | 0.0400 |
| CellGemma Stage-1 only (rank-weight residual) | JAK2 | 0.4458 | 0.1764 | 4.6255 | 1.1902 | 93.9890 | 0.2300 |
| CellGemma Stage-1 only (rank-weight residual) | MYC | 0.0149 | 0.2165 | 0.4963 | 45.3461 | 4.2926 | 0.0100 |
| CellGemma Stage-1 only (rank-weight residual) | NFKBIA | 0.0031 | 0.7594 | 0.0721 | 39.9476 | 38.5265 | 0.2200 |
| CellGemma Stage-1 + train-only decoder | IFNGR1 | 0.3583 | 0.1030 | 3.7178 | 0.9629 | 90.0447 | 0.2200 |
| CellGemma Stage-1 + train-only decoder | IRF7 | 0.0018 | 0.7055 | 0.0483 | 41.0478 | 17.0329 | 0.0400 |
| CellGemma Stage-1 + train-only decoder | JAK2 | 0.4495 | 0.1288 | 4.6610 | 1.1812 | 89.4430 | 0.2300 |
| CellGemma Stage-1 + train-only decoder | MYC | 0.0162 | -0.0855 | 0.5222 | 45.1881 | 4.7080 | 0.0200 |
| CellGemma Stage-1 + train-only decoder | NFKBIA | 0.0032 | 0.7293 | 0.0727 | 39.9961 | 37.7703 | 0.2200 |

## Comparison with committed scPerturBench baseline rows (context, adapted vs committed)

Committed `Results/Genetic_perturbation/all_dataset_genetic_seed1.csv` raw Papalexi seed-1 rows (means over test perturbations; note their `pearson_distance` column stores correlation-like values matching our `pearson_delta`, and Wasserstein uses upstream OTT/pertpy):

| Method | DEG | MSE | Pearson (upstream column) | E-distance | symKL log2 | Wasserstein |
| --- | --- | --- | --- | --- | --- | --- |
| baseControl | 100 | 0.1731 | 0.0925 | 1.8842 | 25.6934 | 63.2580 |
| baseControl | 5000 | 0.0056 | 0.0052 | 0.9986 | 38.1307 | — |
| trainMean | 100 | 0.1581 | 0.5746 | 1.7221 | 25.6634 | 61.5169 |
| trainMean | 5000 | 0.0053 | 0.2728 | 0.9517 | 38.1265 | — |
| baseReg | 100 | 0.1623 | 0.3479 | 1.7726 | 25.6721 | 62.1051 |
| baseReg | 5000 | 0.0055 | 0.2068 | 0.9742 | 38.1307 | — |
| baseMLP | 100 | 0.2940 | 0.1897 | 3.7949 | 27.5528 | 76.3121 |
| baseMLP | 5000 | 0.0915 | 0.1388 | 13.1158 | 41.9532 | — |
| linearModel | 100 | 0.1571 | 0.4114 | 1.7188 | 25.6721 | 61.5031 |
| linearModel | 5000 | 0.0057 | 0.1977 | 1.0014 | 38.1399 | — |
| GEARS | 100 | 0.1732 | 0.2919 | 1.8111 | 25.8234 | 58.8598 |
| GEARS | 5000 | 0.0063 | 0.1007 | 1.0829 | 39.1601 | — |
| scGPT | 100 | 0.1423 | 0.3477 | 3.3383 | 25.8753 | 39.7971 |
| scGPT | 5000 | 0.0059 | 0.1974 | 8.1463 | 37.0591 | — |

### Adapter verification against committed baselines

| Baseline comparison | Metric | Our mean | Committed rows mean |
| --- | --- | --- | --- |
| control_deg100 | mse | 0.1755 | 0.1731 |
| control_deg100 | pearson_distance | -0.0957 | 0.0925 |
| control_deg100 | edistance | 1.8972 | 1.8842 |
| control_deg100 | sym_kldiv | 25.6858 | 25.6934 |
| control_deg100 | wasserstein | 48.7639 | 63.2580 |
| control_deg5000 | mse | 0.0056 | 0.0056 |
| control_deg5000 | pearson_distance | 0.0021 | 0.0052 |
| control_deg5000 | edistance | 1.2819 | 0.9986 |
| control_deg5000 | sym_kldiv | 38.1313 | 38.1307 |
| train_mean_deg100 | mse | 0.1647 | 0.1581 |
| train_mean_deg100 | pearson_distance | 0.4409 | 0.5746 |
| train_mean_deg100 | edistance | 1.7823 | 1.7221 |
| train_mean_deg100 | sym_kldiv | 25.6736 | 25.6634 |
| train_mean_deg100 | wasserstein | 48.9133 | 61.5169 |
| train_mean_deg5000 | mse | 0.0055 | 0.0053 |
| train_mean_deg5000 | pearson_distance | 0.2323 | 0.2728 |
| train_mean_deg5000 | edistance | 1.2614 | 0.9517 |
| train_mean_deg5000 | sym_kldiv | 38.1259 | 38.1265 |

Verification: MSE, symKL, and Pearson baselines are compared directly with committed `baseControl`/`trainMean` rows; E-distance can differ due pertpy-version diagonal conventions and DEG-list/synthetic-draw choices; Wasserstein is explicitly adapted Sinkhorn and should be compared within this run, not as upstream OTT parity.

### Result interpretation

- At DEG=100, CellGemma Stage-1 + train-only decoder achieves Pearson Δ 0.3162 (0.3755) vs mean-shift prompt prior 0.3536 and train-mean 0.4409. At DEG=5000 it is 0.2243 vs prompt prior 0.2229 and train-mean 0.2323.
- Stage-1-only rank-weight residuals at DEG=100: MSE 0.1635, E-distance 1.7825, Pearson Δ 0.3821, Common-DEG overlap 0.1440; compare with decoder MSE 0.1658, E-distance 1.8044, Pearson Δ 0.3162.
- Common-DEGs@5000 is near-saturated because the panel has only slightly more than 5,000 genes; rely on top-100 overlap and DEG=5000 Pearson/MSE instead.
- Result contract: `artifacts/papalexi_seed1/result_cellgemma_decoder.h5ad` contains 9,750 cells × 5,013 genes (control=2,000, imputed=3,875, stimulated=3,875; 5 test perturbations + control).

## Deviations, limitations, and blockers

- Official scPerturBench expects `result.h5ad` with `Expcategory` control/stimulated/imputed and runs `calPerformance_genetic.py` with `pertpy` distances. We ported the metrics into `benchmarks/scperturbench/metrics.py`; the result contract is written to `artifacts/papalexi_seed1/result_cellgemma_decoder.h5ad` when `--write-result-h5ad` is used.
- DEG lists use a vectorized Welch t-test against control, rather than scanpy's `rank_genes_groups` implementation; top-100/top-5000 gene sets may differ slightly. DEG lists are computed from benchmark data for evaluation only and never used for decoder fitting.
- Synthetic single-cell predictions use seeded Gaussian draws around predicted means with control-gene standard deviations (official `generateExp` analogue); upstream draws are unseeded. We cap top-5000 E-distance subsamples at 150 cells and Wasserstein at 300 cells for CPU tractability.
- This slice used only the deterministic train-split subset for the decoder: 14 decoder-train perturbations requested/available; decoder-train shortfall=4. All generations are single-draw at the official 8192-token budget (subject to model EOS before the cap).
- Papalexi's allowed GEARS perturbation set is small: 21 target genes after the default GO/essential-gene filter (14 train / 2 val / 5 test), so fewer than 20 train perturbations exist; all non-test allowed perturbations are generated.
- The train-split target MARCH8 is absent from kg_sentences.json; its prompt uses the explicit fallback text 'Gene knockdown: MARCH8' and is excluded from no evaluation test set (all 5 test targets have KG sentences).

## Artifacts and exact commands

- Code: `benchmarks/scperturbench/`; tests: `tests/`.
- Frozen split and plan: `splits/papalexi_seed1.json`, `splits/papalexi_seed1_plan.json`.
- Gitignored artifacts: `artifacts/` (dataset h5ad, prompts, per-condition generation JSONs, decoder, DEG cache, result h5ad under `artifacts/papalexi_seed1/`).
- Reports: `reports/scperturbench_papalexi_seed1_metrics.json`, `reports/scperturbench_papalexi_seed1_summary.csv`, `reports/scperturbench_papalexi_seed1_per_condition.csv`, `reports/scperturbench_papalexi_seed1_baseline_verification.json`.

```bash
uv run python -m benchmarks.scperturbench.prepare --dataset papalexi
uv run python -m benchmarks.scperturbench.generate --dataset papalexi --smoke --genes <GENE1> <GENE2> --max-tokens 1024
uv run python -m benchmarks.scperturbench.generate --dataset papalexi --max-tokens 8192
uv run python -m benchmarks.scperturbench.evaluate --dataset papalexi --write-result-h5ad
uv run python -m benchmarks.scperturbench.verify_baselines --dataset papalexi
uv run python -m benchmarks.scperturbench.report --dataset papalexi
uv run ruff check benchmarks tests
uv run ty check benchmarks tests
uv run pytest
```

_Plan reference: split SHA-256 `7ac139705369cfae4956644aa2d7d3759626cef0cd8ff4edc66bdd1813c77006`; generated 2026-12-18T06:48:11Z._
