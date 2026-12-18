# scPerturBench Frangieh Seed-1 Perturbation Generalization Report

**Report generated:** 2026-12-18T14:48:57Z

**Status:** first slice complete (51 / 51 generations: 31 test, 20 decoder-train, 0 extra non-test).

## Executive summary

- **Benchmark/task:** scPerturBench perturbation generalization, genetic single-gene, **Frangieh**, seed 1 (GEARS simulation split, 80% train genes).
- **Modality / caveat:** CRISPR knockout. Frangieh 2021 is a Perturb-CITE-seq CRISPR knockout screen in patient-derived melanoma cells, while CellGemma only exposes 'Gene knockdown: <kg sentence>'. Prompts use the knockdown text format; treat modality transfer as an approximation.
- **Frozen split:** `splits/frangieh_seed1.json`, split SHA-256 `cdc76cdb0f59957afcd3f098f751e56c166daae6221dca83e0431295ac1d8151`; counts train/val/test = 109/13/31; test set reproduces the committed scPerturBench seed-1 test genes exactly.
- **Leakage controls:** train-only mean-shift prior (train split only), fresh train-only ExpressionDecoder on generated training conditions, no shipped CellGemma decoders or `mean_delta_global.json` used.
- **Stage-1 generations completed:** 51 / 51 (total generation wall time 6.97 h; mean 492.2 s/condition; 16.36 tok/s).
- **Decoder:** fresh 13-input MLP trained on 15516 gene-level instances from 16 training conditions, early-stopped on 4 held-out train-split conditions; validation asymmetric MSE 0.00104.
- **Metric caveat:** metrics are **adapted ports** of the official scorer (details below); numbers are not claimed as official benchmark scores.

## Preflight and split verification

- Frangieh h5ad: 110188 cells × 5124 genes (`highly_variable_5000` = 5000), `X` equals `layers['logNor']`: True.
- Target genes: 211 raw, 153 retained after GEARS default perturbation-graph filter (`essential_all_data_pert_genes ∩ gene2go_all`); excluded: A2M, ACTA2, APOD, ATP1B1, BOLA2B, C19orf48, C6orf226, CD274, CD44, CDH19, CDKN2A, CDKN2B, CSPG4, CTSO, CXCR4, CYP27A1, EMP1, ENPP1, EVA1A, FBXO32, FMN1, FRZB, GPNMB, HLA-A, HLA-DRB5, HLA-F, HSPA1A, ITGA3, JMJD7, KDR, LGALS3, LGALS3BP, LY96, MC1R, MIA, NGFR, NMRK1, NSG1, NT5E, PIK3IP1, RBP7, RTP4, S100B, SERPINA3, SERPINE2, SLC22A18, SLC26A2, SPESP1, SPINT1, ST6GALNAC2, TAPBPL, TIMP2, TIMP3, TM4SF1, TRIM22, TSC22D3, TTLL1, UCN2.
- Controls: 2000 cells, control pseudobulk mean log1p sum 1599.48.
- HGNC symbols: 211 target genes; var symbols not all-uppercase: 52 (normalized to uppercase in prompts); uppercase unique: True.
- `kg_sentences.json`: 19881 keys; missing target genes: ['C19orf48']; missing variable genes: 31 (tokens outside vocabulary are dropped by parser; prompts use available panel genes).
- Prompt KG fallback handling: missing prompt targets=none; fallback used for=none (prompt text `Gene knockdown: <SYMBOL>` when no KG sentence exists).
- Test genes verified against committed `Results/Genetic_perturbation/all_dataset_genetic_seed1.csv`: True (AEBP1, BOLA2, BZW2, CCT3, CDK4, CDKN1A, CKS1B, DDX39A, FSTL3, HLA-B, HNRNPA1, HNRNPC, IFNGR1, ISYNA1, KCNN4, KLF4, MT2A, NACA, NONO, NPC2, PPA1, PUF60, SDC3, SNRPG, SOX4, STAT3, STOM, TFAP2A, TIMM50, TIMP1, TPP1).
- Source hashes: h5ad `fc7eea636a52cf376c7f92f53e2f8f86b46112f2836ffe78d83c8603f22aca41`, gene2go `f145c5e84a53048d87942a417d870a4f2d8db50200b96e492b358c13aba8c771`, essential `46c3dfe354d8ad5c0da22c69f3d0ca451987b1a61ed9d984279b22b9565ff8d7`.

## Deterministic prompts and generation

- Prompt template: exact CellGemma model-card preamble/order with Gemma-4 turn wrapper (`<|turn>user\n...<turn|>\n<|turn>model\n`; llama.cpp adds BOS).
- Perturbation text: `Gene knockdown: <kg_sentences.json[GENE]>` (or explicit symbol fallback when KG sentence absent); `Source:` top 1,000 expressed genes from control pseudobulk; `Mean Global prediction:` top 1,000 of `max(0, ctrl + train_only_mean_delta)`; mean shift uses only the 109 seed-1 train perturbations.
- Pre-registered prompt manifest: `artifacts/frangieh_seed1/prompt_manifest.json` (51 conditions; hashes recorded before generation).
- Requested decoder-train count: 20; decoder-train selected: 20; extra non-test prompts: 0; shortfall: 0.
- Generation settings: model `cellgemma/cellgemma-e4b` via Bifrost `127.0.0.1:8081/v1/completions`, T=0.7, top_p=0.95, top_k=64, stop `<turn|>`/`<eos>`, max_new_tokens=8192, one draw, sequential.
- Parse stats (all 51 generations): up=26838, down=22455, duplicates=18866, conflicts=403, unknown_genes=137130.
- Completion tokens: min=1033, max=8192; conditions stopping before 8192 tokens: KLF4.
- Early-EOS / short-output caveat: 1 / 51 generations terminated before the 8192-token cap; the decoder training set and evaluation therefore reflect the model's actual early-stopping behavior on this dataset, and short outputs yield fewer emitted genes/decoder instances.
- Test-only wall time: 4.19 h (31 conditions, mean 486.8 s); train-decoder wall time: 2.78 h (20 conditions, mean 500.6 s); extra non-test wall time: 0.00 h (0 conditions).

## Decoder training

- Architecture: 12 sequence/task features + baseline expression input → hidden [32, 32, 32] → 1; BatchNorm + ReLU + bounded exponential non-negativity (`max_exp_arg=88.0`); asymmetric MSE α=50.0.
- Trained **only** on generated Stage-1 outputs for the 20 deterministic train-split perturbations; fit conditions (16): ACSL3, AHNAK, APOE, ARMC6, C1QBP, CCND1, CCND2, CD151, CD47, CD59, CD63, CDC123, CHCHD2, CITED1, CMSS1, CORO1A; validation train-split conditions (4): CST3, CTPS1, CTSA, CTSB.
- Instances: 15516 train / 3761 val; best val asymmetric MSE 0.001044; epochs run 300.

## Results (adapted scPerturBench metrics)

All numbers below are means over the test perturbations with standard deviation in parentheses. **Adapted metrics**: `pearson_delta` is Pearson correlation of predicted vs true perturbation means (higher is better); `pearson_distance = 1 - pearson_delta`; symmetric KL is `log2(raw Gaussian symKL + 1)` as in scPerturBench; MSE/Pearson/E-distance use full cells for DEG=100 (subsampled to max 150 cells for DEG=5000 E-distance); Wasserstein is adapted entropic Sinkhorn on ≤300 cells at DEG=100. DEG lists use our Welch t-test implementation (evaluation-only).

### DEG subset: top 100

| Method | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein (adapted) | Common-DEG overlap | Common-DEG Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control/no-change | 0.0079 (0.0164) | 0.0241 (0.1407) | 0.2071 (0.2854) | 42.3624 (7.8451) | 25.7896 (12.3632) | 0.0168 (0.0119) | 0.0085 (0.0061) |
| train-only mean-shift / prompt prior | 0.0068 (0.0155) | 0.3389 (0.2152) | 0.1914 (0.2852) | 42.3497 (7.8436) | 25.6553 (12.4337) | 0.0658 (0.0395) | 0.0344 (0.0212) |
| train mean expression | 0.0068 (0.0155) | 0.3413 (0.2028) | 0.1930 (0.2908) | 42.3555 (7.8444) | 25.7124 (12.3276) | 0.0658 (0.0395) | 0.0344 (0.0212) |
| CellGemma Stage-1 only (rank-weight residual) | 0.0111 (0.0199) | 0.2384 (0.2345) | 0.2634 (0.3364) | 42.6629 (7.8690) | 26.1502 (12.6404) | 0.0303 (0.0285) | 0.0156 (0.0150) |
| CellGemma Stage-1 + train-only decoder | 0.0069 (0.0157) | 0.3436 (0.1892) | 0.1938 (0.2934) | 42.3567 (7.8470) | 25.6344 (12.1835) | 0.0655 (0.0405) | 0.0343 (0.0217) |

### DEG subset: top 5000

| Method | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein (adapted) | Common-DEG overlap | Common-DEG Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control/no-change | 0.0018 (0.0017) | -0.0034 (0.0195) | 0.7216 (0.1973) | 40.4603 (0.7634) | — | 0.9759 (0.0010) | 0.9530 (0.0018) |
| train-only mean-shift / prompt prior | 0.0016 (0.0016) | 0.1741 (0.0610) | 0.7075 (0.1924) | 40.4554 (0.7571) | — | 0.9779 (0.0007) | 0.9567 (0.0013) |
| train mean expression | 0.0017 (0.0017) | 0.1755 (0.0623) | 0.7108 (0.1968) | 40.4568 (0.7591) | — | 0.9779 (0.0007) | 0.9567 (0.0013) |
| CellGemma Stage-1 only (rank-weight residual) | 0.0042 (0.0016) | 0.0832 (0.0576) | 0.9910 (0.1912) | 41.5829 (0.5851) | — | 0.9782 (0.0008) | 0.9573 (0.0015) |
| CellGemma Stage-1 + train-only decoder | 0.0017 (0.0017) | 0.1702 (0.0666) | 0.7106 (0.1990) | 40.4593 (0.7656) | — | 0.9782 (0.0008) | 0.9573 (0.0015) |

## Per-perturbation results (top-100 DEG subset)

| Method | Perturbation | MSE | Pearson Δ | E-distance | symKL log2 | Wasserstein | Common-DEG overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CellGemma Stage-1 only (rank-weight residual) | AEBP1 | 0.0148 | 0.1605 | 0.2229 | 42.9710 | 35.2270 | 0.0300 |
| CellGemma Stage-1 only (rank-weight residual) | BOLA2 | 0.0041 | 0.3632 | 0.0957 | 44.6031 | 17.8257 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | BZW2 | 0.0086 | 0.1725 | 0.1379 | 43.0614 | 34.8799 | 0.0300 |
| CellGemma Stage-1 only (rank-weight residual) | CCT3 | 0.0105 | 0.3865 | 0.5684 | 46.0944 | 5.7096 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | CDK4 | 0.0060 | 0.3703 | 0.1137 | 43.6395 | 27.4621 | 0.0300 |
| CellGemma Stage-1 only (rank-weight residual) | CDKN1A | 0.0306 | -0.3402 | 0.4339 | 42.6859 | 42.7975 | 0.0900 |
| CellGemma Stage-1 only (rank-weight residual) | CKS1B | 0.0067 | 0.5803 | 0.1123 | 43.2917 | 41.4896 | 0.1100 |
| CellGemma Stage-1 only (rank-weight residual) | DDX39A | 0.0056 | 0.2096 | 0.1260 | 44.2584 | 18.8610 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | FSTL3 | 0.0037 | 0.3203 | 0.0644 | 42.6352 | 32.3897 | 0.0100 |
| CellGemma Stage-1 only (rank-weight residual) | HLA-B | 0.0050 | 0.3762 | 0.0990 | 44.3537 | 25.0419 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | HNRNPA1 | 0.0069 | 0.5302 | 0.1274 | 43.8480 | 30.3314 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | HNRNPC | 0.0041 | 0.0717 | 0.2420 | 45.6400 | 6.0192 | 0.0000 |
| CellGemma Stage-1 only (rank-weight residual) | IFNGR1 | 0.1150 | 0.0989 | 1.4785 | 0.8621 | 58.7407 | 0.1100 |
| CellGemma Stage-1 only (rank-weight residual) | ISYNA1 | 0.0037 | 0.2777 | 0.0805 | 44.1289 | 20.0733 | 0.0100 |
| CellGemma Stage-1 only (rank-weight residual) | KCNN4 | 0.0057 | 0.1949 | 0.1025 | 42.8377 | 30.5529 | 0.0300 |
| CellGemma Stage-1 only (rank-weight residual) | KLF4 | 0.0113 | 0.0250 | 0.1897 | 45.0048 | 28.7157 | 0.0700 |
| CellGemma Stage-1 only (rank-weight residual) | MT2A | 0.0117 | 0.2694 | 0.2072 | 43.5289 | 27.4621 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | NACA | 0.0095 | -0.3336 | 1.2360 | 47.5052 | 6.3984 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | NONO | 0.0103 | 0.2243 | 0.1700 | 43.1505 | 30.9468 | 0.0300 |
| CellGemma Stage-1 only (rank-weight residual) | NPC2 | 0.0042 | 0.7001 | 0.0852 | 43.4823 | 24.1272 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | PPA1 | 0.0077 | -0.1682 | 0.4125 | 46.2809 | 4.8326 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | PUF60 | 0.0061 | 0.4753 | 0.1779 | 45.1168 | 13.5411 | 0.0400 |
| CellGemma Stage-1 only (rank-weight residual) | SDC3 | 0.0033 | 0.4004 | 0.0639 | 42.8918 | 30.5446 | 0.0100 |
| CellGemma Stage-1 only (rank-weight residual) | SNRPG | 0.0042 | 0.4298 | 0.8247 | 47.0692 | 5.1118 | 0.0000 |
| CellGemma Stage-1 only (rank-weight residual) | SOX4 | 0.0074 | 0.1953 | 0.1253 | 43.3056 | 28.5429 | 0.0300 |
| CellGemma Stage-1 only (rank-weight residual) | STAT3 | 0.0085 | 0.1617 | 0.1325 | 42.7057 | 39.4727 | 0.0200 |
| CellGemma Stage-1 only (rank-weight residual) | STOM | 0.0046 | 0.3115 | 0.0790 | 42.9983 | 33.3095 | 0.0000 |
| CellGemma Stage-1 only (rank-weight residual) | TFAP2A | 0.0091 | 0.1135 | 0.1418 | 42.6508 | 39.3838 | 0.0500 |
| CellGemma Stage-1 only (rank-weight residual) | TIMM50 | 0.0038 | 0.4822 | 0.0965 | 44.5169 | 17.1290 | 0.0000 |
| CellGemma Stage-1 only (rank-weight residual) | TIMP1 | 0.0068 | 0.1607 | 0.1228 | 43.7023 | 28.6198 | 0.0300 |
| CellGemma Stage-1 only (rank-weight residual) | TPP1 | 0.0048 | 0.1700 | 0.0938 | 43.7284 | 25.1159 | 0.0300 |
| CellGemma Stage-1 + train-only decoder | AEBP1 | 0.0028 | 0.4656 | 0.0511 | 42.6246 | 33.5654 | 0.1400 |
| CellGemma Stage-1 + train-only decoder | BOLA2 | 0.0038 | 0.2353 | 0.0896 | 44.2949 | 17.8758 | 0.0400 |
| CellGemma Stage-1 + train-only decoder | BZW2 | 0.0040 | 0.5633 | 0.0710 | 43.0330 | 34.3191 | 0.1200 |
| CellGemma Stage-1 + train-only decoder | CCT3 | 0.0040 | 0.0663 | 0.3399 | 46.0092 | 5.4933 | 0.0200 |
| CellGemma Stage-1 + train-only decoder | CDK4 | 0.0047 | 0.3717 | 0.0900 | 43.3308 | 26.7521 | 0.0400 |
| CellGemma Stage-1 + train-only decoder | CDKN1A | 0.0047 | 0.3539 | 0.0949 | 42.3941 | 41.1776 | 0.0600 |
| CellGemma Stage-1 + train-only decoder | CKS1B | 0.0053 | 0.4118 | 0.0905 | 42.4899 | 40.5803 | 0.1000 |
| CellGemma Stage-1 + train-only decoder | DDX39A | 0.0042 | 0.2817 | 0.0963 | 44.2011 | 18.3603 | 0.0100 |
| CellGemma Stage-1 + train-only decoder | FSTL3 | 0.0022 | 0.6038 | 0.0433 | 42.4839 | 31.5531 | 0.0600 |
| CellGemma Stage-1 + train-only decoder | HLA-B | 0.0045 | 0.4501 | 0.0908 | 44.0586 | 24.9946 | 0.1000 |
| CellGemma Stage-1 + train-only decoder | HNRNPA1 | 0.0068 | 0.4772 | 0.1231 | 43.7420 | 29.6417 | 0.1000 |
| CellGemma Stage-1 + train-only decoder | HNRNPC | 0.0025 | 0.2502 | 0.1886 | 45.4270 | 5.9539 | 0.0200 |
| CellGemma Stage-1 + train-only decoder | IFNGR1 | 0.0910 | 0.1578 | 1.2051 | 0.7491 | 55.0937 | 0.1000 |
| CellGemma Stage-1 + train-only decoder | ISYNA1 | 0.0028 | 0.4129 | 0.0643 | 43.8639 | 19.8667 | 0.0600 |
| CellGemma Stage-1 + train-only decoder | KCNN4 | 0.0029 | 0.4170 | 0.0607 | 42.7193 | 30.0313 | 0.0900 |
| CellGemma Stage-1 + train-only decoder | KLF4 | 0.0036 | 0.1943 | 0.0708 | 43.0133 | 28.0328 | 0.0300 |
| CellGemma Stage-1 + train-only decoder | MT2A | 0.0031 | 0.5356 | 0.0739 | 43.2868 | 26.5623 | 0.0800 |
| CellGemma Stage-1 + train-only decoder | NACA | 0.0060 | -0.2650 | 1.1164 | 47.4321 | 6.0288 | 0.0000 |
| CellGemma Stage-1 + train-only decoder | NONO | 0.0075 | 0.4241 | 0.1284 | 43.0339 | 30.9488 | 0.0600 |
| CellGemma Stage-1 + train-only decoder | NPC2 | 0.0054 | 0.2622 | 0.1044 | 43.2895 | 23.8070 | 0.0700 |
| CellGemma Stage-1 + train-only decoder | PPA1 | 0.0044 | 0.2652 | 0.3033 | 46.2233 | 4.7420 | 0.0000 |
| CellGemma Stage-1 + train-only decoder | PUF60 | 0.0063 | 0.1195 | 0.1820 | 45.0398 | 13.2778 | 0.0600 |
| CellGemma Stage-1 + train-only decoder | SDC3 | 0.0027 | 0.4586 | 0.0540 | 42.8507 | 31.0313 | 0.1000 |
| CellGemma Stage-1 + train-only decoder | SNRPG | 0.0034 | 0.0304 | 0.7810 | 47.0234 | 5.0396 | 0.0000 |
| CellGemma Stage-1 + train-only decoder | SOX4 | 0.0025 | 0.5561 | 0.0508 | 42.8338 | 28.0515 | 0.1200 |
| CellGemma Stage-1 + train-only decoder | STAT3 | 0.0060 | 0.4010 | 0.0978 | 42.4945 | 39.3760 | 0.1000 |
| CellGemma Stage-1 + train-only decoder | STOM | 0.0035 | 0.5027 | 0.0631 | 42.5053 | 33.3844 | 0.1400 |
| CellGemma Stage-1 + train-only decoder | TFAP2A | 0.0042 | 0.3333 | 0.0751 | 42.5259 | 38.7505 | 0.0700 |
| CellGemma Stage-1 + train-only decoder | TIMM50 | 0.0041 | 0.2566 | 0.1009 | 44.3719 | 17.2203 | 0.0400 |
| CellGemma Stage-1 + train-only decoder | TIMP1 | 0.0024 | 0.5605 | 0.0537 | 42.8214 | 28.3354 | 0.0600 |
| CellGemma Stage-1 + train-only decoder | TPP1 | 0.0023 | 0.4989 | 0.0521 | 42.8909 | 24.8196 | 0.0400 |

## Comparison with committed scPerturBench baseline rows (context, adapted vs committed)

Committed `Results/Genetic_perturbation/all_dataset_genetic_seed1.csv` raw Frangieh seed-1 rows (means over test perturbations; note their `pearson_distance` column stores correlation-like values matching our `pearson_delta`, and Wasserstein uses upstream OTT/pertpy):

| Method | DEG | MSE | Pearson (upstream column) | E-distance | symKL log2 | Wasserstein |
| --- | --- | --- | --- | --- | --- | --- |
| baseControl | 100 | 0.0082 | 0.0489 | 0.2118 | 42.3632 | 32.4855 |
| baseControl | 5000 | 0.0018 | 0.0054 | 0.3558 | 40.4607 | — |
| trainMean | 100 | 0.0068 | 0.3538 | 0.1937 | 42.3496 | 32.3369 |
| trainMean | 5000 | 0.0017 | 0.1738 | 0.3442 | 40.4508 | — |
| baseReg | 100 | 0.0062 | 0.3662 | 0.1845 | 42.3567 | 32.2601 |
| baseReg | 5000 | 0.0020 | 0.1495 | 0.3803 | 40.4550 | — |
| baseMLP | 100 | 0.0614 | 0.1130 | 0.9776 | 42.3587 | 38.2892 |
| baseMLP | 5000 | 0.0562 | 0.0182 | 6.0815 | 40.5408 | — |
| linearModel | 100 | 0.0064 | 0.3999 | 0.1853 | 42.3514 | 32.2523 |
| linearModel | 5000 | 0.0017 | 0.1759 | 0.3466 | 40.4542 | — |
| GEARS | 100 | 0.0070 | 0.3006 | 0.1715 | 42.3321 | 31.0916 |
| GEARS | 5000 | 0.0017 | 0.1450 | 0.3520 | 41.2167 | — |
| scGPT | 100 | 0.0061 | 0.5858 | 2.4274 | 32.6697 | 18.3862 |
| scGPT | 5000 | 0.0010 | 0.3272 | 18.6823 | 30.0863 | — |

### Adapter verification against committed baselines

| Baseline comparison | Metric | Our mean | Committed rows mean |
| --- | --- | --- | --- |
| control_deg100 | mse | 0.0079 | 0.0082 |
| control_deg100 | pearson_distance | 0.0241 | 0.0489 |
| control_deg100 | edistance | 0.2071 | 0.2118 |
| control_deg100 | sym_kldiv | 42.3624 | 42.3632 |
| control_deg100 | wasserstein | 25.7896 | 32.4855 |
| control_deg5000 | mse | 0.0018 | 0.0018 |
| control_deg5000 | pearson_distance | -0.0034 | 0.0054 |
| control_deg5000 | edistance | 0.7216 | 0.3558 |
| control_deg5000 | sym_kldiv | 40.4603 | 40.4607 |
| train_mean_deg100 | mse | 0.0068 | 0.0068 |
| train_mean_deg100 | pearson_distance | 0.3413 | 0.3538 |
| train_mean_deg100 | edistance | 0.1930 | 0.1937 |
| train_mean_deg100 | sym_kldiv | 42.3555 | 42.3496 |
| train_mean_deg100 | wasserstein | 25.7124 | 32.3369 |
| train_mean_deg5000 | mse | 0.0017 | 0.0017 |
| train_mean_deg5000 | pearson_distance | 0.1755 | 0.1738 |
| train_mean_deg5000 | edistance | 0.7108 | 0.3442 |
| train_mean_deg5000 | sym_kldiv | 40.4568 | 40.4508 |

Verification: MSE, symKL, and Pearson baselines are compared directly with committed `baseControl`/`trainMean` rows; E-distance can differ due pertpy-version diagonal conventions and DEG-list/synthetic-draw choices; Wasserstein is explicitly adapted Sinkhorn and should be compared within this run, not as upstream OTT parity.

### Result interpretation

- At DEG=100, CellGemma Stage-1 + train-only decoder achieves Pearson Δ 0.3436 (0.1892) vs mean-shift prompt prior 0.3389 and train-mean 0.3413. At DEG=5000 it is 0.1702 vs prompt prior 0.1741 and train-mean 0.1755.
- Stage-1-only rank-weight residuals at DEG=100: MSE 0.0111, E-distance 0.2634, Pearson Δ 0.2384, Common-DEG overlap 0.0303; compare with decoder MSE 0.0069, E-distance 0.1938, Pearson Δ 0.3436.
- Common-DEGs@5000 is near-saturated because the panel has only slightly more than 5,000 genes; rely on top-100 overlap and DEG=5000 Pearson/MSE instead.
- Result contract: `artifacts/frangieh_seed1/result_cellgemma_decoder.h5ad` contains 31,316 cells × 5,124 genes (control=2,000, imputed=14,658, stimulated=14,658; 31 test perturbations + control).

## Deviations, limitations, and blockers

- Official scPerturBench expects `result.h5ad` with `Expcategory` control/stimulated/imputed and runs `calPerformance_genetic.py` with `pertpy` distances. We ported the metrics into `benchmarks/scperturbench/metrics.py`; the result contract is written to `artifacts/frangieh_seed1/result_cellgemma_decoder.h5ad` when `--write-result-h5ad` is used.
- DEG lists use a vectorized Welch t-test against control, rather than scanpy's `rank_genes_groups` implementation; top-100/top-5000 gene sets may differ slightly. DEG lists are computed from benchmark data for evaluation only and never used for decoder fitting.
- Synthetic single-cell predictions use seeded Gaussian draws around predicted means with control-gene standard deviations (official `generateExp` analogue); upstream draws are unseeded. We cap top-5000 E-distance subsamples at 150 cells and Wasserstein at 300 cells for CPU tractability.
- This slice used only the deterministic train-split subset for the decoder: 20 decoder-train perturbations requested/available; decoder-train shortfall=0. All generations are single-draw at the official 8192-token budget (subject to model EOS before the cap).
- Frangieh's raw h5ad contains three treatment contexts (Control, IFNγ, Co-culture) for each perturbation. Following the scPerturBench perturbation-genetic scripts, we pool cells across these conditions: control pseudobulk is computed from all control cells and each perturbation's ground-truth mean pools its cells across all three contexts. CellGemma's prompt format has no slot for these treatment conditions; this context pooling is a benchmark-inherited caveat.
- Frangieh has 5093 of 5124 panel genes present in kg_sentences.json and all selected test/train target genes have KG sentences; prompt parsing drops tokens outside the 5124-gene benchmark panel.

## Artifacts and exact commands

- Code: `benchmarks/scperturbench/`; tests: `tests/`.
- Frozen split and plan: `splits/frangieh_seed1.json`, `splits/frangieh_seed1_plan.json`.
- Gitignored artifacts: `artifacts/` (dataset h5ad, prompts, per-condition generation JSONs, decoder, DEG cache, result h5ad under `artifacts/frangieh_seed1/`).
- Reports: `reports/scperturbench_frangieh_seed1_metrics.json`, `reports/scperturbench_frangieh_seed1_summary.csv`, `reports/scperturbench_frangieh_seed1_per_condition.csv`, `reports/scperturbench_frangieh_seed1_baseline_verification.json`.

```bash
uv run python -m benchmarks.scperturbench.prepare --dataset frangieh
uv run python -m benchmarks.scperturbench.generate --dataset frangieh --smoke --genes <GENE1> <GENE2> --max-tokens 1024
uv run python -m benchmarks.scperturbench.generate --dataset frangieh --max-tokens 8192
uv run python -m benchmarks.scperturbench.evaluate --dataset frangieh --write-result-h5ad
uv run python -m benchmarks.scperturbench.verify_baselines --dataset frangieh
uv run python -m benchmarks.scperturbench.report --dataset frangieh
uv run ruff check benchmarks tests
uv run ty check benchmarks tests
uv run pytest
```

_Plan reference: split SHA-256 `cdc76cdb0f59957afcd3f098f751e56c166daae6221dca83e0431295ac1d8151`; generated 2026-12-18T06:48:25Z._
