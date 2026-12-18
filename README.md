# cellgemma-benchmarks

External, leakage-aware benchmark evaluations for **CellGemma E4B**
(`google/cellgemma-e4b`), the single-cell perturbation foundation model from
Google DeepMind. This repo collects survey notes, split manifests, adapters, and
evaluation results for benchmarks that fit CellGemma's native two-stage
`baseline expression + perturbation -> ranked residual DEGs -> ExpressionDecoder`
workflow.

## Survey

- [External benchmark survey (2026-12-18)](docs/benchmark-survey.md) —
  comparison of scPerturBench, PerturBench, Virtual Cell Challenge 2026/2025,
  CellGemma's own 32-split protocol, and other frameworks; leakage analysis;
  2026 independent audits; prioritized recommendation and concrete first
  execution slices.

**Current recommendation:** start with **scPerturBench perturbation
generalization (genetic single-gene, Adamson seed 1, then Papalexi/Frangieh)**
using fresh train-only decoders and simple baselines. VCC 2026 is closed and
its ground truth is not public; OpenProblems was already a negative result.

## First slice result (2026-12-18)

Completed the scPerturBench Adamson seed-1 first slice (15 test perturbations
+ 20 train-only decoder perturbations, 35 Stage-1 generations at 8192 tokens):
see [reports/scperturbench_adamson_seed1.md](reports/scperturbench_adamson_seed1.md)
for adapted metrics, baseline comparisons, leakage controls, and limitations.
