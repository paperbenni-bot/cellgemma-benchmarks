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

## Slice results (2026-12-18)

- [Adamson seed 1](reports/scperturbench_adamson_seed1.md): 15 test +
  20 train-only decoder perturbations; complete adapted metrics, baselines,
  and leakage controls.
- [Papalexi seed 1](reports/scperturbench_papalexi_seed1.md): 5 test +
  14 train (2 extra non-test prompts; all 21 allowed perturbations);
  CRISPR-knockout vs knockdown interface caveat documented.
- Frangieh seed 1 split and plan are frozen under `splits/`; generation/report
  pending or in progress.
