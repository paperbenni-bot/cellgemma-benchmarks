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
- [Frangieh seed 1](reports/scperturbench_frangieh_seed1.md): 31 test +
  20 train-only decoder perturbations; CRISPR-knockout modality and pooled
  Control/IFNγ/Co-culture treatment-context caveats documented.
- Headline adapted DEG=100 Pearson Δ: Adamson 0.6939 vs prompt prior 0.7030;
  Papalexi 0.3162 vs prompt prior 0.3536 (train-mean 0.4409); Frangieh 0.3436
  vs prompt prior 0.3389 (train-mean 0.3413). All slices are single-draw and
  use freshly trained train-only decoders; see individual reports for full
  adapted metrics, baseline verification, and limitations.
