"""Generate the Markdown report from frozen manifests and evaluation artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .config import ARTIFACTS_DIR, REPORTS_DIR, SPLITS_DIR
from .datasets import get_dataset_spec


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def generation_stats(
    artifact_dir: Path,
    split: dict[str, Any],
    prompt_manifest: dict[str, Any],
) -> dict[str, Any]:
    gen_dir = artifact_dir / "generations" / "full"
    test_genes = set(split["test"])
    train_genes = set(prompt_manifest["decoder_train_genes"])
    extra_genes = set(prompt_manifest.get("extra_prompt_genes", []))
    expected = sorted(test_genes | train_genes | extra_genes)
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for gene in expected:
        path = gen_dir / f"{gene}.json"
        if not path.exists():
            missing.append(gene)
            continue
        rec = load_json(path)
        if rec.get("status") != "ok":
            missing.append(gene)
            continue
        records.append(rec)

    def summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
        wall = [float(r.get("wall_seconds", 0.0)) for r in recs]
        tokens = [int(r.get("usage", {}).get("completion_tokens", 0)) for r in recs]
        stats = [r.get("parse_stats", {}) for r in recs]
        return {
            "n": len(recs),
            "total_wall_seconds": sum(wall),
            "mean_wall_seconds": sum(wall) / len(wall) if wall else 0.0,
            "total_completion_tokens": sum(tokens),
            "mean_completion_tokens": sum(tokens) / len(tokens) if tokens else 0.0,
            "tokens_per_second": (sum(tokens) / sum(wall)) if sum(wall) > 0 else None,
            "parsed_up": sum(int(s.get("parsed_up", 0)) for s in stats),
            "parsed_down": sum(int(s.get("parsed_down", 0)) for s in stats),
            "duplicates": sum(int(s.get("duplicates", 0)) for s in stats),
            "conflicts": sum(int(s.get("conflicts", 0)) for s in stats),
            "unknown_genes": sum(int(s.get("unknown_genes", 0)) for s in stats),
        }

    return {
        "expected": len(expected),
        "missing": missing,
        "all": summarize(records),
        "test": summarize([r for r in records if r["target_gene"] in test_genes]),
        "train": summarize([r for r in records if r["target_gene"] in train_genes]),
        "extra": summarize([r for r in records if r["target_gene"] in extra_genes]),
        "records": records,
    }


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adamson", choices=["adamson", "papalexi", "frangieh"])
    args = parser.parse_args()
    spec = get_dataset_spec(args.dataset)
    split = load_json(SPLITS_DIR / f"{spec.split_id}.json")
    plan = load_json(SPLITS_DIR / f"{spec.split_id}_plan.json")
    artifact_dir = ARTIFACTS_DIR / spec.split_id
    preflight = load_json(artifact_dir / "preflight.json")
    prompt_manifest = load_json(artifact_dir / "prompt_manifest.json")
    metrics = load_json(REPORTS_DIR / f"scperturbench_{spec.split_id}_metrics.json")
    verification = load_json(
        REPORTS_DIR / f"scperturbench_{spec.split_id}_baseline_verification.json"
    )
    decoder_config = load_json(artifact_dir / "decoder" / "config.json")
    gen = generation_stats(artifact_dir, split, prompt_manifest)
    dt = decoder_config["training_report"]
    lines: list[str] = []
    lines.append(f"# scPerturBench {spec.display_name} Seed-1 Perturbation Generalization Report")
    lines.append("")
    lines.append(f"**Report generated:** {datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    lines.append("")
    lines.append(
        f"**Status:** first slice complete ({gen['all']['n']} / {gen['expected']} generations: "
        f"{len(split['test'])} test, {len(prompt_manifest['decoder_train_genes'])} decoder-train, "
        f"{len(prompt_manifest.get('extra_prompt_genes', []))} extra non-test)."
    )
    lines.append("")
    lines.append("## Executive summary")
    lines.append("")
    lines.append(
        f"- **Benchmark/task:** scPerturBench perturbation generalization, genetic single-gene, "
        f"**{spec.display_name}**, seed 1 (GEARS simulation split, 80% train genes)."
    )
    lines.append(f"- **Modality / caveat:** {spec.modality}. {spec.modality_caveat}")
    lines.append(
        f"- **Frozen split:** `splits/{spec.split_id}.json`, split SHA-256 "
        f"`{split['split_sha256']}`; counts train/val/test = "
        f"{split['counts']['train']}/{split['counts']['val']}/{split['counts']['test']}; "
        "test set reproduces the committed scPerturBench seed-1 test genes exactly."
    )
    lines.append(
        "- **Leakage controls:** train-only mean-shift prior (train split only), fresh "
        "train-only ExpressionDecoder on generated training conditions, no shipped CellGemma "
        "decoders or `mean_delta_global.json` used."
    )
    lines.append(
        f"- **Stage-1 generations completed:** {gen['all']['n']} / {gen['expected']} "
        f"(total generation wall time {gen['all']['total_wall_seconds'] / 3600:.2f} h; "
        f"mean {gen['all']['mean_wall_seconds']:.1f} s/condition; "
        f"{fmt(gen['all']['tokens_per_second'], 2)} tok/s)."
    )
    lines.append(
        f"- **Decoder:** fresh 13-input MLP trained on {dt['n_instances_train']} gene-level "
        f"instances from {len(dt['train_conditions'])} training conditions, early-stopped on "
        f"{len(dt['val_conditions'])} held-out train-split conditions; validation asymmetric "
        f"MSE {fmt(dt['best_val_asymmetric_mse'], 5)}."
    )
    lines.append(
        "- **Metric caveat:** metrics are **adapted ports** of the official scorer (details "
        "below); numbers are not claimed as official benchmark scores."
    )
    lines.append("")
    lines.append("## Preflight and split verification")
    lines.append("")
    pf = preflight["preflight"]
    lines.append(
        f"- {spec.display_name} h5ad: {pf['n_obs']} cells × {pf['n_vars']} genes "
        f"(`highly_variable_5000` = {pf['n_hvg5000']}), `X` equals `layers['logNor']`: "
        f"{pf['x_is_logNor']}."
    )
    lines.append(
        f"- Target genes: {pf['n_target_genes']} raw, "
        f"{split['preprocessing_filter']['n_target_genes_allowed']} retained after GEARS "
        "default perturbation-graph filter "
        "(`essential_all_data_pert_genes ∩ gene2go_all`); excluded: "
        f"{', '.join(split['preprocessing_filter']['excluded_genes'])}."
    )
    lines.append(
        f"- Controls: {pf['n_controls']} cells, control pseudobulk mean log1p sum "
        f"{fmt(pf['control_mean_sum'], 2)}."
    )
    lines.append(
        f"- HGNC symbols: {pf['n_target_genes']} target genes; var symbols not all-uppercase: "
        f"{pf['var_names_not_uppercase_count']} (normalized to uppercase in prompts); uppercase "
        f"unique: {pf['var_symbols_unique_after_upper']}."
    )
    lines.append(
        f"- `kg_sentences.json`: {pf['kg_keys']} keys; missing target genes: "
        f"{pf['kg_missing_targets'] or 'none'}; missing variable genes: "
        f"{pf['kg_missing_var_count']} (tokens outside vocabulary are dropped by parser; "
        "prompts use available panel genes)."
    )
    lines.append(
        f"- Prompt KG fallback handling: missing prompt targets="
        f"{prompt_manifest.get('kg_missing_prompt_genes') or 'none'}; fallback used for="
        f"{prompt_manifest.get('kg_fallback_genes') or 'none'} (prompt text "
        "`Gene knockdown: <SYMBOL>` when no KG sentence exists)."
    )
    lines.append(
        f"- Test genes verified against committed "
        "`Results/Genetic_perturbation/all_dataset_genetic_seed1.csv`: "
        f"{split['official_seed1_test_verification']['matches_committed_results']} "
        f"({', '.join(split['test'])})."
    )
    lines.append(
        f"- Source hashes: h5ad `{split['source']['h5ad_sha256']}`, gene2go "
        f"`{split['source']['gene2go_all_sha256']}`, essential "
        f"`{split['source']['essential_all_data_pert_genes_sha256']}`."
    )
    lines.append("")
    lines.append("## Deterministic prompts and generation")
    lines.append("")
    lines.append(
        "- Prompt template: exact CellGemma model-card preamble/order with Gemma-4 turn wrapper "
        "(`<|turn>user\\n...<turn|>\\n<|turn>model\\n`; llama.cpp adds BOS)."
    )
    lines.append(
        "- Perturbation text: `Gene knockdown: <kg_sentences.json[GENE]>` (or explicit symbol "
        "fallback when KG sentence absent); `Source:` top 1,000 expressed genes from control "
        "pseudobulk; `Mean Global prediction:` top 1,000 of "
        "`max(0, ctrl + train_only_mean_delta)`; mean shift uses only the "
        f"{len(split['train'])} seed-1 train perturbations."
    )
    lines.append(
        f"- Pre-registered prompt manifest: `artifacts/{spec.split_id}/prompt_manifest.json` "
        f"({prompt_manifest['n_prompt_conditions']} conditions; hashes recorded before generation)."
    )
    lines.append(
        f"- Requested decoder-train count: "
        f"{prompt_manifest.get('requested_decoder_train_count', 20)}; decoder-train selected: "
        f"{len(prompt_manifest['decoder_train_genes'])}; extra non-test prompts: "
        f"{len(prompt_manifest.get('extra_prompt_genes', []))}; shortfall: "
        f"{prompt_manifest.get('decoder_train_shortfall', 0)}."
    )
    lines.append(
        "- Generation settings: model `cellgemma/cellgemma-e4b` via Bifrost "
        "`127.0.0.1:8081/v1/completions`, T=0.7, top_p=0.95, top_k=64, stop "
        "`<turn|>`/`<eos>`, max_new_tokens=8192, one draw, sequential."
    )
    completion_tokens = [
        int(r.get("usage", {}).get("completion_tokens", 0)) for r in gen["records"]
    ]
    early_stops = [
        r["target_gene"]
        for r in gen["records"]
        if int(r.get("usage", {}).get("completion_tokens", 0)) < 8192
    ]
    lines.append(
        f"- Parse stats (all {gen['all']['n']} generations): up={gen['all']['parsed_up']}, "
        f"down={gen['all']['parsed_down']}, duplicates={gen['all']['duplicates']}, "
        f"conflicts={gen['all']['conflicts']}, unknown_genes={gen['all']['unknown_genes']}."
    )
    lines.append(
        f"- Completion tokens: min={min(completion_tokens) if completion_tokens else 0}, "
        f"max={max(completion_tokens) if completion_tokens else 0}; conditions stopping before "
        f"8192 tokens: {', '.join(early_stops) if early_stops else 'none'}."
    )
    if early_stops:
        lines.append(
            f"- Early-EOS / short-output caveat: {len(early_stops)} / {gen['all']['n']} "
            "generations terminated before the 8192-token cap; the decoder training set and "
            "evaluation therefore reflect the model's actual early-stopping behavior on this "
            "dataset, and short outputs yield fewer emitted genes/decoder instances."
        )
    lines.append(
        f"- Test-only wall time: {gen['test']['total_wall_seconds'] / 3600:.2f} h "
        f"({gen['test']['n']} conditions, mean {gen['test']['mean_wall_seconds']:.1f} s); "
        f"train-decoder wall time: {gen['train']['total_wall_seconds'] / 3600:.2f} h "
        f"({gen['train']['n']} conditions, mean {gen['train']['mean_wall_seconds']:.1f} s); "
        f"extra non-test wall time: {gen['extra']['total_wall_seconds'] / 3600:.2f} h "
        f"({gen['extra']['n']} conditions)."
    )
    if gen["missing"]:
        lines.append(f"- **Missing generations:** {', '.join(gen['missing'])}")
    lines.append("")
    lines.append("## Decoder training")
    lines.append("")
    lines.append(
        f"- Architecture: 12 sequence/task features + baseline expression input → hidden "
        f"{decoder_config['hidden_dims']} → 1; BatchNorm + ReLU + bounded exponential "
        f"non-negativity (`max_exp_arg={decoder_config['max_exp_arg']}`); asymmetric MSE α="
        f"{decoder_config['overprediction_alpha']}."
    )
    lines.append(
        f"- Trained **only** on generated Stage-1 outputs for the "
        f"{len(prompt_manifest['decoder_train_genes'])} deterministic train-split perturbations; "
        f"fit conditions ({len(dt['train_conditions'])}): {', '.join(dt['train_conditions'])}; "
        f"validation train-split conditions ({len(dt['val_conditions'])}): "
        f"{', '.join(dt['val_conditions'])}."
    )
    if prompt_manifest.get("extra_prompt_genes"):
        lines.append(
            "- Extra non-test prompts generated but **not** used in decoder fitting: "
            f"{', '.join(prompt_manifest['extra_prompt_genes'])}."
        )
    lines.append(
        f"- Instances: {dt['n_instances_train']} train / {dt['n_instances_val']} val; best val "
        f"asymmetric MSE {fmt(dt['best_val_asymmetric_mse'], 6)}; epochs run {dt['epochs_run']}."
    )
    lines.append("")
    lines.append("## Results (adapted scPerturBench metrics)")
    lines.append("")
    lines.append(
        "All numbers below are means over the test perturbations with standard deviation in "
        "parentheses. **Adapted metrics**: `pearson_delta` is Pearson correlation of predicted vs "
        "true perturbation means (higher is better); `pearson_distance = 1 - pearson_delta`; "
        "symmetric KL is `log2(raw Gaussian symKL + 1)` as in scPerturBench; MSE/Pearson/E-distance "
        "use full cells for DEG=100 (subsampled to max 150 cells for DEG=5000 E-distance); "
        "Wasserstein is adapted entropic Sinkhorn on ≤300 cells at DEG=100. DEG lists use our "
        "Welch t-test implementation (evaluation-only)."
    )
    lines.append("")
    method_order = [
        "control",
        "mean_shift_prompt_prior",
        "train_mean",
        "stage1_only",
        "cellgemma_decoder",
    ]
    labels = {
        "control": "control/no-change",
        "mean_shift_prompt_prior": "train-only mean-shift / prompt prior",
        "train_mean": "train mean expression",
        "stage1_only": "CellGemma Stage-1 only (rank-weight residual)",
        "cellgemma_decoder": "CellGemma Stage-1 + train-only decoder",
    }
    for num_deg in ("100", "5000"):
        lines.append(f"### DEG subset: top {num_deg}")
        lines.append("")
        rows = []
        for method in method_order:
            res = metrics.get("methods", {}).get(method)
            if not res:
                continue
            agg = res["aggregates"].get(num_deg, {})

            def cell(metric: str, agg_data: dict[str, Any] = agg) -> str:
                entry = agg_data.get(metric)
                if not entry:
                    return "—"
                return f"{entry['mean']:.4f} ({entry['std']:.4f})"

            rows.append(
                [
                    labels[method],
                    cell("mse"),
                    cell("pearson_delta"),
                    cell("edistance"),
                    cell("sym_kldiv"),
                    cell("wasserstein") if num_deg == "100" else "—",
                    cell("deg_overlap_fraction"),
                    cell("deg_jaccard"),
                ]
            )
        lines.append(
            markdown_table(
                [
                    "Method",
                    "MSE",
                    "Pearson Δ",
                    "E-distance",
                    "symKL log2",
                    "Wasserstein (adapted)",
                    "Common-DEG overlap",
                    "Common-DEG Jaccard",
                ],
                rows,
            )
        )
        lines.append("")
    lines.append("## Per-perturbation results (top-100 DEG subset)")
    lines.append("")
    rows = []
    for method in ("stage1_only", "cellgemma_decoder"):
        res = metrics.get("methods", {}).get(method)
        if not res:
            continue
        for rec in res["per_condition"]:
            if rec["num_deg"] != 100:
                continue
            rows.append(
                [
                    labels[method],
                    rec["perturbation"],
                    fmt(rec["mse"], 4),
                    fmt(rec["pearson_delta"], 4),
                    fmt(rec["edistance"], 4),
                    fmt(rec["sym_kldiv"], 4),
                    fmt(rec["wasserstein"], 4),
                    fmt(rec["deg_overlap_fraction"], 4),
                ]
            )
    lines.append(
        markdown_table(
            [
                "Method",
                "Perturbation",
                "MSE",
                "Pearson Δ",
                "E-distance",
                "symKL log2",
                "Wasserstein",
                "Common-DEG overlap",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "## Comparison with committed scPerturBench baseline rows (context, adapted vs committed)"
    )
    lines.append("")
    reference_path = ARTIFACTS_DIR / "reference" / "all_dataset_genetic_seed1.csv"
    if reference_path.exists():
        ref = pd.read_csv(reference_path)
        ref = ref[(ref["DataSet"] == spec.reference_dataset_name) & (ref["seed"] == 1)]
        ref_rows = []
        for official_name in (
            "baseControl",
            "trainMean",
            "baseReg",
            "baseMLP",
            "linearModel",
            "GEARS",
            "scGPT",
        ):
            for num_deg in (100, 5000):
                sub = ref[(ref["method"] == official_name) & (ref["DEG"] == num_deg)]
                if sub.empty:
                    continue
                vals = {}
                for metric in ("mse", "pearson_distance", "edistance", "sym_kldiv"):
                    m = sub[sub["metric"] == metric]["performance"]
                    vals[metric] = float(m.mean()) if len(m) else None
                was = sub[sub["metric"] == "wasserstein"]["performance"]
                ref_rows.append(
                    [
                        official_name,
                        str(num_deg),
                        fmt(vals["mse"], 4),
                        fmt(vals["pearson_distance"], 4),
                        fmt(vals["edistance"], 4),
                        fmt(vals["sym_kldiv"], 4),
                        fmt(float(was.mean()), 4) if len(was) else "—",
                    ]
                )
        lines.append(
            "Committed `Results/Genetic_perturbation/all_dataset_genetic_seed1.csv` raw "
            f"{spec.display_name} seed-1 rows (means over test perturbations; note their "
            "`pearson_distance` column stores correlation-like values matching our "
            "`pearson_delta`, and Wasserstein uses upstream OTT/pertpy):"
        )
        lines.append("")
        lines.append(
            markdown_table(
                [
                    "Method",
                    "DEG",
                    "MSE",
                    "Pearson (upstream column)",
                    "E-distance",
                    "symKL log2",
                    "Wasserstein",
                ],
                ref_rows,
            )
        )
        lines.append("")
    lines.append("### Adapter verification against committed baselines")
    lines.append("")
    comp_rows = []
    for key, comp in verification.get("comparison", {}).items():
        for metric, vals in comp.items():
            comp_rows.append(
                [
                    key,
                    metric,
                    fmt(vals.get("our_mean"), 4),
                    fmt(vals.get("official_rows_mean"), 4),
                ]
            )
    lines.append(
        markdown_table(
            ["Baseline comparison", "Metric", "Our mean", "Committed rows mean"], comp_rows
        )
    )
    lines.append("")
    lines.append(
        "Verification: MSE, symKL, and Pearson baselines are compared directly with committed "
        "`baseControl`/`trainMean` rows; E-distance can differ due pertpy-version diagonal "
        "conventions and DEG-list/synthetic-draw choices; Wasserstein is explicitly adapted "
        "Sinkhorn and should be compared within this run, not as upstream OTT parity."
    )
    lines.append("")
    lines.append("### Result interpretation")
    lines.append("")
    m = metrics.get("methods", {})
    dec100 = m.get("cellgemma_decoder", {}).get("aggregates", {}).get("100", {})
    dec5000 = m.get("cellgemma_decoder", {}).get("aggregates", {}).get("5000", {})
    ms100 = m.get("mean_shift_prompt_prior", {}).get("aggregates", {}).get("100", {})
    ms5000 = m.get("mean_shift_prompt_prior", {}).get("aggregates", {}).get("5000", {})
    tm100 = m.get("train_mean", {}).get("aggregates", {}).get("100", {})
    tm5000 = m.get("train_mean", {}).get("aggregates", {}).get("5000", {})
    s100 = m.get("stage1_only", {}).get("aggregates", {}).get("100", {})
    lines.append(
        f"- At DEG=100, CellGemma Stage-1 + train-only decoder achieves Pearson Δ "
        f"{fmt(dec100.get('pearson_delta', {}).get('mean'))} "
        f"({fmt(dec100.get('pearson_delta', {}).get('std'))}) vs mean-shift prompt prior "
        f"{fmt(ms100.get('pearson_delta', {}).get('mean'))} and train-mean "
        f"{fmt(tm100.get('pearson_delta', {}).get('mean'))}. At DEG=5000 it is "
        f"{fmt(dec5000.get('pearson_delta', {}).get('mean'))} vs prompt prior "
        f"{fmt(ms5000.get('pearson_delta', {}).get('mean'))} and train-mean "
        f"{fmt(tm5000.get('pearson_delta', {}).get('mean'))}."
    )
    lines.append(
        f"- Stage-1-only rank-weight residuals at DEG=100: MSE "
        f"{fmt(s100.get('mse', {}).get('mean'))}, E-distance "
        f"{fmt(s100.get('edistance', {}).get('mean'))}, Pearson Δ "
        f"{fmt(s100.get('pearson_delta', {}).get('mean'))}, Common-DEG overlap "
        f"{fmt(s100.get('deg_overlap_fraction', {}).get('mean'))}; compare with decoder MSE "
        f"{fmt(dec100.get('mse', {}).get('mean'))}, E-distance "
        f"{fmt(dec100.get('edistance', {}).get('mean'))}, Pearson Δ "
        f"{fmt(dec100.get('pearson_delta', {}).get('mean'))}."
    )
    lines.append(
        "- Common-DEGs@5000 is near-saturated because the panel has only slightly more than "
        "5,000 genes; rely on top-100 overlap and DEG=5000 Pearson/MSE instead."
    )
    per = m.get("cellgemma_decoder", {}).get("per_condition", [])
    top100 = [r for r in per if r["num_deg"] == 100]
    if top100:
        n_imp = sum(int(r["n_imputed"]) for r in top100)
        n_stim = sum(int(r["n_stimulated"]) for r in top100)
        lines.append(
            f"- Result contract: `artifacts/{spec.split_id}/result_cellgemma_decoder.h5ad` "
            f"contains {pf['n_controls'] + n_imp + n_stim:,} cells × {pf['n_vars']:,} genes "
            f"(control={pf['n_controls']:,}, imputed={n_imp:,}, stimulated={n_stim:,}; "
            f"{len(split['test'])} test perturbations + control)."
        )
    lines.append("")
    lines.append("## Deviations, limitations, and blockers")
    lines.append("")
    lines.append(
        "- Official scPerturBench expects `result.h5ad` with `Expcategory` "
        "control/stimulated/imputed and runs `calPerformance_genetic.py` with `pertpy` "
        "distances. We ported the metrics into `benchmarks/scperturbench/metrics.py`; the "
        "result contract is written to "
        f"`artifacts/{spec.split_id}/result_cellgemma_decoder.h5ad` when `--write-result-h5ad` "
        "is used."
    )
    lines.append(
        "- DEG lists use a vectorized Welch t-test against control, rather than scanpy's "
        "`rank_genes_groups` implementation; top-100/top-5000 gene sets may differ slightly. "
        "DEG lists are computed from benchmark data for evaluation only and never used for "
        "decoder fitting."
    )
    lines.append(
        "- Synthetic single-cell predictions use seeded Gaussian draws around predicted means "
        "with control-gene standard deviations (official `generateExp` analogue); upstream draws "
        "are unseeded. We cap top-5000 E-distance subsamples at 150 cells and Wasserstein at 300 "
        "cells for CPU tractability."
    )
    lines.append(
        f"- This slice used only the deterministic train-split subset for the decoder: "
        f"{len(prompt_manifest['decoder_train_genes'])} decoder-train perturbations "
        f"requested/available; decoder-train shortfall="
        f"{prompt_manifest.get('decoder_train_shortfall', 0)}. "
        "All generations are single-draw at the official 8192-token budget "
        "(subject to model EOS before the cap)."
    )
    for caveat in spec.extra_caveats:
        lines.append(f"- {caveat}")
    for caveat in split.get("extra_caveats", []):
        if caveat not in spec.extra_caveats:
            lines.append(f"- {caveat}")
    lines.append("")
    lines.append("## Artifacts and exact commands")
    lines.append("")
    lines.append("- Code: `benchmarks/scperturbench/`; tests: `tests/`.")
    lines.append(
        f"- Frozen split and plan: `splits/{spec.split_id}.json`, "
        f"`splits/{spec.split_id}_plan.json`."
    )
    lines.append(
        "- Gitignored artifacts: `artifacts/` (dataset h5ad, prompts, per-condition generation "
        f"JSONs, decoder, DEG cache, result h5ad under `artifacts/{spec.split_id}/`)."
    )
    lines.append(
        f"- Reports: `reports/scperturbench_{spec.split_id}_metrics.json`, "
        f"`reports/scperturbench_{spec.split_id}_summary.csv`, "
        f"`reports/scperturbench_{spec.split_id}_per_condition.csv`, "
        f"`reports/scperturbench_{spec.split_id}_baseline_verification.json`."
    )
    lines.append("")
    lines.append("```bash")
    lines.append(f"uv run python -m benchmarks.scperturbench.prepare --dataset {spec.key}")
    lines.append(
        f"uv run python -m benchmarks.scperturbench.generate --dataset {spec.key} "
        "--smoke --genes <GENE1> <GENE2> --max-tokens 1024"
    )
    lines.append(
        f"uv run python -m benchmarks.scperturbench.generate --dataset {spec.key} --max-tokens 8192"
    )
    lines.append(
        f"uv run python -m benchmarks.scperturbench.evaluate --dataset {spec.key} "
        "--write-result-h5ad"
    )
    lines.append(f"uv run python -m benchmarks.scperturbench.verify_baselines --dataset {spec.key}")
    lines.append(f"uv run python -m benchmarks.scperturbench.report --dataset {spec.key}")
    lines.append("uv run ruff check benchmarks tests")
    lines.append("uv run ty check benchmarks tests")
    lines.append("uv run pytest")
    lines.append("```")
    lines.append("")
    lines.append(
        f"_Plan reference: split SHA-256 `{plan['split_sha256']}`; generated "
        f"{plan['created_utc']}._"
    )
    lines.append("")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"scperturbench_{spec.split_id}.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
