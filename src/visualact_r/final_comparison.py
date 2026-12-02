"""Final comparison and evidence validation for the VisualAct-R evaluation stage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from visualact_r.artifacts import load_crops, load_records, load_traces
from visualact_r.config import load_config
from visualact_r.evaluation.metrics import (
    evaluate_candidate,
    paired_bootstrap_delta,
    review_capacity_scenarios,
    slice_metrics,
)
from visualact_r.evaluation.release import release_decision
from visualact_r.schemas import CropRecord, TaskRecord
from visualact_r.utils import (
    ensure_dir,
    read_json,
    sha256_file,
    stable_hash,
    utc_now,
    write_json,
    write_table,
)


def _final_records(records_path: str) -> list[TaskRecord]:
    records = [record for record in load_records(records_path) if record.split == "final"]
    if not records:
        raise ValueError("No frozen-final records are available")
    return records


def _final_candidate_traces(
    traces_path: str,
    candidate_id: str,
    final_image_ids: set[str],
) -> list[Any]:
    traces = [
        trace
        for trace in load_traces(traces_path, candidate_id)
        if trace.image_id in final_image_ids
    ]
    by_image: dict[str, Any] = {}
    duplicates: list[str] = []
    for trace in traces:
        if trace.image_id in by_image:
            duplicates.append(trace.image_id)
        by_image[trace.image_id] = trace
    if duplicates:
        raise ValueError(
            f"Duplicate {candidate_id} trace outputs for final images: {sorted(set(duplicates))}"
        )
    missing = sorted(final_image_ids - set(by_image))
    if missing:
        raise ValueError(
            f"Incomplete {candidate_id} frozen-final trace coverage: missing {len(missing)} image IDs"
        )
    return list(by_image.values())


def _counterfactual_not_executed_rows(final: list[TaskRecord]) -> list[dict[str, Any]]:
    return [
        {
            "image_id": record.image_id,
            "candidate_id": "C5",
            "status": "NOT_EXECUTED",
            "reason": "Real counterfactual crop removal requires repeated VLM inference and is not inferred from offline traces.",
            "scope": "frozen_final_artifact_placeholder_no_causal_claim",
        }
        for record in final
    ]


def _validate_real_qwen_rollout_protocol(
    trace_paths: dict[str, str],
    crop_paths: dict[str, str],
    records_path: str,
) -> dict[str, Any]:
    """Validate sealed C3/C4/C5 Qwen lineage before final comparison.

    The shared adapter must be trained only on C2 full-scene examples. Final rollout
    reads the dedicated inference artifact, while labels remain in task_records.jsonl
    solely for later offline evaluation. Crop/config fingerprints must match their
    actual files so a stale report cannot satisfy the protocol.
    """
    reports: dict[str, dict[str, Any]] = {}
    inference_path = Path(records_path).parent / "inference_records.jsonl"
    if not inference_path.exists():
        raise FileNotFoundError(
            "Real final comparison requires the dedicated inference_records.jsonl adjacent to task_records.jsonl"
        )
    expected_inference_sha = sha256_file(inference_path)
    adapter_fingerprints: set[str] = set()
    config_hashes: set[str] = set()
    model_signatures: set[tuple[Any, ...]] = set()
    for candidate_id, trace_path in trace_paths.items():
        report_path = Path(trace_path).parent / f"rollout_{candidate_id}_report.json"
        if not report_path.exists():
            raise FileNotFoundError(
                f"Missing Qwen rollout report for {candidate_id}: {report_path}"
            )
        report = read_json(report_path)
        expected_crops_sha = sha256_file(crop_paths[candidate_id])
        required = (
            report.get("status") == "PASS"
            and report.get("candidate_id") == candidate_id
            and report.get("split") == "final"
            and report.get("label_fields_read") == 0
            and report.get("ground_truth_fields_read") == 0
            and report.get("source_inference_records_sha256") == expected_inference_sha
            and report.get("source_crops_sha256") == expected_crops_sha
            and report.get("adapter_fingerprint")
            and report.get("max_image_pixels") is not None
        )
        if not required:
            raise RuntimeError(f"Invalid sealed Qwen rollout lineage for {candidate_id}")
        adapter_fingerprints.add(str(report["adapter_fingerprint"]))
        config_hashes.add(str(report.get("config_hash")))
        quantization = report.get("quantization", {})
        model_signatures.add(
            (
                report.get("base_model"),
                report.get("revision"),
                quantization.get("load_in_4bit"),
                quantization.get("quant_type"),
                report.get("max_image_pixels"),
                report.get("adapter_dir"),
            )
        )
        reports[candidate_id] = report
    if len(adapter_fingerprints) != 1:
        raise RuntimeError(
            "C3/C4/C5 frozen comparison requires the same complete adapter fingerprint"
        )
    if len(config_hashes) != 1 or len(model_signatures) != 1:
        raise RuntimeError("C3/C4/C5 frozen comparison requires identical Qwen model/configuration")
    # All reports must point to a real shared full-scene-only training manifest.
    adapter_dir = Path(next(iter(reports.values()))["adapter_dir"])
    training_manifest_path = adapter_dir.parent / "qwen_qlora_training_manifest.json"
    if not training_manifest_path.exists():
        raise FileNotFoundError(
            f"Missing shared adapter training manifest: {training_manifest_path}"
        )
    training_manifest = read_json(training_manifest_path)
    if (
        training_manifest.get("status") != "TRAINED_LOCAL_GPU"
        or training_manifest.get("training_protocol") != "shared_full_scene_only"
        or training_manifest.get("adapter_fingerprint") != next(iter(adapter_fingerprints))
    ):
        raise RuntimeError(
            "Shared adapter was not trained under the required C2 full-scene-only protocol"
        )
    return {
        "shared_adapter_fingerprint": next(iter(adapter_fingerprints)),
        "shared_adapter_training_manifest_sha256": sha256_file(training_manifest_path),
        "source_inference_records_sha256": expected_inference_sha,
        "rollout_report_sha256": {
            candidate: sha256_file(Path(path).parent / f"rollout_{candidate}_report.json")
            for candidate, path in trace_paths.items()
        },
    }


def compare_final_stage(
    records_path: str,
    c3_traces_path: str,
    c3_crops_path: str,
    c5_traces_path: str,
    c5_crops_path: str,
    c5_guard_traces_path: str,
    c6_traces_path: str,
    cef_development_gate_path: str,
    rctr_routing_report_path: str,
    output: str,
    scope: str = "bdd100k_derived_internal_frozen_final",
    config_path: str | None = None,
    c4_traces_path: str | None = None,
    c4_crops_path: str | None = None,
) -> dict[str, Any]:
    """Evaluate the sealed C3/C5/C5-confidence/C6 comparison on frozen-final records.

    This command intentionally consumes only already-created traces and crops. It does not train, tune thresholds,
    select references, or regenerate labels. The resulting output is the canonical evidence package for any later
    release/claim gate.
    """
    if scope not in {"bdd100k_derived_internal_frozen_final", "fixture_only"}:
        raise ValueError("scope must be bdd100k_derived_internal_frozen_final or fixture_only")
    cfg = load_config(config_path)
    final = _final_records(records_path)
    final_ids = {record.image_id for record in final}
    traces = {
        "C3": _final_candidate_traces(c3_traces_path, "C3", final_ids),
        "C5": _final_candidate_traces(c5_traces_path, "C5", final_ids),
        "C5_CONFIDENCE_GUARD": _final_candidate_traces(
            c5_guard_traces_path, "C5_CONFIDENCE_GUARD", final_ids
        ),
        "C6": _final_candidate_traces(c6_traces_path, "C6", final_ids),
    }
    c3_crops = load_crops(c3_crops_path, "C3")
    c5_crops = load_crops(c5_crops_path, "C5")
    c4_crops: dict[str, list[CropRecord]] | None = None
    if scope == "bdd100k_derived_internal_frozen_final" and (
        not c4_traces_path or not c4_crops_path
    ):
        raise ValueError(
            "Real frozen-final comparison requires C4 raw-selector traces and crops for attribution"
        )
    if c4_traces_path and c4_crops_path:
        traces["C4"] = _final_candidate_traces(c4_traces_path, "C4", final_ids)
        c4_crops = load_crops(c4_crops_path, "C4")
    rollout_protocol: dict[str, Any] | None = None
    if scope == "bdd100k_derived_internal_frozen_final":
        assert c4_traces_path is not None
        assert c4_crops_path is not None
        rollout_protocol = _validate_real_qwen_rollout_protocol(
            {"C3": c3_traces_path, "C4": c4_traces_path, "C5": c5_traces_path},
            {"C3": c3_crops_path, "C4": c4_crops_path, "C5": c5_crops_path},
            records_path,
        )
    if not Path(cef_development_gate_path).exists():
        raise FileNotFoundError(f"Missing CEF development gate: {cef_development_gate_path}")
    if not Path(rctr_routing_report_path).exists():
        raise FileNotFoundError(f"Missing RCTR routing report: {rctr_routing_report_path}")
    cef_gate = read_json(cef_development_gate_path)
    routing_report = read_json(rctr_routing_report_path)
    if (
        routing_report.get("status") != "PASS"
        or routing_report.get("label_fields_read") != 0
        or routing_report.get("terminal_fields_used_by_rctr") != 0
    ):
        raise RuntimeError("RCTR routing pre-decision contract is not valid")
    if cef_gate.get("status") != "PASS" and scope != "fixture_only":
        raise RuntimeError(
            "CEF development gate did not pass; refusing real frozen-final comparison"
        )
    crops_by_candidate = {
        "C3": c3_crops,
        "C5": c5_crops,
        "C5_CONFIDENCE_GUARD": c5_crops,
        "C6": c5_crops,
    }
    if c4_crops is not None:
        crops_by_candidate["C4"] = c4_crops
    metrics_by_candidate: dict[str, dict[str, Any]] = {}
    candidate_rows: dict[str, list[dict[str, Any]]] = {}
    all_slice_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    for candidate_id, candidate_traces in traces.items():
        metric, rows = evaluate_candidate(
            final, candidate_traces, crops_by_candidate[candidate_id], candidate_id, cfg
        )
        metrics_by_candidate[candidate_id] = metric
        candidate_rows[candidate_id] = rows
        all_slice_rows.extend(
            [{**row, "candidate_id": candidate_id} for row in slice_metrics(rows)]
        )
        if candidate_id == "C6":
            risk = {trace.image_id: float(trace.risk_score or 0.0) for trace in candidate_traces}
        else:
            risk = {
                trace.image_id: 1.0 - float(trace.pre_route_confidence or trace.final_confidence)
                for trace in candidate_traces
            }
        scenario_rows.extend(
            [{**row, "candidate_id": candidate_id} for row in review_capacity_scenarios(rows, risk)]
        )
    comparisons = {
        "C5_minus_C3_hard_grounded_action_success": paired_bootstrap_delta(
            candidate_rows["C3"],
            candidate_rows["C5"],
            "grounded_action_success",
            final_group="hard",
            iterations=int(cfg["evaluation"]["bootstrap_iterations"]),
            seed=int(cfg["project"]["seed"]),
            min_samples=int(cfg["evaluation"]["min_paired_final_samples"]),
        ),
        "C5_minus_C3_all_critical_evidence_recall": paired_bootstrap_delta(
            candidate_rows["C3"],
            candidate_rows["C5"],
            "critical_evidence_recall",
            iterations=int(cfg["evaluation"]["bootstrap_iterations"]),
            seed=int(cfg["project"]["seed"]),
            min_samples=int(cfg["evaluation"]["min_paired_final_samples"]),
        ),
        "C6_minus_C5_confidence_guard_grounded_action_success": paired_bootstrap_delta(
            candidate_rows["C5_CONFIDENCE_GUARD"],
            candidate_rows["C6"],
            "grounded_action_success",
            iterations=int(cfg["evaluation"]["bootstrap_iterations"]),
            seed=int(cfg["project"]["seed"]),
            min_samples=int(cfg["evaluation"]["min_paired_final_samples"]),
        ),
    }
    if "C4" in candidate_rows:
        comparisons["C5_minus_C4_all_grounded_action_success"] = paired_bootstrap_delta(
            candidate_rows["C4"],
            candidate_rows["C5"],
            "grounded_action_success",
            iterations=int(cfg["evaluation"]["bootstrap_iterations"]),
            seed=int(cfg["project"]["seed"]),
            min_samples=int(cfg["evaluation"]["min_paired_final_samples"]),
        )
    root = ensure_dir(output)
    write_json(root / "metrics.json", metrics_by_candidate)
    write_table(
        list(metrics_by_candidate.values()),
        root / "candidate_comparison.csv",
        root / "candidate_comparison.parquet",
    )
    paired_rows = [{"comparison_id": name, **value} for name, value in comparisons.items()]
    write_json(root / "paired_comparisons.json", comparisons)
    write_table(paired_rows, root / "paired_comparisons.csv", root / "paired_comparisons.parquet")
    write_table(all_slice_rows, root / "slice_metrics.csv", root / "slice_metrics.parquet")
    write_table(scenario_rows, root / "decision_scenarios.csv", root / "decision_scenarios.parquet")
    write_table(
        _counterfactual_not_executed_rows(final),
        root / "counterfactual_evidence.csv",
        root / "counterfactual_evidence.parquet",
    )
    write_json(root / "cef_development_gate.json", cef_gate)
    write_json(root / "rctr_routing_report.json", routing_report)
    routing_root = Path(rctr_routing_report_path).parent
    reference_path = routing_root / "rctr_reference_library.json"
    if reference_path.exists():
        write_json(root / "rctr_reference_library.json", read_json(reference_path))
    else:
        write_json(
            root / "rctr_reference_library.json",
            {"status": "HOLD", "reason": "RCTR reference artifact missing from routing stage"},
        )
    from visualact_r.pipeline import _rctr_controlled_stress_test

    controlled = _rctr_controlled_stress_test()
    write_json(root / "rctr_controlled_stress_test.json", controlled)
    split_manifest_path = Path(records_path).parent / "split_manifest.json"
    split_manifest = read_json(split_manifest_path) if split_manifest_path.exists() else None
    operational = {
        "scope": scope,
        "candidate_trace_counts": {key: len(value) for key, value in traces.items()},
        "trace_coverage_rates": {key: len(value) / len(final) for key, value in traces.items()},
        "model_training_metrics": "not inferred; read separate local training manifests",
        "rctr_predecision_routing_status": routing_report.get("status"),
        "rctr_controlled_stress_status": controlled.get("status"),
        "counterfactual_status": "NOT_EXECUTED",
        "counterfactual_claim_boundary": "No causal grounding conclusion without repeated VLM intervention runs.",
    }
    write_json(root / "operational_metrics.json", operational)
    manifest = {
        "run_id": stable_hash(
            {
                "scope": scope,
                "records_path": str(Path(records_path).resolve()),
                "final_ids": sorted(final_ids),
                "config_hash": stable_hash(cfg),
                "created": utc_now(),
            }
        )[:16],
        "scope": scope,
        "created_at_utc": utc_now(),
        "config_hash": stable_hash(cfg),
        "dataset_fingerprint": stable_hash(sorted(final_ids)),
        "frozen_final_image_count": len(final),
        "source_records_path": str(Path(records_path).resolve()),
        "source_records_sha256": sha256_file(records_path),
        "split_manifest": split_manifest,
        "split_manifest_sha256": sha256_file(split_manifest_path)
        if split_manifest_path.exists()
        else None,
        "gt_fields_in_inference_contract": 0,
        "candidate_ids": list(traces),
        "rctr_prefix_feature_contract": "pre-final trace steps only; terminal action/confidence excluded",
        "comparison_contract": "C3/C4/C5 use the same sealed Qwen adapter; C5 confidence guard/C6 are matched-capacity routes on C5 traces.",
        "qwen_rollout_protocol": rollout_protocol,
        "input_trace_sha256": {
            "C3": sha256_file(c3_traces_path),
            "C5": sha256_file(c5_traces_path),
            "C5_CONFIDENCE_GUARD": sha256_file(c5_guard_traces_path),
            "C6": sha256_file(c6_traces_path),
            **({"C4": sha256_file(c4_traces_path)} if c4_traces_path else {}),
        },
        "input_crop_sha256": {
            "C3": sha256_file(c3_crops_path),
            "C5": sha256_file(c5_crops_path),
            **({"C4": sha256_file(c4_crops_path)} if c4_crops_path else {}),
        },
        "cef_development_gate_sha256": sha256_file(cef_development_gate_path),
        "rctr_routing_report_sha256": sha256_file(rctr_routing_report_path),
    }
    write_json(root / "run_manifest.json", manifest)
    release = release_decision(metrics_by_candidate, scope, cfg, comparisons)
    from visualact_r.reporting import generate_reports

    generate_reports(root, release, manifest)
    return {"status": "PASS", "release": release, "manifest": manifest}
