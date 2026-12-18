"""Bridge to Quarry's harness and Assay (T13): Whetstone runs as Assay runs, Quarry runs explained.

Usage::

    uv run python -m whetstone.assay_export results METRICS.json [METRICS.json ...] \\
        --label LABEL --model MODEL --prompt PROMPT [--provider whetstone] [--out results/assay]
    uv run python -m whetstone.assay_export breakdown REPORT.json [REPORT.json ...] \\
        --label LABEL [--out results/quarry]

Official numbers for the model *inside Quarry* come from Quarry's own harness
(``quarry_api.evals.harness`` with ``LLM_PROVIDER=ollama``) and Quarry's own Assay export
(``quarry_api.evals.assay results``); this module neither re-runs nor re-scores them.

``results`` writes Whetstone's T05 metrics files (``whetstone.evaluate``) in the same
``quarry-assay-results/v1`` format, keyed by Quarry's item ids, so Quarry's ``assay_compare.py``
pairs a Whetstone prompt (zero-shot, few-shot, fine-tuned format) with a Quarry agent run case by
case: the models x prompts grid. Several metrics files of one system (e.g. ``quarry_gold`` and
``quarry_adapted``) become one run; each seed is one repetition; gold errors are left out (Quarry's
harness has none: it raises on a broken gold query). Whetstone generates in batches, so it has no
per-item latency, tokens or cost: those fields are ``null`` (not measured), never made up.

``breakdown`` reads Quarry harness reports (``execution_accuracy.json``) of one configuration and
splits the misses by the stage that failed. Quarry's agent asks the LLM for JSON at every step
(``Understanding``, then ``SqlDraft``), while Whetstone's model was trained to reply with bare SQL,
so a structured-output failure is a different finding from a wrong query. Accuracy is recomputed
from Quarry's own verdicts (checked against the report) with Whetstone's bootstrap CI.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from whetstone.config import StrictModel
from whetstone.evaluate import EvalResult, bootstrap_ci
from whetstone.metadata import collect_metadata, write_result

FORMAT = "quarry-assay-results/v1"  # = quarry_api.evals.assay.FORMAT
CHECK = "execution_match"  # = quarry_api.evals.assay.CHECK
UNMEASURED = ("input_tokens", "output_tokens", "latency_ms", "cost_usd")
_LABEL = re.compile(r"[^A-Za-z0-9._-]+")
# Quarry's transient provider failures (harness._TRANSIENT): rate limits and outages.
_TRANSIENT = re.compile(r"^(HTTP (408|429|5\d\d) after|request failed: )")
STAGES = (
    "correct",
    "wrong_result",  # answered, but the result differs from the gold result
    "understand_json",  # no valid Understanding JSON after Quarry's retry
    "sql_json",  # no valid SqlDraft JSON after Quarry's retry
    "needs_clarification",
    "blocked",  # the validator kept rejecting the SQL after every repair
    "failed",  # execution error, or repairs exhausted
    "provider_transient",
    "provider_error",
    "other",
)


class ExportSettings(StrictModel):
    command: str
    label: str
    sources: list[str]
    model: str | None = None
    provider: str | None = None
    prompt: str | None = None
    bootstrap_samples: int = Field(default=1000, gt=0)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    bootstrap_seed: int = Field(default=0, ge=0)


def safe_label(label: str) -> str:
    return _LABEL.sub("-", label).strip("-")


# --- Whetstone metrics -> Assay results ---------------------------------------------------------


def export_results(results: Sequence[EvalResult], settings: ExportSettings) -> dict[str, Any]:
    """One Assay run from the metrics files of one system: seeds are repetitions."""
    if not results:
        raise ValueError("at least one metrics file is needed")
    seeds = [run.seed for run in results[0].runs]
    for result in results[1:]:
        if [run.seed for run in result.runs] != seeds:
            raise ValueError("every metrics file must hold the same seeds in the same order")
    records: list[dict[str, Any]] = []
    keys: set[str] = set()
    gold_errors: set[str] = set()
    for repetition in range(len(seeds)):
        seen: set[str] = set()
        for result in results:
            for item in result.runs[repetition].items:
                if item.id in seen:
                    raise ValueError(f"item id {item.id!r} appears twice: Assay keys are unique")
                seen.add(item.id)
                if item.status == "gold_error":
                    gold_errors.add(item.id)
                    continue
                passed = item.status == "match"
                details = "result matches the gold result" if passed else item.reason or "no result"
                records.append(
                    {
                        "key": item.id,
                        "repetition": repetition,
                        "status": "completed",
                        "output": item.predicted_sql or "",
                        "provider": settings.provider,
                        "model": settings.model,
                        **dict.fromkeys(UNMEASURED),
                        "checks": [
                            {
                                "name": CHECK,
                                "type": CHECK,
                                "passed": passed,
                                "details": f"{item.status}: {details}",
                            }
                        ],
                        "checks_passed": passed,
                    }
                )
        keys |= seen
    return {
        "format": FORMAT,
        "run": {
            "label": settings.label,
            "provider": settings.provider,
            "model": settings.model,
            "prompt": settings.prompt,
            "datasets": [Path(r.settings.eval_file).name for r in results],
            "cases": len(keys - gold_errors),
            "repetitions": len(seeds),
            "seeds": seeds,
            "gold_errors_excluded": sorted(gold_errors),
            "unmeasured": list(UNMEASURED),
            "checks": [{"name": CHECK, "type": CHECK}],
            "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        "results": records,
    }


# --- Quarry harness reports -> failure stages ---------------------------------------------------


def stage(item: dict[str, Any]) -> str:
    """The step of Quarry's agent that lost the item (``correct`` when it matched)."""
    if item["correct"]:
        return "correct"
    status, reason = item["status"], item.get("reason") or ""
    if status == "answered":
        return "wrong_result"
    if status == "error":
        if reason.startswith("invalid Understanding"):
            return "understand_json"
        if reason.startswith("invalid SqlDraft"):
            return "sql_json"
        return "provider_transient" if _TRANSIENT.match(reason) else "provider_error"
    return status if status in STAGES else "other"


def breakdown(reports: Sequence[dict[str, Any]], settings: ExportSettings) -> dict[str, Any]:
    """Execution accuracy (Quarry's verdicts, Whetstone's CI) and misses by stage, per report."""
    if not reports:
        raise ValueError("at least one report is needed")
    model = (reports[0]["meta"]["provider"], reports[0]["meta"]["model"])
    ids = {item["id"] for item in reports[0]["items"]}
    repetitions = []
    for i, report in enumerate(reports):
        meta, items = report["meta"], report["items"]
        if (meta["provider"], meta["model"]) != model:
            raise ValueError("repetitions must come from the same provider and model")
        if {item["id"] for item in items} != ids:
            raise ValueError("repetitions must cover the same items")
        hits = [1.0 if item["correct"] else 0.0 for item in items]
        accuracy = sum(hits) / len(hits) if hits else None
        reported = report["overall"]["execution_accuracy"]
        if accuracy is not None and abs(accuracy - reported) > 1e-9:
            raise ValueError(f"report {i}: items give {accuracy}, overall says {reported}")
        ci = bootstrap_ci(
            hits,
            samples=settings.bootstrap_samples,
            confidence=settings.confidence,
            seed=settings.bootstrap_seed,
        )
        stages = Counter(stage(item) for item in items)
        repetitions.append(
            {
                "generated_at": meta.get("generated_at"),
                "items": len(items),
                "pending": meta.get("pending", 0),
                "execution_accuracy": {
                    "value": accuracy,
                    "ci_low": ci[0] if ci else None,
                    "ci_high": ci[1] if ci else None,
                },
                "valid_sql_rate": report["overall"]["valid_sql_rate"],
                "stages": {name: stages.get(name, 0) for name in STAGES},
            }
        )
    first = reports[0]["meta"]
    return {
        "label": settings.label,
        "provider": model[0],
        "model": model[1],
        "datasets": first.get("datasets"),
        "max_repairs": first.get("max_repairs"),
        "incomplete": any(rep["pending"] for rep in repetitions),
        "confidence": settings.confidence,
        "repetitions": repetitions,
    }


# --- CLI ------------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whetstone <-> Quarry/Assay bridge (T13).")
    sub = parser.add_subparsers(dest="command", required=True)
    res = sub.add_parser("results", help="Whetstone metrics files -> Assay results JSON")
    res.add_argument("metrics", type=Path, nargs="+", help="metrics files of one system")
    res.add_argument("--label", required=True, help="run label, e.g. ft-lora-zero_shot")
    res.add_argument("--model", required=True, help="base model id, plus the adapter if any")
    res.add_argument("--prompt", required=True, help="prompt format, e.g. zero_shot, few_shot")
    res.add_argument("--provider", default="whetstone", help="who generated the SQL")
    res.add_argument("--out", type=Path, default=Path("results/assay"))
    brk = sub.add_parser("breakdown", help="Quarry harness reports -> misses by agent stage")
    brk.add_argument("reports", type=Path, nargs="+", help="execution_accuracy.json (repetitions)")
    brk.add_argument("--label", required=True, help="configuration label, e.g. ft-lora-agent")
    brk.add_argument("--out", type=Path, default=Path("results/quarry"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    label = safe_label(args.label)
    if args.command == "results":
        settings = ExportSettings(
            command="results",
            label=label,
            sources=[str(p) for p in args.metrics],
            model=args.model,
            provider=args.provider,
            prompt=args.prompt,
        )
        results = [EvalResult.model_validate(_read_json(p)) for p in args.metrics]
        export = export_results(results, settings)
        path = write_result(
            args.out / f"assay_results_{label}.json", export, collect_metadata(settings, 0)
        )
        run = export["run"]
        print(f"wrote {path} ({run['cases']} cases x {run['repetitions']} repetitions)")
        return
    settings = ExportSettings(
        command="breakdown", label=label, sources=[str(p) for p in args.reports]
    )
    summary = breakdown([_read_json(p) for p in args.reports], settings)
    path = write_result(args.out / label / "breakdown.json", summary, collect_metadata(settings, 0))
    for rep in summary["repetitions"]:
        ex = rep["execution_accuracy"]
        lost = {k: v for k, v in rep["stages"].items() if v and k != "correct"}
        print(f"EX {ex['value']} [{ex['ci_low']}, {ex['ci_high']}] on {rep['items']} items; {lost}")
    if summary["incomplete"]:
        print("WARNING: a report has pending items: re-run Quarry's harness with --resume")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
