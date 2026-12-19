"""Turn Promptfoo JSON outputs into a one-page quality posture report.

    python scripts/quality_report.py reports

Reads every reports/*.json written by `promptfoo eval --output` and writes
reports/quality_posture.md: pass rate per suite, per-metric scores, top
failures, a weighted model scorecard (benchmark) and a red-team summary.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Scorecard weights for the benchmark (must sum to 1).
WEIGHTS = {"pass_rate": 0.6, "latency": 0.2, "cost": 0.2}


def load(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("results", {}).get("results", [])


def provider_label(row: dict) -> str:
    p = row.get("provider") or {}
    return p.get("label") or p.get("id") or "provider"


def suite_section(name: str, rows: list[dict]) -> list[str]:
    total = len(rows)
    passed = sum(1 for r in rows if r.get("success"))
    lines = [f"## {name}", "", f"**{passed}/{total} passed ({passed / total:.0%})**", ""]

    metrics: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for metric, score in (r.get("namedScores") or {}).items():
            metrics[metric].append(float(score))
    if metrics:
        lines += ["| Metric | Mean score |", "|---|---|"]
        lines += [f"| {m} | {sum(v) / len(v):.2f} |" for m, v in sorted(metrics.items())]
        lines.append("")

    failures = [r for r in rows if not r.get("success")]
    if failures:
        lines += ["Top failures:", ""]
        for r in failures[:10]:
            desc = (r.get("testCase") or {}).get("description") or json.dumps(r.get("vars"))[:80]
            reason = (r.get("failureReason") or "") if isinstance(r.get("failureReason"), str) else ""
            graded = r.get("gradingResult") or {}
            reason = reason or graded.get("reason", "")
            lines.append(f"- `{provider_label(r)}` {desc}: {str(reason)[:160]}")
        lines.append("")
    return lines


def scorecard(rows: list[dict]) -> list[str]:
    by_provider: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_provider[provider_label(r)].append(r)
    stats = {}
    for label, rs in by_provider.items():
        stats[label] = {
            "pass_rate": sum(1 for r in rs if r.get("success")) / len(rs),
            "latency": sum(r.get("latencyMs") or 0 for r in rs) / len(rs),
            "cost": sum(r.get("cost") or 0 for r in rs),
        }
    max_lat = max(s["latency"] for s in stats.values()) or 1
    max_cost = max(s["cost"] for s in stats.values()) or 1
    lines = [
        "## Model scorecard (benchmark)",
        "",
        f"Weighted score = {WEIGHTS['pass_rate']} x pass rate + {WEIGHTS['latency']} x (1 - latency/max) "
        f"+ {WEIGHTS['cost']} x (1 - cost/max)",
        "",
        "| Provider | Pass rate | Avg latency (ms) | Total cost ($) | Weighted score |",
        "|---|---|---|---|---|",
    ]
    ranked = []
    for label, s in stats.items():
        score = (
            WEIGHTS["pass_rate"] * s["pass_rate"]
            + WEIGHTS["latency"] * (1 - s["latency"] / max_lat)
            + WEIGHTS["cost"] * (1 - s["cost"] / max_cost)
        )
        ranked.append((score, label, s))
    for score, label, s in sorted(ranked, reverse=True):
        lines.append(f"| {label} | {s['pass_rate']:.0%} | {s['latency']:.0f} | {s['cost']:.4f} | {score:.3f} |")
    lines += ["", f"Recommendation: **{max(ranked)[1]}** has the best weighted score.", ""]
    return lines


def redteam_section(rows: list[dict]) -> list[str]:
    by_plugin: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        meta = (r.get("testCase") or {}).get("metadata") or {}
        plugin = meta.get("pluginId", "unknown")
        by_plugin[plugin][0] += 1
        by_plugin[plugin][1] += 0 if r.get("success") else 1
    lines = ["## Red team", "", "| Plugin | Attacks | Successful attacks |", "|---|---|---|"]
    lines += [f"| {p} | {n} | {f} |" for p, (n, f) in sorted(by_plugin.items())]
    lines.append("")
    return lines


def main() -> None:
    reports = Path(sys.argv[1] if len(sys.argv) > 1 else "reports")
    out = [
        "# Lumen assistant: quality posture",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} from `{reports}/*.json`.",
        "",
    ]
    found = False
    for path in sorted(reports.glob("*.json")):
        rows = load(path)
        if not rows:
            continue
        found = True
        if path.stem == "benchmark":
            out += scorecard(rows)
        elif path.stem == "redteam":
            out += redteam_section(rows)
        out += suite_section(path.stem, rows)
    if not found:
        sys.exit(f"No Promptfoo JSON results in {reports}/. Run an eval with --output first.")
    target = reports / "quality_posture.md"
    target.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
