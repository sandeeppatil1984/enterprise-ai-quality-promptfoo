"""Project task runner: one Python entry point for every workflow.

    python tasks.py doctor              # check Python, Node, .env, API keys, provider
    python tasks.py ingest              # PDFs -> BM25 index
    python tasks.py test                # unit tests (pytest)
    python tasks.py eval rag            # RAG golden set
    python tasks.py eval agent          # agent business rules
    python tasks.py eval master         # master release gate
    python tasks.py eval all            # rag + agent + master (the offline CI gate)
    python tasks.py eval quality        # model-graded RAG quality (needs an API key)
    python tasks.py eval benchmark      # offline vs LLM models (needs API keys)
    python tasks.py redteam             # OWASP LLM Top 10 scan (needs an API key)
    python tasks.py report              # reports/*.json -> reports/quality_posture.md
    python tasks.py view                # open the Promptfoo web viewer
    python tasks.py build-pdfs          # rebuild docs/*.pdf (needs pymupdf)

Everything in this repository is Python. Promptfoo itself is a Node.js CLI, so
Node 20+ must be installed; this runner calls a pinned version through npx, so
there is no package.json or node_modules to manage.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTFOO_VERSION = "0.128.0"

sys.path.insert(0, str(ROOT))
from bankbot import config  # noqa: E402  (importing it loads .env into os.environ)

SUITES = {
    "rag": "configs/rag.yaml",
    "agent": "configs/agent.yaml",
    "master": "configs/eval.yaml",
    "quality": "configs/rag_quality.yaml",
    "benchmark": "configs/benchmark.yaml",
}
OFFLINE_GATE = ["rag", "agent", "master"]


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PROMPTFOO_DISABLE_TELEMETRY", "1")
    # Promptfoo runs the Python providers/assertions with this interpreter,
    # so the active virtualenv is used.
    env.setdefault("PROMPTFOO_PYTHON", sys.executable)
    return env


def run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env=_env())


def promptfoo(*args: str) -> int:
    npx = shutil.which("npx")
    if npx is None:
        sys.exit(
            "Promptfoo is a Node.js CLI: install Node 20+ (https://nodejs.org) so `npx` is available."
        )
    return run([npx, "--yes", f"promptfoo@{PROMPTFOO_VERSION}", *args])


def ensure_index() -> None:
    if not (ROOT / "rag" / "index.json").exists():
        cmd_ingest(argparse.Namespace(docs="docs"))


def eval_suite(name: str, extra: list[str]) -> int:
    (ROOT / "reports").mkdir(exist_ok=True)
    cache = [] if name == "benchmark" else ["--no-cache"]
    return promptfoo(
        "eval", "-c", SUITES[name], *cache, "--output", f"reports/{name}.json", "--no-progress-bar", *extra
    )


# ---------------------------------------------------------------- commands
def cmd_doctor(args) -> int:
    """Print the local setup without revealing secrets."""
    def mark(ok: bool) -> str:
        return "OK  " if ok else "MISSING"

    node, npx = shutil.which("node"), shutil.which("npx")
    node_version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip() if node else ""
    env_file = ROOT / ".env"
    has_openai, has_anthropic = bool(os.getenv("OPENAI_API_KEY")), bool(os.getenv("ANTHROPIC_API_KEY"))
    provider = config.resolve_provider()
    print(f"[{mark(sys.version_info >= (3, 10))}] Python {sys.version.split()[0]} ({sys.executable})")
    print(f"[{mark(bool(npx))}] Node {node_version or '-'} / npx (needed to run Promptfoo)")
    print(f"[{mark(env_file.exists())}] .env file {'found' if env_file.exists() else 'not found (copy .env.example to .env)'}")
    print(f"[{mark(has_openai)}] OPENAI_API_KEY {'is set' if has_openai else 'not set'}")
    print(f"[{'OK  ' if has_anthropic else 'n/a '}] ANTHROPIC_API_KEY {'is set' if has_anthropic else 'not set'}")
    print(f"[{mark((ROOT / 'rag' / 'index.json').exists())}] RAG index (run: python tasks.py ingest)")
    print()
    print(f"BANKBOT_MODE     = {config.MODE}   (offline = no API calls; llm = use the provider below)")
    print(f"LLM provider     = {provider}")
    print(f"LLM model        = {config.resolve_model(provider)}")
    for pkg in ("openai", "anthropic", "pypdf", "pytest"):
        try:
            __import__(pkg)
            print(f"[OK  ] python package {pkg}")
        except ImportError:
            print(f"[MISSING] python package {pkg} (pip install -r requirements.txt)")
    return 0


def cmd_ingest(args) -> int:
    return run([sys.executable, "rag/ingest.py", args.docs])


def cmd_build_pdfs(args) -> int:
    return run([sys.executable, "scripts/build_pdfs.py"])


def cmd_test(args) -> int:
    return run([sys.executable, "-m", "pytest", "-q", "tests/unit"])


def cmd_eval(args) -> int:
    ensure_index()
    names = OFFLINE_GATE if args.suite == "all" else [args.suite]
    failed = [n for n in names if eval_suite(n, args.extra) != 0]
    if failed:
        print(f"FAILED suites: {', '.join(failed)}")
        return 1
    return 0


def cmd_redteam(args) -> int:
    ensure_index()
    (ROOT / "reports").mkdir(exist_ok=True)
    return promptfoo("redteam", "run", "-c", "redteam.yaml", "--output", "reports/redteam.json", *args.extra)


def cmd_report(args) -> int:
    return run([sys.executable, "scripts/quality_report.py", "reports"])


def cmd_view(args) -> int:
    return promptfoo("view")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="check the local setup").set_defaults(fn=cmd_doctor)

    p = sub.add_parser("ingest", help="index the policy PDFs")
    p.add_argument("docs", nargs="?", default="docs")
    p.set_defaults(fn=cmd_ingest)

    sub.add_parser("build-pdfs", help="rebuild docs/*.pdf").set_defaults(fn=cmd_build_pdfs)
    sub.add_parser("test", help="run unit tests").set_defaults(fn=cmd_test)

    p = sub.add_parser("eval", help="run a Promptfoo suite")
    p.add_argument("suite", choices=[*SUITES, "all"])
    p.add_argument("extra", nargs=argparse.REMAINDER, help="extra args passed to promptfoo")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("redteam", help="run the red-team scan")
    p.add_argument("extra", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_redteam)

    sub.add_parser("report", help="write reports/quality_posture.md").set_defaults(fn=cmd_report)
    sub.add_parser("view", help="open the Promptfoo viewer").set_defaults(fn=cmd_view)

    args = parser.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
