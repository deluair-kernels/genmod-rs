#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/6] Running zero-leakage and genmod-core purity checks..."
python3 - <<'PY'
from pathlib import Path
import re
import subprocess
import sys

forbidden_hex = [
    "2f55736572732f",          # home root
    "2f566f6c756d65732f",      # external vol
    "64756c616c6d34",          # host 1
    "64756c616c6d35",          # host 2
    "6d61636d696e69",          # host 3
    "6167656e74626f78",        # host 4
    "7261746e61",              # user 1
    "6d6464656c75616972",      # user 2
    "40676d61696c2e636f6d",    # personal email domain
]
forbidden = [bytes.fromhex(h).decode("ascii") for h in forbidden_hex]

tracked_proc = subprocess.run(
    ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
    capture_output=True,
    text=True,
    check=True,
)
files = [Path(line) for line in tracked_proc.stdout.splitlines() if line.strip()]
leaks = []
for p in files:
    if not p.is_file():
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for pat in forbidden:
        if pat.lower() in txt.lower():
            leaks.append(f"{p}: matched forbidden literal")
if leaks:
    print("ERROR: Leakage check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

bad_tokens = [
    ".unwrap" + "(",
    ".expect" + "(",
    "panic" + "!",
    "todo" + "!",
    "unimplemented" + "!",
]
core_src = Path("crates/genmod-core/src")
purity_hits = []
for rs in core_src.rglob("*.rs"):
    txt = rs.read_text(encoding="utf-8")
    for tok in bad_tokens:
        if tok in txt:
            purity_hits.append(f"{rs}: contains {tok}")
    if re.search(r"\bunsafe\s*[\{\(]", txt) or re.search(r"\bunsafe\s+fn\b", txt):
        purity_hits.append(f"{rs}: contains unsafe block/fn")
if purity_hits:
    print("ERROR: Core purity check failed:\n" + "\n".join(purity_hits), file=sys.stderr)
    sys.exit(1)
print("Zero-leakage and genmod-core purity verified.")
PY

echo "[3/6] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[4/6] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "[6/6] Running ruff check and live multi-engine parity/scale verification..."
uvx ruff check benchmarks/
TMP_BENCH_JSON="$(mktemp)"
trap 'rm -f "$TMP_BENCH_JSON"' EXIT
if [[ -x "/tmp/sota-venv/bin/python" ]]; then
    /tmp/sota-venv/bin/python benchmarks/run_benchmarks.py --check --runs 7 --out "$TMP_BENCH_JSON" >/dev/null
else
    uv run --with numpy,scipy,pandas,statsmodels python3 benchmarks/run_benchmarks.py --check --runs 7 --out "$TMP_BENCH_JSON" >/dev/null
fi

python3 - "$TMP_BENCH_JSON" <<'PY'
import json
import math
from pathlib import Path
import sys

live_path = Path(sys.argv[1])
for label, path in [("live", live_path), ("committed", Path("benchmarks/results.json"))]:
    if not path.exists():
        print(f"ERROR: Missing {label} benchmark receipt at {path}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(path.read_text(encoding="utf-8"))
    engines = data["scale_workload"]["engines"]
    for key in ("rust_1t", "rust_mt", "c_clang_o3_native", "python_statsmodels"):
        ms = engines[key]["compute_median_ms"]
        if not (math.isfinite(ms) and ms > 0):
            print(f"ERROR: Invalid {label} timing for {key} in {path}", file=sys.stderr)
            sys.exit(1)
    max_abs = data["parity"]["max_abs_diff"]
    iter_abs = data["parity"]["iterative_max_abs_diff"]
    if not (math.isfinite(max_abs) and max_abs <= 1e-10):
        print(f"ERROR: {label} exact parity max_abs_diff={max_abs} exceeds 1e-10", file=sys.stderr)
        sys.exit(1)
    if not (math.isfinite(iter_abs) and iter_abs <= 1e-6):
        print(f"ERROR: {label} iterative parity max_abs_diff={iter_abs} exceeds 1e-6", file=sys.stderr)
        sys.exit(1)
    if label == "live":
        r1 = engines["rust_1t"]["compute_median_ms"]
        rmt = engines["rust_mt"]["compute_median_ms"]
        c_ms = engines["c_clang_o3_native"]["compute_median_ms"]
        py_ms = engines["python_statsmodels"]["compute_median_ms"]
        print(
            f"Benchmark receipt verified: rust_1t={r1:.3f}ms, rust_mt={rmt:.3f}ms, "
            f"c_o3={c_ms:.3f}ms, py={py_ms:.3f}ms, "
            f"exact_abs_diff={max_abs:.3e}, iter_abs_diff={iter_abs:.3e}"
        )
PY

echo "All local verification checks passed cleanly."
