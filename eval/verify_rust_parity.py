#!/usr/bin/env python3
"""
StrataTok Rust-vs-TypeScript Host Parity & Throughput Verification Harness
==========================================================================
Executes the complete Rust verification checklist on a host with `cargo`/`rustc`
and `maturin` installed:

  1. Runs `cargo test --release` in `crates/stratatok-core/` (unit tests + invariants).
  2. Builds & installs the PyO3 extension via `maturin develop --release --features python`.
  3. Exports the deterministic Phase-1 `tokenizer.json` + all 10,000 exact fuzzer vectors
     (plus all 16 adversarial cases) from the TypeScript reference codec via
     `npx --yes tsx eval/export_parity_vectors.ts`.
  4. Loads the exact same `tokenizer.json` in `stratatok_core.StrataTok.from_file(...)`
     and asserts 100.00% bit-exact parity across ALL 10,016 strings:
       - `rust_ids == ts_ids` (exact u32 token ID vector equality)
       - `rust_decoded == input` (lossless UTF-8 round-trip)
       - `0` special control IDs `[256..511]` emitted on untrusted spoof strings.
  5. Reports Rust vs. TypeScript encode/decode throughput (MB/s) and speedup ratio.

Usage:
  python3 eval/verify_rust_parity.py --count 10000 --seed 1337
  python3 eval/verify_rust_parity.py --count 10000 --seed 1337 --number-mode single
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CRATE_DIR = REPO_ROOT / "crates" / "stratatok-core"
SPECIAL_ID_MIN = 256
SPECIAL_ID_MAX = 511


def run_step(cmd: list[str], cwd: Path, capture: bool = False) -> subprocess.CompletedProcess[str]:
    print(f"\n[RUN] ({cwd}) $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        capture_output=capture,
        check=False,
    )
    if proc.returncode != 0:
        if capture:
            if proc.stdout:
                print(proc.stdout)
            if proc.stderr:
                print(proc.stderr, file=sys.stderr)
        sys.exit(f"[FAIL] Command exited with code {proc.returncode}: {' '.join(cmd)}")
    return proc


def check_host_toolchain() -> None:
    missing: list[str] = []
    for tool in ("cargo", "rustc", "maturin", "npx"):
        if shutil.which(tool) is None:
            missing.append(tool)
    if missing:
        sys.exit(
            "[ERROR] Missing required host tools: "
            + ", ".join(missing)
            + "\nInstall Rust (https://rustup.rs), maturin (`pip install maturin`), "
            + "and Node.js >= 20 before running Rust host parity verification."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify 100% token-ID and UTF-8 parity between Rust stratatok-core and TS codec."
    )
    parser.add_argument("--count", type=int, default=10_000, help="Number of fuzzer strings (default: 10000)")
    parser.add_argument("--seed", type=int, default=1337, help="Deterministic PRNG seed (default: 1337)")
    parser.add_argument(
        "--number-mode",
        choices=("rtl3", "single"),
        default="rtl3",
        help="Numeric grouping mode to verify (default: rtl3)",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip cargo test & maturin develop (assumes stratatok_core is already installed)",
    )
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Keep exported tokenizer.json and parity_vectors.jsonl in temp dir after run",
    )
    args = parser.parse_args()

    check_host_toolchain()

    if not args.skip_build:
        # Step 1: Rust unit tests & round-trip / alignment invariants
        run_step(["cargo", "test", "--release"], cwd=CRATE_DIR)

        # Step 2: Build and install PyO3 extension module into active Python env
        run_step(
            ["maturin", "develop", "--release", "--features", "python"],
            cwd=CRATE_DIR,
        )

    try:
        import stratatok_core  # type: ignore[import-not-found]
    except ImportError as exc:
        sys.exit(
            f"[FAIL] Could not import `stratatok_core` after maturin build: {exc}\n"
            "Ensure maturin installed into the same Python interpreter running this script."
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="stratatok_parity_"))
    try:
        # Step 3: Export TS tokenizer.json + 10,000 exact fuzzer vectors + 16 adversarial cases
        export_proc = run_step(
            [
                "npx",
                "--yes",
                "tsx",
                "eval/export_parity_vectors.ts",
                "--out",
                str(tmp_dir),
                "--count",
                str(args.count),
                "--seed",
                str(args.seed),
                "--number-mode",
                args.number_mode,
            ],
            cwd=REPO_ROOT,
            capture=True,
        )
        meta = json.loads(export_proc.stdout)
        tokenizer_path = Path(meta["tokenizer_path"])
        vectors_path = Path(meta["vectors_path"])

        print(
            f"\n[INFO] Loaded TS reference manifest: V={meta['active_vocab_size']} "
            f"(S1={meta['stage1_merges']}, S2={meta['stage2_merges']}), "
            f"SHA={meta['tokenizer_sha256'][:12]}, cases={meta['total_cases']}, "
            f"bytes={meta['total_utf8_bytes']:,}",
            flush=True,
        )

        # Step 4: Load identical tokenizer.json in Rust PyO3 codec
        rust_tok = stratatok_core.StrataTok.from_file(str(tokenizer_path))

        mismatches = 0
        decode_failures = 0
        spoof_leaks = 0
        spoof_checked = 0
        total_cases = 0
        total_bytes = 0
        first_mismatch: dict[str, object] | None = None

        t0 = time.perf_counter()
        with vectors_path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                rec = json.loads(raw)
                text: str = rec["input"]
                ts_ids: list[int] = rec["ts_ids"]
                allow_special: bool = bool(rec["allow_special"])
                is_spoof: bool = bool(rec["is_spoof_test"])

                rust_ids = list(rust_tok.encode(text, allow_special))
                rust_decoded = rust_tok.decode(rust_ids)

                total_cases += 1
                total_bytes += len(text.encode("utf-8"))

                if is_spoof and not allow_special:
                    spoof_checked += 1
                    if any(SPECIAL_ID_MIN <= tid <= SPECIAL_ID_MAX for tid in rust_ids):
                        spoof_leaks += 1

                if rust_decoded != text:
                    decode_failures += 1
                    if first_mismatch is None:
                        first_mismatch = {
                            "type": "decode_mismatch",
                            "line": line_no,
                            "kind": rec["kind"],
                            "input": repr(text[:120]),
                            "rust_decoded": repr(rust_decoded[:120]),
                        }

                if rust_ids != ts_ids:
                    mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = {
                            "type": "token_id_mismatch",
                            "line": line_no,
                            "kind": rec["kind"],
                            "allow_special": allow_special,
                            "input": repr(text[:120]),
                            "ts_ids_head": ts_ids[:20],
                            "rust_ids_head": rust_ids[:20],
                            "ts_len": len(ts_ids),
                            "rust_len": len(rust_ids),
                        }

        rust_elapsed_s = max(1e-6, time.perf_counter() - t0)
        rust_mbs = (total_bytes / (1024 * 1024)) / rust_elapsed_s
        ts_mbs = float(meta["ts_throughput_mbs"])
        speedup = rust_mbs / max(1e-6, ts_mbs)

        print("\n=== StrataTok Rust-vs-TS Parity Summary ===")
        print(f"Number mode        : {args.number_mode}")
        print(f"Cases verified     : {total_cases:,} ({meta['adversarial_count']} adversarial + {meta['fuzz_count']:,} fuzz)")
        print(f"Total UTF-8 bytes  : {total_bytes:,} B")
        print(f"Token ID mismatches: {mismatches}")
        print(f"UTF-8 RT failures  : {decode_failures}")
        print(f"Spoof attempts     : {spoof_checked:,} (Control ID leaks: {spoof_leaks})")
        print(f"TS Reference Speed : {ts_mbs:.2f} MB/s ({meta['ts_encode_decode_ms']:.2f} ms)")
        print(f"Rust PyO3 Speed    : {rust_mbs:.2f} MB/s ({rust_elapsed_s * 1000:.2f} ms) -> {speedup:.1f}x vs TS")

        if mismatches > 0 or decode_failures > 0 or spoof_leaks > 0:
            print("\n[FAIL] First divergence detected:", json.dumps(first_mismatch, indent=2), file=sys.stderr)
            sys.exit(1)

        print("\n[PASS] 100.00% bit-exact Rust <-> TypeScript parity verified across all cases.")
    finally:
        if args.keep_artifacts:
            print(f"[INFO] Preserved parity artifacts in: {tmp_dir}")
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
