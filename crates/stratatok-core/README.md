# `stratatok-core` (Rust Production Core + PyO3 Bindings)

> **BUILD STATUS: UNCOMPILED IN `v0.1.0-phase1` — PENDING RUST HOST VERIFICATION**
>
> `crates/stratatok-core/` ships as source in the `v0.1.0-phase1` release and has **NOT been compiled, `cargo test`-verified, or benchmarked yet**. All live metrics in `eval/ablation_report.md` and the interactive UI were produced by the TypeScript reference implementation (`src/tokenizer/`).
>
> **Do not proceed to Phase-2 scaling (`V ∈ {16,384, 65,536, 100,096}` on 10B+ tokens) until the Rust host parity gate below passes with `0` mismatches across all 10,000 fuzzer strings.**

---

## Architecture Parity with TypeScript Reference (`src/tokenizer/`)

`crates/stratatok-core` mirrors the exact specification in `SPEC.md` and `src/tokenizer/`:

- `src/pretokenizer.rs` — Linear-time `$O(n)$` finite-state pre-tokenizer (no catastrophic regex backtracking):
  - Right-to-left 3-digit grouping (`rtl3`: `10000 -> 10|000`, `3.1415926 -> 3|.|141|592|6`) or `single`-digit mode.
  - Explicit space/tab indentation spans (`    `, `\t\t`) isolated from newline boundaries (`\r\n`, `\n`, `\r`).
  - Deterministic ASCII `'` and curly U+2019 `’` contraction isolation (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`, `’t`, etc.) with zero stranded UTF-8 bytes.
  - Non-destructive UTF-8 handling (zero NFKC folding).
- `src/codec.rs` — Two-stage BPE encoder/decoder with `u64`-packed pair keys (`(left << 32) | right`), exact `tokenizer.json` schema compatibility (`StrataTok::from_file`), `allow_special = false` prompt-injection immunity (`[256..511]` never emitted on untrusted strings), and lossless 256-byte fallback decoding.
- `src/trainer.rs` — Multi-threaded two-stage trainer (`Stage 1` subword -> held-out `Val` pruning -> PMI-guarded `Stage 2` superword with `max_superword_bytes = 24` and `allow_cross_newline = false`) enforcing `V mod 128 == 0` GPU tensor-core alignment.
- `src/lib.rs` — Optional `PyO3` (`--features python`) bindings exposing `StrataTok.from_file`, `encode`, `decode`, and Rayon-parallel `encode_batch`.

---

## Mandatory Rust Host Verification & 10,000-String Parity Checklist

Run the following on any Linux/macOS/Windows host with **Rust ≥ 1.78 (`cargo`, `rustc`)**, **Python ≥ 3.10**, **`maturin` (`pip install maturin`)**, and **Node.js ≥ 20**:

### One-Command Automated Parity Gate (Recommended)
```bash
python3 eval/verify_rust_parity.py --count 10000 --seed 1337
python3 eval/verify_rust_parity.py --count 10000 --seed 1337 --number-mode single
```

What `eval/verify_rust_parity.py` executes:
1. `cargo test --release` in `crates/stratatok-core/`
2. `maturin develop --release --features python` in `crates/stratatok-core/`
3. `npx --yes tsx eval/export_parity_vectors.ts` to emit deterministic `tokenizer.json` + all `16` adversarial cases + all `10,000` fuzzer strings (`eval/fuzz_roundtrip.ts`) with reference TypeScript token IDs
4. Loads the exact same `tokenizer.json` in `stratatok_core.StrataTok.from_file(...)` and verifies:
   - `rust_ids == ts_ids` across all `10,016` strings (`0` mismatches)
   - `rust_decoded == input` across all `10,016` strings (`0` UTF-8 round-trip failures)
   - `0` special control IDs (`256..511`) leaked on untrusted spoof strings
   - Reports wall-clock Rust PyO3 vs. TypeScript throughput (MB/s).

### Manual Build Commands
```bash
cd crates/stratatok-core

# 1. Run Rust unit tests
cargo test --release

# 2. Build & install Python PyO3 wheel
pip install maturin
maturin develop --release --features python

# 3. Quick Python smoke test
python3 -c "import stratatok_core; print(dir(stratatok_core.StrataTok))"
```
