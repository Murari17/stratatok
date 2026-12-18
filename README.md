# StrataTok — Two-Stage English LLM Tokenizer Lab & Audit Suite

![Release](https://img.shields.io/badge/release-v0.1.0--phase1-09090B?style=flat-square)
![License](https://img.shields.io/badge/license-Apache--2.0-09090B?style=flat-square)
![TS Reference](https://img.shields.io/badge/TS_reference-verified-16a34a?style=flat-square)
![Rust Core](https://img.shields.io/badge/Rust_core-uncompiled_pending_host-d97706?style=flat-square)

StrataTok is a deterministic, lossless-UTF-8, English-first LLM tokenizer built in two stages:

**Stage 1 subword → held-out `Val` pruning → Stage 2 PMI-guarded superword**

## Contents

- [Key Features](#key-features)
- [Execution Status](#execution-status)
- [Metric Conventions](#metric-conventions)
- [Phase-1 Audit Snapshot](#phase-1-audit-snapshot)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [License & Citation](#license--citation)

---

## Key Features

- **Linear-time finite-state pre-tokenization**
  - `rtl3` / `single` digit grouping
  - Explicit space/tab indentation runs
  - ASCII `'` and curly U+2019 `’` contraction isolation
  - Non-destructive, anti-NFKC UTF-8 handling
- **Prompt-injection-immune special tokens**: non-mergeable, reserved IDs `[256..511]`.
- **Exact in-context Stage-2 span attribution.**
- **GPU tensor-core vocabulary alignment**: `V mod 128 == 0`.

---

## Execution Status

| Component | Status | Notes |
| :-- | :-- | :-- |
| **TypeScript Reference Engine & Inspector UI**<br>`src/tokenizer/`, `src/components/` | ✅ **Compiled & Verified** | Unit suite `9/9` (`src/tokenizer/tokenizer.test.ts`); `16/16` adversarial cases; `10,000/10,000` round-trip/spoof fuzzer (`1,364` spoof attempts, `0` leaks); `fromHfJson` reload parity; `vite build`; `tsc --noEmit`. |
| **Phase 1: Mechanics & Leakage-Free Harness**<br>`eval/run_ablation.ts`, `eval/ablation_report.md`, `data/splits.md` | ✅ **Verified Locally** | Strictly disjoint `37 Train / 9 Val / 6 Test` organic micro-corpus: `0` SHA-256 overlaps, `0` 8-gram overlaps with Test, and `0` Val/Test hits for the synthetic Train-only `ZqxGlitchBannerToken` canary. |
| **Rust Production Core + PyO3 Bindings**<br>`crates/stratatok-core/` | ⚠️ **Uncompiled in `v0.1.0-phase1`** | Pending Rust host verification. Not yet compiled or benchmarked. Run `eval/verify_rust_parity.py` on a Rust host before Phase 2. |
| **Phase 2: Production Scaling & Iso-FLOP Validation**<br>`experiments/iso_flop.md` | ⏳ **Pending Rust + GPU host** | Vocab sizes `V` = 16,384, 65,536 and 100,096, trained on `10B+` deduplicated tokens, plus ~150M / ~340M Iso-FLOP pretraining runs. |

---

## Metric Conventions

These definitions are enforced everywhere in the codebase and reports.

| Metric | Definition | Reading it |
| :-- | :-- | :-- |
| **BPT** | `utf8_bytes / token_count` | Higher `↑` is better compression (fewer tokens for the same UTF-8 byte stream). |
| **Δ Tok** | `Active − Ref` | Negative (`< 0`) means the Active tokenizer emits fewer tokens than the comparator. |
| **Δ BPT** | `Active BPT − Ref BPT` | Positive (`> 0`) means the Active tokenizer compresses better. |

**Baselines:** External comparators (`o200k_base`, `cl100k_base`, `Llama-3.x`) are labeled **Unmatched Ref** unless evaluated under matched vocabulary budgets.

---

## Phase-1 Audit Snapshot

Settings: `seed = 1337`, held-out Test set = **1,441 UTF-8 bytes**.

### Token counts and compression

| Domain | Bytes | S1-Only Toks | S1-Base Toks | S1+S2 Toks | S1-Only BPT ↑ | S1+S2 BPT ↑ | Δ BPT ↑ | S2 Fires |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| English Prose | 370 | 147 | 150 | 145 | 2.52 | 2.55 | +0.03 | 4 |
| Code / Structured | 440 | 233 | 233 | 219 | 1.89 | 2.01 | +0.12 | 10 |
| Math / LaTeX | 394 | 214 | 216 | 207 | 1.84 | 1.90 | +0.06 | 8 |
| Noisy Web | 237 | 150 | 151 | 150 | 1.58 | 1.58 | 0.00 | 1 |
| **Overall** | **1,441** | **744** | **750** | **721** | **1.94** | **2.00** | **+0.06** | **23** |

### Token deltas (S1+S2 vs. baselines)

| Domain | Δ Tok vs. S1-Only | Δ Tok vs. S1-Base |
| :-- | --: | --: |
| English Prose | -2 | -5 |
| Code / Structured | -14 | -14 |
| Math / LaTeX | -7 | -9 |
| Noisy Web | 0 | -1 |
| **Overall** | **-23** | **-29** |

### Exact Stage-2 accounting

- **Fires:** `23` (`4 + 10 + 8 + 1`).
- **Gross savings vs. S1-Base:** `29` tokens (`5 + 14 + 9 + 1`, i.e., `Δ Tok = −29`).
- **Stage-1 reallocation cost:** `6` tokens (`750 − 744`).
- **Net vs. S1-Only:** `29 − 6 =` **`23` net tokens saved (`Δ Tok = −23`)**.

### Numeric modes (`rtl3` vs. `single`)

`rtl3` reduces token counts with lossless round-trip:

| Input type | Token reduction |
| :-- | --: |
| Arithmetic | -22.2% |
| Decimals | -28.0% |
| Versions | -4.9% |
| UUIDs | -12.8% |

### Amortized TypeScript timing

| Component | Throughput | Share of time |
| :-- | :-- | --: |
| Pre-tokenization | ~1.5–2.4 MB/s | ~41% |
| Stage 1 | ~1.1–1.8 MB/s | ~54% |
| Stage 2 | ~12–16 MB/s | ~5% |
| Decode | ~15–25 MB/s | — |

---

## Quick Start

### 1. Setup & Inspector UI

```bash
npm install
npm run dev
```

### 2. TypeScript tests, split audit, Stage-2 audit & fuzzer

```bash
# Unit tests: pre-tokenizer, round-trip, spoof immunity, reload parity,
# leakage & canary audit, Stage-2 audit
npx --yes tsx --test src/tokenizer/tokenizer.test.ts

# Reproducible Phase-1 ablation, Stage-2 Top-20 superword audit,
# V sweep, numeric ablation and 10k fuzzer.
# Note: 100000 aligns to 100,096 in Phase 2 to satisfy V mod 128 == 0.
npx --yes tsx eval/run_ablation.ts --vocabs 2048,16384,65536,100000 --seed 1337 --fuzz 10000
```

### 3. Rust parity gate & Phase-2 handoff

Requires a machine with `cargo`, `rustc`, `maturin`, Python ≥ 3.10 and Node ≥ 20.

```bash
# Runs cargo test, `maturin develop --release --features python`, exports 10,000 TS
# fuzzer vectors, and diffs every Rust vs. TS token-ID vector and decoded UTF-8
# string bit-for-bit.
python3 eval/verify_rust_parity.py --count 10000 --seed 1337
python3 eval/verify_rust_parity.py --count 10000 --seed 1337 --number-mode single

# Automated Rust + GPU host handoff: parity, SHA-256 archival, V sweep,
# and ~150M / ~340M Iso-FLOP launch.
bash scripts/phase2_host_handoff.sh
```

---

## Repository Structure

```text
stratatok/
├── .github/
│   └── workflows/
│       └── ci.yml                    # TS unit tests, 10k fuzzer, tsc --noEmit, vite build
├── crates/
│   └── stratatok-core/               # UNCOMPILED in v0.1.0-phase1 (pending Rust host)
│       ├── Cargo.toml
│       ├── README.md
│       └── src/
│           ├── lib.rs                # Crate root & optional PyO3 / Rayon Python bindings
│           ├── pretokenizer.rs       # Linear-time FSM pre-tokenizer (rtl3/single, U+2019, indents)
│           ├── codec.rs              # Two-stage u64-pair BPE codec & tokenizer.json loader
│           └── trainer.rs            # Multi-threaded Stage-1 / Val-prune / Stage-2 trainer
├── data/
│   └── splits.md                     # 37 Train / 9 Val / 6 Test split, SHA-256 dedup, canary audit
├── eval/
│   ├── ablation_report.md            # Reconciled Phase-1 report & canonical BPT (↑) tables
│   ├── baselineComparators.ts        # Matched & Unmatched Ref comparators (o200k, cl100k, Llama-3.x)
│   ├── benchmarkData.ts              # Held-out Test domain samples & full-scale accounting tables
│   ├── evaluator.ts                  # CANONICAL_BPT_DEFINITION & auditStage2MergesOnTest
│   ├── export_parity_vectors.ts      # Deterministic 10k fuzzer + 16 adversarial export for Rust diff
│   ├── fuzz_roundtrip.ts             # 10,000-string UTF-8 round-trip & spoof fuzzer
│   ├── run_ablation.ts               # CLI ablation, V sweep, numeric mode & Stage-2 audit harness
│   └── verify_rust_parity.py         # Host gate: cargo test, maturin develop, bit-for-bit diff
├── experiments/
│   └── iso_flop.md                   # Phase-2 ~150M / ~340M Iso-FLOP & 10B+ token scaling plan
├── paper/
│   └── draft.md                      # arXiv-style Phase-1 draft & Threats to Validity
├── scripts/
│   └── phase2_host_handoff.sh        # `set -euo pipefail` Rust + GPU host handoff runner
├── src/
│   ├── components/
│   │   ├── BenchmarksView.tsx        # BPT (↑), Δ Tok (Active − Ref), Unmatched Ref UI
│   │   ├── Header.tsx                # Top navigation & active artifact status header
│   │   ├── SpecAndIsoFlopView.tsx    # Interactive architecture spec & Iso-FLOP calculator
│   │   ├── TokenizerLab.tsx          # Interactive FSM / span / BPT inspector
│   │   └── TrainerView.tsx           # Stage-1 / Val-prune / Stage-2 training controls
│   └── tokenizer/
│       ├── adversarial.ts            # 16 adversarial UTF-8, RTL-3 & spoof-immunity test cases
│       ├── codec.ts                  # Lossless UTF-8 encode/decode & fromHfJson reload parity
│       ├── corpus.ts                 # Organic splits + synthetic Train-only ZqxGlitchBannerToken
│       ├── pretokenizer.ts           # Linear-time FSM (rtl3/single, U+2019, indent runs)
│       ├── specialTokens.ts          # Non-mergeable reserved tokens [256..511]
│       ├── tokenizer.test.ts         # 9/9 unit, leakage, canary, adversarial & accounting suite
│       ├── trainer.ts                # Stage-1 subword, Val pruning, PMI-guarded Stage-2
│       └── types.ts                  # Core tokenizer, manifest & leakage-audit TypeScript types
├── .gitignore
├── CITATION.cff                      # v0.1.0-phase1 citation metadata
├── LICENSE                           # Apache-2.0
├── NOTICE                            # Attribution, Unmatched Ref & Rust-host caveats
├── package.json
├── README.md
├── RELEASE_NOTES.md
├── SPEC.md                           # Formal FSM & two-stage architecture specification
├── tsconfig.json
└── vite.config.ts
```

---

## License & Citation

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution, third-party **Unmatched Ref** baseline caveats, and the uncompiled Rust-core disclosure (`crates/stratatok-core/` pending host verification).

```bibtex
@software{murari2026stratatok,
  author  = {Murari},
  title   = {StrataTok: Two-Stage English Tokenizer Specification and Inspector},
  year    = {2026},
  version = {v0.1.0-phase1},
  url     = {https://github.com/Murari17/stratatok},
  license = {Apache-2.0}
}
```
