# StrataTok Release Notes — `v0.1.0-phase1`

**Release Date:** 2026-12-18  
**License:** Apache-2.0 (see `LICENSE` and `NOTICE`)  
**Release Scope:** **Phase 1 — Mechanics, Leakage-Free Harness, Reproducible Audit & Paper Draft**

---

## 1. What Is Verified in `v0.1.0-phase1`

This release packages the complete **Phase-1** TypeScript reference engine, interactive audit studio, leakage-free evaluation CLI, research paper draft (`paper/draft.md`), and Phase-2 Rust/GPU host handoff bundle (`scripts/phase2_host_handoff.sh`):

- **Linear-Time FSM Pre-Tokenizer (`src/tokenizer/pretokenizer.ts`, `SPEC.md`)**:
  - Configurable `rtl3` (right-to-left 3-digit integer grouping + outward fractional grouping) and `single`-digit numeric modes.
  - Explicit space/tab indentation spans (`    `, `        `, `\t\t`) isolated from newline boundaries (`\r\n`, `\n`, `\r`).
  - Deterministic ASCII `'` and curly U+2019 `’` contraction isolation (`0` stranded UTF-8 bytes `0xE2 0x80 0x99`).
  - Non-destructive UTF-8 handling (`0` lossy NFKC folding) with full 256-byte fallback and zero `<unk>` tokens.
- **Two-Stage Trainer & Held-Out `Val` Pruning (`src/tokenizer/trainer.ts`)**:
  - Stage-1 subword merges -> **held-out `Val` pruning** (eliminating single-doc bursts/dead slots before Stage 2) -> bounded-PMI Stage-2 superwords (`minStage2Pmi = 1.25`, `maxSuperwordBytes = 24`, `allowCrossNewlineSuperwords = false`).
  - Exact GPU tensor-core vocabulary alignment (`V mod 128 == 0`, e.g., `100,000 -> 100,096`).
  - Non-mergeable reserved special tokens (`[256..511]`) immune to untrusted prompt-injection spoofing (`allowSpecial = false`).
- **Verification Gates (All Passing on `v0.1.0-phase1`)**:
  - **Unit & Accounting Tests** (`npx --yes tsx --test src/tokenizer/tokenizer.test.ts`): **9/9 PASS**
  - **Adversarial Edge-Case Suite**: **16/16 PASS**
  - **10,000-String Deterministic UTF-8 Round-Trip & Spoof Fuzzer** (`eval/fuzz_roundtrip.ts`): **10,000/10,000 PASS** (`457,483` UTF-8 bytes; `1,364` spoof attempts, `0` control ID leaks)
  - **HF `tokenizer.json` Reload Parity** (`StrataTokCodec.fromHfJson`): **PASS**
  - **Typecheck & Production Bundle** (`tsc --noEmit` & `vite build`): **PASS**

---

## 2. Canonical Metrics, Leakage Gates & Stage-2 Accounting Reconciliation

- **Canonical Compression Metric**: **`BPT = utf8_bytes / token_count`** (**higher `↑` = better compression**). Signed comparators follow `Δ Tok = Active − Ref` (`< 0` means Active emits fewer tokens) and `Δ BPT = Active BPT − Ref BPT` (`> 0` means Active compresses better).
- **Strict Disjoint Splits (`data/splits.md`)**: `37 Train / 9 Val / 6 Test` unique organic documents (`1` exact + `1` near-duplicate removed prior to split). `auditSplitLeakage()` programmatically verifies:
  - `0 / 0 / 0` shared SHA-256 document hashes across `Train / Val / Test`
  - `0` shared 8-word n-grams with `Test`
  - `0` forbidden hardcoded regression fixtures in `Train` or `Val`
  - **`0 / 0` hits in `Val` and `Test`** for the **synthetic** Train-only scrape-burst canary (`tr-en-glitch`, `ZqxGlitchBannerToken` repeated 9× in one Train doc), proving `100%` pruning (`0` surviving in StrataTok Pruning ON vs. `1` in Vanilla BPE and `2` in Pruning OFF).
- **Stage-2 Merge Audit Reconciliation (Held-Out `Test`, `1,441` UTF-8 Bytes)**:
  - `S1-only` (`1,536` S1 merges, `V = 2,048`): `744` tokens (`1.94 BPT ↑`)
  - `S1-base` (`1,321` S1 merges, `V = 1,833`): `750` tokens (`1.92 BPT ↑`, `+6` token S1 budget-reallocation cost)
  - `S1+S2` (`1,321` S1 + `96` S2 merges, `V = 1,929`): `721` tokens (`2.00 BPT ↑`, **`-23` net vs. `S1-only`**, **`-29` net vs. `S1-base`**)
  - Exact in-context byte-span audit across the **15 fired Stage-2 superwords** yields **`23` total fires** (`4` Prose + `10` Code + `8` Math + `1` Web = `23`, exact 1:1 match with domain totals) and **`29` Gross Tokens Saved** relative to `S1-base` (`29 gross − 6 S1 reallocation = 23 net vs. S1-only`, zero discrepancy).

---

## 3. Explicit Scope Boundaries & Unmatched-Budget References

1. **Unmatched-Budget Reference Boundary**: External frontier tokenizers (`o200k_base` at `V = 200,019`, `cl100k_base` at `V = 100,277`, `Llama-3.x` at `V = 128,256`) are **always labeled `Unmatched Ref`** (`3.00–3.09 BPT ↑` on the Phase-1 Test split) and are **never** conflated with matched-budget baselines. Matched-budget comparisons in Phase 1 are restricted to same-train `Vanilla BPE` (`V = 2,048`, `2.08 BPT ↑` overall; StrataTok leads Prose `2.55` vs. `2.47` while intentionally disallowing cross-newline superwords in Code/Math).
2. **Rust Core Status (`crates/stratatok-core/`)**: **UNCOMPILED IN `v0.1.0-phase1` — PENDING RUST HOST VERIFICATION**. No Rust compilation, PyO3 wheel build, or Rust benchmark execution has been run for this Phase-1 release; host verification is gated in Step 1 of `scripts/phase2_host_handoff.sh`.
3. **Phase-2 Handoff**: Production `V ∈ {16,384, 65,536, 100,096}` scaling on `10B+` deduplicated tokens and ~150M / ~340M Iso-FLOP pretraining (`experiments/iso_flop.md`) are gated behind `scripts/phase2_host_handoff.sh`, which enforces `0` token-ID mismatches across all `10,016` parity vectors (`rtl3` and `single`) before launching Phase-2 training.
