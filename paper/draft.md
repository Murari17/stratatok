# StrataTok: Deterministic Two-Stage Subword-to-Superword English LLM Tokenization with Strict Leakage Auditing

**Version:** `v0.1.0-phase1` (Preprint Draft — Phase-1 Mechanics & Leakage-Free Audit)  
**Authors:** StrataTok Contributors  
**Date:** December 18, 2026  
**License:** Apache-2.0 (`LICENSE`, `NOTICE`, `CITATION.cff`)  
**Scope Notice:** *All empirical measurements reported in this draft come strictly from **Phase 1** (the verified TypeScript reference implementation on a strictly disjoint `37 Train / 9 Val / 6 Test` organic micro-corpus). The companion Rust/PyO3 core (`crates/stratatok-core/`) is **UNCOMPILED IN `v0.1.0-phase1` — PENDING RUST HOST VERIFICATION**, and **Phase 2** (`V ∈ {16,384, 65,536, 100,096}` on `10B+` deduplicated tokens + ~150M / ~340M Iso-FLOP pretraining) is deferred to a Rust + GPU host via `scripts/phase2_host_handoff.sh`.*

---

## Abstract

Modern large language model (LLM) tokenizers routinely optimize raw compression over multilingual web scrapes while overlooking four systems-level failure modes: (i) unaligned vocabulary sizes and uncounted embedding/softmax parameter taxes ($2 \cdot V \cdot d$), (ii) lossy Unicode normalization or regex pre-tokenization bugs that strand multi-byte UTF-8 contractions and distort numeric place values, (iii) single-document scrape bursts ("glitch tokens") admitted into BPE merge tables without held-out validation pruning, and (iv) prompt-injection spoofing of reserved control tokens. We present **StrataTok**, a deterministic, lossless-UTF-8, two-stage (**Stage 1 subword $\to$ held-out validation pruning $\to$ bounded-PMI Stage 2 superword**) English-first tokenizer backed by a linear-time $O(n)$ finite-state pre-tokenizer with right-to-left 3-digit (`rtl3`) or `single`-digit numeric grouping, explicit indentation spans, non-destructive UTF-8 handling (zero NFKC folding), GPU tensor-core vocabulary alignment ($V \bmod 128 = 0$), and spoof-immune reserved special tokens (`[256..511]`).

In this **Phase-1** release (`v0.1.0-phase1`), we establish a leakage-free, reproducible evaluation harness enforcing one canonical compression metric—$\text{BPT} = \text{utf8\_bytes} / \text{token\_count}$ (**higher $\uparrow$ = better compression**)—and strict separation between matched-budget baselines and unmatched-budget external references (`o200k_base`, `cl100k_base`, `Llama-3.x`). On our strictly disjoint held-out `Test` split (`1,441` UTF-8 bytes; `0/0/0` SHA-256 overlap, `0` 8-gram overlap, `0/0` synthetic glitch-canary overlap in `Val`/`Test`), Stage-2 bounded-PMI superwords (`15` unique active merges firing `23` times) improve compression over full-budget `S1-only` from `1.94` to **`2.00 BPT`** (`-23` net tokens: `29` in-context gross tokens saved relative to `S1-base` minus `6` tokens of Stage-1 budget reallocation cost, with zero domain regressions). Held-out `Val` pruning eliminates `100%` of the Train-only synthetic scrape-burst canary (`0` surviving vs. `1` in matched Vanilla BPE and `2` with pruning OFF) at zero BPT cost. Finally, a deterministic `10,000`-string UTF-8 round-trip and spoof-immunity fuzzer passes `10,000 / 10,000` (`1,364` control-token injection attempts, `0` leaks), alongside `16 / 16` adversarial edge cases and `9 / 9` unit/accounting invariants. We release the complete specification, interactive audit suite, and automated Phase-2 Rust/GPU handoff protocol for community reproduction at scale.

---

## 1. Introduction & Exact Accounting Principles

Tokenizer design directly shapes model sequence length, arithmetic and code inductive biases, KV-cache footprint, and `nn.Embedding` / `lm_head` compute. Yet published tokenizer comparisons frequently conflate raw compression ratio with downstream quality or compare a small experimental vocabulary against a `100k–200k` frontier vocabulary without accounting for parameter and softmax FLOP budgets.

StrataTok is governed by four non-negotiable engineering principles:

1. **Canonical Metric Direction**: Throughout code, CLI tables, reports, and UI, we enforce one unambiguous compression metric:
   $$\text{BPT} = \frac{\text{utf8\_bytes}}{\text{token\_count}} \qquad (\text{higher } \uparrow \text{ = better compression})$$
   Signed deltas are always written explicitly as $\Delta\text{Tok} = \text{Active} - \text{Ref}$ (negative $< 0$ means Active emits fewer tokens) and $\Delta\text{BPT} = \text{Active BPT} - \text{Ref BPT}$ (positive $> 0$ means Active compresses better).
2. **Separation of Compression from Parameter Tax**: We account explicitly for untied embedding + `lm_head` parameters ($2 \cdot V \cdot d$), BF16 memory footprint, per-token `lm_head` GEMM FLOPs ($6 \cdot V \cdot d$), and exact tensor-core padding ($V \bmod 128 = 0$, aligning `100,000` to `100,096 = 782 × 128`).
3. **Strict Leakage & Matched-Budget Hygiene**: Every corpus ingestion runs FIPS 180-4 SHA-256 deduplication and 3-word shingle Jaccard filtering ($\ge 0.80$) before assigning immutable `Train / Val / Test` splits, verified by `auditSplitLeakage()`. Frontier tokenizers (`o200k_base` 200k, `cl100k_base` 100k, `Llama-3.x` 128k) are permanently tagged **`Unmatched Ref`** and never compared as same-budget peers to smaller vocabularies.
4. **Honest Stage Separation**: Mechanics, invariants, and accounting are verified locally in **Phase 1** (TypeScript reference engine); multi-billion-token `V ∈ {16,384, 65,536, 100,096}` sweeps and ~150M / ~340M Iso-FLOP pretraining are strictly separated into **Phase 2** on a Rust + GPU host after passing bit-exact parity (`eval/verify_rust_parity.py`).

---

## 2. Method: The StrataTok Architecture

### 2.1 Linear-Time Finite-State Pre-Tokenizer ($O(n)$)
Rather than relying on PCRE/Unicode regexes susceptible to catastrophic backtracking or subtle multi-byte apostrophe bugs, StrataTok implements a deterministic single-pass finite-state machine (`SPEC.md`, `src/tokenizer/pretokenizer.ts`, mirrored in `crates/stratatok-core/src/pretokenizer.rs`):

- **Numeric Place-Value Grouping (`rtl3` vs. `single`)**:
  - In default `rtl3` mode, contiguous ASCII integer digits are grouped strictly **right-to-left** in 3-digit chunks (`10000 -> 10|000`, `1234567 -> 1|234|567`, 30-digit integers into 10 exact triples), aligning place-value boundaries across magnitudes; fractional digits immediately following `.` group outward left-to-right (`3.1415926 -> 3|.|141|592|6`).
  - In `single` mode, every ASCII digit emits an isolated 1-byte `NUMBER` span (`2026 -> 2|0|2|6`) for math-specialized ablations.
- **Explicit Indentation & Line-Ending Isolation**: Runs of leading spaces (`    `, `        `) and tabs (`\t\t`) are emitted as explicit `INDENT_SPACE` / `INDENT_TAB` spans, strictly separated from line endings (`\r\n`, `\n`, `\r` as `NEWLINE`) so CRLF/LF preservation is lossless and never corrupted by greedy `\s*[\r\n]+` regexes.
- **Deterministic ASCII & Curly Contraction Isolation**: Both ASCII apostrophe `'` (U+0027) and typographic right single quotation mark `’` (U+2019, UTF-8 `0xE2 0x80 0x99`) followed by English clitics (`s`, `t`, `re`, `ve`, `m`, `ll`, `d`, case-insensitive) emit cohesive `CONTRACTION` spans (`'t`, `’t`, `'re`, `’ve`, etc.). This eliminates UTF-8 byte-stranding failures where `don’t` splits into `·don`, `0xE2`, `0x80`, `0x99`, `t`.
- **Non-Destructive UTF-8 (Anti-NFKC)**: StrataTok performs **zero** NFKC/NFKD normalization. Mathematical superscripts (`x²`), vulgate fractions (`½`), blackboard bold (`ℝ`), NBSP (`\u00A0`), ligatures (`ﬁle`), NFD combining marks (`cafe\u0301`), ZWJ emoji sequences (`👨‍👩‍👧‍👦`), and ASCII control bytes (`\x00`–`\x7F`) round-trip byte-for-byte via the 256-byte base alphabet (`[0..255]`) with zero `<unk>` tokens.
- **Spoof-Immune Reserved Special Tokens (`[256..511]`)**: Control channels (`<|bos|>`, `<|eos|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end_turn|>`, `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`, `<|tool_call|>`, `<|tool_call_end|>`, `<|thought|>`, etc.) occupy reserved IDs `256..511`, never participate in BPE merges, and are **only** parsed when callers explicitly pass `allowSpecial = true` on trusted prompt templates. On untrusted user text (`allowSpecial = false`), literal `<|system|>` strings tokenize strictly as ordinary text bytes.

### 2.2 Two-Stage Training with Stage-1-Before-Pruning & Bounded-PMI Stage 2
StrataTok decouples intra-span subword compression from cross-boundary superword learning in three sequential phases (`src/tokenizer/trainer.ts`):

1. **Stage 1 (Intra-Span Subword BPE — 86% of merge budget)**: Standard byte-level BPE operates strictly *within* each FSM pre-token span (`WORD`, `CONTRACTION`, `INDENT_SPACE`, `LATEX`, `PUNCT`, etc.), guaranteeing that Stage-1 tokens never cross structural boundaries.
2. **Held-Out `Val` Pruning (Executed *Before* Stage 2)**: Every Stage-1 merge is audited exclusively on the strictly disjoint `Val` split (zero `Train` or `Test` contamination). Candidates failing validation support (`valCount < minValCount`), shard-dispersion entropy, or single-document burst ratios (`train/val` drift) are pruned **before** Stage 2 runs, preventing glitch-token cascades from entering superword merges. A dependency-closure pass ensures `0` dangling parent IDs (`danglingParentRefs === 0`).
3. **Stage 2 (Bounded-PMI Cross-Boundary Superwords — up to 14% of merge budget)**: Operating over the pruned Stage-1 token stream, Stage 2 relaxes select adjacent pre-token boundaries under strict structural and statistical gates:
   - **Gating Policy (`isSuperwordPairAllowed`)**: Prohibits merging across newlines (`allowCrossNewlineSuperwords = false`), forbids merging `NUMBER`, `SPECIAL`, or right-hand `INDENT_*` spans, blocks sentence-boundary merges (e.g., `end.` + ` The`), and enforces `maxSuperwordBytes = 24`.
   - **Bounded-PMI Scoring**: Candidate pairs $(a, b)$ must meet minimum frequency and $\text{PMI}(a, b) = \log_2 \frac{P(a, b)}{P(a) P(b)} \ge 1.25$, ranked by frequency weighted by bounded PMI and length cap so ultra-rare high-PMI artifacts cannot displace high-utility structural bigrams (e.g., `\mathcal{`, `.append(`, `:·list[`, `····return`, `·don’t`).

### 2.3 Determinism, Serialization & Parity Contract
Every training run emits a deterministic manifest recording seed, config snapshot, FIPS 180-4 SHA-256 dataset manifest hash, and SHA-256 of the serialized Hugging Face-compatible `tokenizer.json`. `StrataTokCodec.fromHfJson` reloads the serialized artifact and verifies exact token-ID parity with the in-memory trained codec.

---

## 3. Phase-1 Evaluation, Leakage Audit & Reconciled Stage-2 Audit

All experiments below were executed reproducibly via:
```bash
npx --yes tsx eval/run_ablation.ts --vocabs 2048,16384,65536,100000 --seed 1337 --fuzz 10000
```
- **Dataset Manifest SHA-256**: `578dbe3dd0a8ccb7807e6100bdc7782aef5c949ca586b1c3fe3f9325baaa0cd2` (`seed = 1337`)
- **Phase-1 Disjoint Splits**: `37` unique `Train` docs (~24 KB, 65% English Prose / 20% Code / 10% Math / 5% Noisy Web), `9` `Val` docs, `6` `Test` docs (`1` exact + `1` near-duplicate removed prior to splitting).
- **Leakage Audit Gate**: **PASS** (`0/0/0` SHA-256 overlap, `0` shared 8-word n-grams with `Test`, `0` forbidden hardcoded fixtures in `Train`/`Val`, **`0` hits in `Val` and `0` in `Test`** for the Train-only synthetic glitch canary `tr-en-glitch` / `ZqxGlitchBannerToken`).

### 3.1 Same-Budget Matched-Train Ablation (Held-Out `Test` Split, `1,441` UTF-8 Bytes)

| Arm (Identical 37-Doc Train, Budget = 1,536 Merges) | Active $V$ | Merges (S1 + S2) | Pruned | Surviving Synthetic Canary | Overall BPT ($\uparrow$) | Prose BPT ($\uparrow$) | Code BPT ($\uparrow$) | Math BPT ($\uparrow$) | Web BPT ($\uparrow$) | Typo Infl. ($\downarrow$) | RT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Vanilla BPE (Matched Train)** | 2,048 | 1,536 + 0 | 0 | **1** (`ZqxGlitch`, synth.) | 2.08 | 2.47 | 2.21 | 2.01 | 1.60 | +10.0% | PASS |
| **StrataTok Stage 1 Only** | 2,048 | 1,536 + 0 | 10 | **0** | 1.94 | 2.52 | 1.89 | 1.84 | 1.58 | +9.0% | PASS |
| **StrataTok S1+S2 (Pruning OFF)** | 1,934 | 1,321 + 101 | 0 | **2** (`ZqxGlitch`, synth.) | 2.00 | 2.55 | 2.01 | 1.90 | 1.58 | +10.0% | PASS |
| **StrataTok S1+S2 (Pruning ON)** | 1,929 | 1,321 + 96 | 25 | **0** | **2.00** | **2.55** | **2.01** | **1.90** | **1.58** | +10.0% | **PASS** |

*Key Observations*:
1. **Pruning removes 100% of the synthetic burst canary at zero BPT loss**: Both Vanilla BPE (`1`) and Pruning-OFF StrataTok (`2`) admit `ZqxGlitchBannerToken` merges; held-out `Val` pruning removes `25` burst/dead candidates, dropping surviving canary tokens to `0` while keeping Overall BPT identical (`2.00` vs. `2.00`).
2. **Honest Phase-1 Trade-off vs. Matched Vanilla BPE**: On English Prose, StrataTok S1+S2 outperforms matched Vanilla BPE (`2.55` vs. `2.47 BPT`, `+3.2%`) using `119` fewer vocabulary slots (`1,929` vs. `2,048`). On Code (`2.01` vs. `2.21`) and Math (`1.90` vs. `2.01`), Vanilla `cl100k`-style regex edges out raw BPT at `V = 2,048` because it freely merges `\n    ` across newlines and attaches leading spaces onto punctuation, whereas StrataTok enforces `allowCrossNewlineSuperwords = false`, RTL-3 digit boundaries, and explicit indentation spans to preserve structural fidelity for downstream arithmetic/AST generation (tested in Phase 2).

### 3.2 Exact Reconciled Stage-2 Superword Audit (`S1+S2` vs. `S1-Only` & `S1-Base`)

Comparing `S1+S2` (`1,321` S1 + `96` S2) against both full-budget `S1-only` (`1,536` S1) and its exact Stage-1 prefix `S1-base` (`1,321` S1) demonstrates **zero Stage-2 regression** in every domain:

| Domain | Bytes | `S1-Only` Toks | `S1-Base` Toks | `S1+S2` Toks | $\Delta$ Tok (`S1+S2−S1-Only`) | $\Delta$ Tok (`S1+S2−S1-Base`) | `S1-Only` BPT ($\uparrow$) | `S1+S2` BPT ($\uparrow$) | $\Delta$ BPT ($\uparrow$) | S2 Fires |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **English Prose** | 370 | 147 | 150 | **145** | **-2** | **-5** | 2.52 | **2.55** | **+0.03** | 4 |
| **Code / Structured** | 440 | 233 | 233 | **219** | **-14** | **-14** | 1.89 | **2.01** | **+0.12** | 10 |
| **Math / LaTeX** | 394 | 214 | 216 | **207** | **-7** | **-9** | 1.84 | **1.90** | **+0.06** | 8 |
| **Noisy Web** | 237 | 150 | 151 | **150** | **0** | **-1** | 1.58 | **1.58** | **0.00** | 1 |
| **Overall** | **1,441** | **744** | **750** | **721** | **-23** | **-29** | **1.94** | **2.00** | **+0.06** | **23** |

**Exact Gross-vs-Net Accounting Identity**: Matching each fired Stage-2 superword's exact `[byteStart, byteEnd)` span inside the full document against the `S1-base` token stream reconciles every single token with zero discrepancy:
$$\underbrace{29\text{ Gross Toks Saved (15 merges, 23 fires vs. }\text{S1-base})}_{5\text{ Prose} + 14\text{ Code} + 9\text{ Math} + 1\text{ Web}} \;-\; \underbrace{6\text{ S1 Budget-Reallocation Cost}}_{\text{S1-base } (750) - \text{S1-only } (744)} \;=\; \underbrace{23\text{ Net Toks Saved vs. }\text{S1-only}}_{\text{S1-only } (744) - \text{S1+S2 } (721)}$$

| Rank | Token ID | Superword Literal | Bytes | Train PMI | Test Fires | In-Context S1 Subwords | Gross Toks Saved (vs. `S1-Base`) | Bytes Covered | Prose | Code | Math | Web |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1868 | `\mathcal{` | 9 | 7.513 | 4 | 2 | **4** | 36 | 0 | 0 | 4 | 0 |
| 2 | 1846 | `.append(` | 8 | 5.419 | 2 | 3 | **4** | 16 | 0 | 2 | 0 | 0 |
| 3 | 1847 | `:·list[` | 7 | 5.326 | 2 | 3 | **4** | 14 | 0 | 2 | 0 | 0 |
| 4 | 1852 | `·len(` | 5 | 6.502 | 3 | 2 | **3** | 15 | 0 | 3 | 0 | 0 |
| 5 | 1851 | `$·and` | 5 | 3.691 | 2 | 2 | **2** | 10 | 0 | 0 | 2 | 0 |
| 6 | 1841 | `;·it’s` | 8 | 7.439 | 1 | 3 | **2** | 8 | 1 | 0 | 0 | 0 |
| 7 | 1906 | `$,·the` | 6 | 6.206 | 1 | 3 | **2** | 6 | 0 | 0 | 1 | 0 |
| 8 | 1836 | `········if` | 10 | 7.396 | 1 | 2 | **1** | 10 | 0 | 1 | 0 | 0 |
| 9 | 1839 | `····return` | 10 | 6.409 | 1 | 2 | **1** | 10 | 0 | 1 | 0 | 0 |
| 10 | 1842 | `·we’ve` | 8 | 9.049 | 1 | 2 | **1** | 8 | 1 | 0 | 0 | 0 |
| 11 | 1843 | `·don’t` | 8 | 7.311 | 1 | 2 | **1** | 8 | 1 | 0 | 0 | 0 |
| 12 | 1850 | `\frac{` | 6 | 7.098 | 1 | 2 | **1** | 6 | 0 | 0 | 1 | 0 |
| 13 | 1838 | `,·and` | 5 | 3.424 | 1 | 2 | **1** | 5 | 1 | 0 | 0 | 0 |
| 14 | 1888 | `n’t` | 5 | 7.557 | 1 | 2 | **1** | 5 | 0 | 0 | 0 | 1 |
| 15 | 1921 | `es:` | 3 | 3.975 | 1 | 2 | **1** | 3 | 0 | 1 | 0 | 0 |
| **Total** | **15 rows** | **All active S2 merges** | — | — | **23** | — | **29 gross** *(−6 S1 realloc = −23 net)* | **160** | **4** | **10** | **8** | **1** |

### 3.3 Numeric Mode Ablation, Unmatched References & 10,000-String Fuzz Gate
- **Numeric Grouping (`rtl3` vs. `single`)**: On dedicated stress suites (`seed = 1337`), `rtl3` reduces tokens by **-22.2%** on 6–10 digit Arithmetic (`63` vs. `81` tokens; `1.29` vs. `1.00 BPT ↑`), **-28.0%** on high-precision Decimals (`54` vs. `75`; `1.50` vs. `1.08 BPT ↑`), **-4.9%** on Semver Versions (`58` vs. `61`), and **-12.8%** on RFC-4122 UUIDs (`68` vs. `78`), with `100%` lossless round-trip in both modes.
- **Unmatched-Budget External References (`1,444` B combined Test)**: Explicitly separated from matched baselines — `o200k_base` (`V = 200,019`, `467` toks, `3.09 BPT ↑`, `ΔTok(Act−Ref) = +257`), `cl100k_base` (`V = 100,277`, `481` toks, `3.00 BPT ↑`, `+243`), and `Llama-3.x` (`V = 128,256`, `475` toks, `3.04 BPT ↑`, `+249`), vs. Phase-1 Active StrataTok (`V = 1,929`, `724` toks, `1.99 BPT ↑`) and Matched-V Vanilla BPE (`V = 2,048`, `696` toks, `2.07 BPT ↑`, `+28`).
- **Safety & Determinism Gates**: `10,000 / 10,000` round-trip fuzz pass (`457,483` UTF-8 bytes; `1,364` prompt-injection special-token spoof tests, `0` leaks), `16 / 16` adversarial edge cases PASS, `9 / 9` unit/accounting tests PASS, and exact `StrataTokCodec.fromHfJson` reload parity.

---

## 4. Threats to Validity & Limitations

1. **Small Phase-1 Micro-Corpus Saturation (`37 Train / 9 Val / 6 Test`)**: On ~24 KB of organic training text, BPE merges naturally saturate at `1,849` merges (`V ≈ 2,048`). Accordingly, Phase-1 BPT numbers validate *algorithmic mechanics, zero-leakage auditing, and accounting identities* only; they **cannot** support scaling superiority claims at $V \in \{16{,}384,\ 65{,}536,\ 100{,}096\}$, which require Phase-2 training on `10B+` deduplicated tokens.
2. **Synthetic Glitch-Canary Generality**: `ZqxGlitchBannerToken` (`tr-en-glitch`) is an intentionally injected Train-only synthetic canary (`0/0` Val/Test overlap). While it proves our held-out `Val` pruning mechanics deterministically eliminate single-document bursts, real-world web-scrape anomalies (e.g., Reddit usernames, base64 blobs, log UUIDs, SolidGoldMagikarp-like artifacts) exhibit far heavier tails and must be re-audited on uncurated Phase-2 web corpora.
3. **Uncompiled Rust Core (`crates/stratatok-core/`)**: In the `v0.1.0-phase1` release snapshot, `crates/stratatok-core/` has **not** yet been compiled, `cargo test`-verified, or benchmarked. Bit-exact parity between Rust and the TypeScript reference across all `10,016` vectors (`rtl3` and `single`) is a mandatory Phase-2 entry gate (`eval/verify_rust_parity.py`).
4. **Superword Fill-in-the-Middle (FIM) & Partial-Edit Boundary Risk**: Cross-boundary Stage-2 superwords such as `:·list[`, `.append(`, `····return`, and `·don’t` reduce sequence length, but can induce **token-boundary healing / prefix-suffix mismatch** when a cursor split falls inside a superword (e.g., FIM split between `:` and ` list[` or mid-edit between `····` and `return`). Blocking cross-newline superwords (`allowCrossNewlineSuperwords = false`) mitigates multi-line boundary fragility, but FIM completion accuracy and partial-line edit robustness must be explicitly measured in Phase-2 code benchmarks (`ast.parse` & FIM Pass@1) against `StrataTok-100k-S1` (Stage-1 only).
5. **English-Only Specialization Trade-off**: Allocating 100% of merge slots to English prose, code, and math maximizes English BPT per embedding parameter, but intentionally degrades compression on non-Latin scripts (CJK, Arabic, Cyrillic), which fall back cleanly to lossless UTF-8 bytes (`2–4` tokens per character).

---

## 5. Reproducibility & Phase-2 Host Handoff

All Phase-1 verification gates reproduce locally with two commands:
```bash
npx --yes tsx --test src/tokenizer/tokenizer.test.ts
npx --yes tsx eval/run_ablation.ts --vocabs 2048,16384,65536,100000 --seed 1337 --fuzz 10000
```

For **Phase 2** on a Rust + GPU host, `scripts/phase2_host_handoff.sh` automates:
1. **Rust Parity Gate**: `cargo test --release`, `maturin develop --release --features python`, and `eval/verify_rust_parity.py` across all `10,016` strings for both `rtl3` and `single` modes (`0` token-ID mismatches required).
2. **Cryptographic Archival**: Exports deterministic `tokenizer.json` artifacts and records `SHA-256` digests in `artifacts/phase2_handoff/`.
3. **Production Scaling Sweep ($V \in \{16{,}384,\ 65{,}536,\ 100{,}096\}$)**: Trains matched-corpus `StrataTok` and `VanillaBPE` artifacts on `10B+` deduplicated English/Code/Math shards under identical SHA-256 + MinHash LSH split gating.
4. **Iso-FLOP Small-Model Validation (`experiments/iso_flop.md`)**: Runs controlled ~150M (`d=768, L=16, 6.0×10^{19}` FLOPs) and ~340M (`d=1024, L=24, 1.8×10^{20}` FLOPs) decoder-only Transformers, evaluating tokenizer-invariant **Validation BPB**, carry-stratified 4–6 digit arithmetic accuracy, Python/JSON `ast.parse` + FIM validity, and net wall-clock `bytes/sec` decode throughput against matched `VanillaBPE-100k` and unmatched `o200k_base`.
