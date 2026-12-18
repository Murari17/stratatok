# StrataTok Strict Disjoint Split Protocol & Leakage Audit (`data/splits.md`)

## 1. Purpose & Non-Negotiable Integrity Policy
Peer-reviewed tokenizer evaluations are invalidated whenever test fixtures, regression probes, or exact/near-duplicate documents appear in the BPE training or validation-pruning splits. StrataTok enforces **strict three-way split isolation**:

| Split | Role | Permitted Readers | Prohibited Content |
| :--- | :--- | :--- | :--- |
| **`Train`** | Stage 1 subword & Stage 2 superword merge learning | `trainer.ts` / `stratatok-core` trainer | Any `Val` or `Test` doc hash; any 8-word n-gram from `Test`; any synthetic fixture seeds (`buildStructuralSeedSpans` removed) |
| **`Val` (Pruning)** | Held-out dead-slot (`c_val < min`), shard dispersion entropy (`H_disp < tau`), and train/val drift pruning | `trainer.ts` pruning pass ONLY | Any `Train` or `Test` doc hash; any synthetic `structuralValProbe`; any glitch-artifact documents |
| **`Test` (Eval)** | Held-out BPT, Chars/Tok, dead-token %, typo/casing inflation, and arithmetic/version/UUID probes | `eval/evaluator.ts`, `eval/run_ablation.ts` | NEVER read during training or validation pruning |

## 2. Document-Level SHA-256 Deduplication & Cross-Split Leakage Gate
Every corpus ingestion pass executes `prepareDisjointSplits(rawDocs, weights, seed)` followed by `auditSplitLeakage(prepared)`:
1. **Exact Deduplication (SHA-256):** Every document is hashed with FIPS 180-4 SHA-256 (`sha256Hex(doc.text)`). Duplicate hashes are dropped prior to splitting.
2. **Near-Duplicate Filtering (3-word Shingle Jaccard ≥ 0.80):** Near-identical documents (e.g., punctuation-edited clones) are removed before split assignment.
3. **Explicit Split Isolation:** Every document carries an explicit immutable `split: 'train' | 'val' | 'test'` assignment (or deterministic hash-bucket assignment by `sha256(doc.text) % 100` for external JSONL corpora: `0..79` → Train, `80..89` → Val, `90..99` → Test).
4. **Hard Cross-Split Leakage Verification (`auditSplitLeakage`):**
   - `sharedSha256TrainVal === 0`
   - `sharedSha256TrainTest === 0`
   - `sharedSha256ValTest === 0`
   - `sharedEightGramsWithTest === 0` (no 8-word contiguous substring from `Test` appears anywhere in `Train` or `Val`)
   - `forbiddenFixtureHitsInTrainOrVal === 0` (verifies zero hardcoded regression strings such as `123456789012345678901234567890`, `def encode(items: list[int])`, or `SolidGoldMagikarp` exist in `Train` or `Val`).
   - `glitchCanaryHitsInVal === 0` and `glitchCanaryHitsInTest === 0` (verifies the synthetic Train-only glitch canary never touches `Val` or `Test`).

## 3. Target Domain Mix Weights
All three splits preserve domain tags matching the target English pretraining mixture:
- **English Prose (`englishProse`)**: **65%** — science, history, macroeconomics, medicine, architecture, essays, literature (naturally mixing standard ASCII `'` and typographic curly U+2019 `’` apostrophes).
- **Code & Structured (`codeStructured`)**: **20%** — Python, Rust, C++, JSON, YAML, SQL/config modules with authentic 2/4/8/12/16-space indentation.
- **Math & LaTeX (`mathLatex`)**: **10%** — calculus, linear algebra, probability, information theory, and organic multi-digit tables/equations.
- **Conversational & Noisy Web (`conversationalEdge`)**: **5%** — technical Q&A, ops logs, URLs, mixed CRLF/LF, and non-ASCII Unicode/emojis.

## 4. Leakage Audit Checklist for `src/tokenizer/corpus.ts` & `src/tokenizer/trainer.ts`
| # | Audit Item | Prior Prototype Issue | Resolution Status |
| :---: | :--- | :--- | :--- |
| 1 | Synthetic fixture seeding in Stage 1 | `buildStructuralSeedSpans()` injected `encode`, `list`, `don’t`, and `123..890` triples directly into Stage 1 | **REMOVED** — Stage 1 learns strictly from organic `Train` documents |
| 2 | Synthetic probe in validation pruning | `structuralValProbe` injected exact regression lines into `valJoined` | **REMOVED** — pruning evaluates strictly on held-out `Val` documents |
| 3 | Train-into-Val cross-contamination | `allCleanDocs` mixed `trainDocs` into `evalValidationStats()` | **REMOVED** — `evalValidationStats()` reads `prepared.valDocs` exclusively |
| 4 | Hardcoded `don’t` enumeration docs | `en-23`, `en-24`, `en-25`, `edge-04` explicitly listed all test contractions verbatim | **REMOVED** — replaced with independent natural prose using organic curly & ASCII apostrophes |
| 5 | Hardcoded `def encode(...)` fixture | `code-07` & `code-09` mirrored the `def encode(items: list[int])` regression fixture | **REMOVED** — replaced with independent Python/Rust/JSON/YAML modules |
| 6 | Hardcoded 30-digit test vector | `math-05` & `math-06` embedded `123456789012345678901234567890` and `123 456 ... 890` | **REMOVED** — replaced with organic scientific constants, census/financial numbers, and LaTeX proofs |
| 7 | `LIVE_EVAL_SAMPLES` overlap with `Train` | `en-01`, `code-06`, `math-02`, `math-04`, `edge-03` duplicated lines in `eval/benchmarkData.ts` | **FIXED** — `LIVE_EVAL_SAMPLES` now draws strictly from the disjoint `Test` split (`getHeldOutTestDocuments()`) |
| 8 | Train-only synthetic glitch canary | `tr-en-glitch` (`ZqxGlitchBannerToken`) is a **synthetic** single-doc canary strictly isolated in `Train` (`0` hits in `Val` and `Test`) | **VERIFIED** — programmatically enforced by `auditSplitLeakage()` (`glitchCanaryHitsInVal === 0 && glitchCanaryHitsInTest === 0`) |

## 4b. Synthetic Glitch-Canary Origin & Transparency (`ZqxGlitchBannerToken`)
- **What it is**: Document `tr-en-glitch` in `src/tokenizer/corpus.ts` is a **synthetic single-document scrape-burst canary** containing `ZqxGlitchBannerToken` repeated 9× in one `Train` document. It is **not** a natural English word.
- **Why it exists in Phase 1**: On a 37-document organic micro-corpus, naturally occurring SolidGoldMagikarp-style crawl anomalies are rare. Injecting one deterministic Train-only burst canary provides a reproducible unit test proving that Vanilla BPE (`1` surviving merge) and Pruning-OFF StrataTok (`2` surviving merges) admit single-document scrape bursts into the vocabulary, whereas StrataTok's held-out `Val` pruner eliminates `100%` of them (`0` surviving).
- **Zero-Overlap Proof**: `auditSplitLeakage()` asserts `glitchCanaryHitsInVal === 0` and `glitchCanaryHitsInTest === 0` on every build, unit test (`src/tokenizer/tokenizer.test.ts`), and CLI ablation run (`eval/run_ablation.ts`). Natural web-scrape glitch pruning must still be independently audited during **Phase 2** on uncurated multi-billion-token corpora.

## 5. Phase 1 vs. Phase 2 Corpus Scope
- **Phase 1 (Built-In Mechanics & Leakage-Free Harness)**: `37 Train / 9 Val / 6 Test` unique documents (`~24 KB` Train, saturates at `1,849` organic merges). Used exclusively to verify FSM invariants, Stage 1/2 mechanics, synthetic glitch-canary pruning, canonical `BPT (↑)` accounting, and `10,000`-string round-trip/spoof immunity.
- **Phase 2 (Production Scaling Sweep, `V ∈ {16,384, 65,536, 100,096}`)**: Feed `10B+` tokens of external deduplicated JSONL shards (e.g., FineWeb-Edu English + The Stack v2 Python/C++/Rust/JSON + Proof-Pile-2 + OpenWebMath) into `crates/stratatok-core` (after host compilation & `eval/verify_rust_parity.py`) via `--train`, `--val`, and `--test` flags using identical SHA-256 + MinHash LSH (128 permutations, Jaccard ≥ 0.80) split gating.

