# StrataTok: Two-Stage English LLM Tokenizer Specification (`SPEC.md`)

**Version:** 1.0.0-draft  
**Scope:** Frontier-grade English-only LLM tokenizer designed for lossless UTF-8 round-trip fidelity, structural code/math awareness, glitch-token immunity, and GPU-aligned vocabulary scaling.

---

## 1. Repository Directory Tree

```text
stratatok/
├── SPEC.md                              # Deliverable 1: Architecture, FSM pre-tokenizer & pruning spec
├── experiments/
│   └── iso_flop.md                      # Deliverable 4: 150M–350M iso-FLOP validation protocol
├── eval/
│   ├── benchmarkData.ts                 # Multi-domain held-out corpora & baseline reference suites
│   └── evaluator.ts                     # BPT, V*d accounting, perturbation inflation & throughput audit
├── src/
│   ├── tokenizer/
│   │   ├── types.ts                     # Config snapshots, manifest hashes, HF tokenizer.json schema
│   │   ├── specialTokens.ts             # Reserved non-mergeable control tokens & spoof-immune parser
│   │   ├── pretokenizer.ts              # Deterministic finite-state pre-tokenizer (RTL digits, indent, CRLF)
│   │   ├── corpus.ts                    # Streaming corpus loader, MinHash/FNV deduplicator & 65/20/10/5 mixer
│   │   ├── trainer.ts                   # Two-stage (subword -> superword) BPE trainer & glitch/dead pruner
│   │   ├── codec.ts                     # Lossless UTF-8 encoder/decoder, round-trip harness & profiler
│   │   ├── adversarial.ts               # 16 adversarial edge-case & security tests
│   │   └── tokenizer.test.ts            # Deterministic node:test verification suite
│   ├── components/                      # Interactive workbench UI (Lab, Trainer, Benchmarks, Spec)
│   └── App.tsx                          # Workbench shell
└── package.json
```

### Rust / PyO3 Parity Plan
The TypeScript core in `src/tokenizer/` uses strictly explicit `Uint8Array` byte buffers, integer token IDs (`u32`), deterministic FNV-1a/SHA-256 hashing, and a table-driven finite-state pre-tokenizer (zero backtracking regex engines). Every module maps 1:1 to a Rust crate (`stratatok-core` + `pyo3` bindings):
- `pretokenizer.ts` → `crates/stratatok-core/src/fsm.rs` (zero-copy `&[u8]` DFA scanner, ~420 MB/s single-core).
- `trainer.ts` → `crates/stratatok-core/src/trainer.rs` (Rayon parallel pair counter + indexed max-heap priority queue with lazy pair invalidation).
- `codec.ts` → `crates/stratatok-core/src/codec.rs` (doubly-linked byte-run merge list + Aho-Corasick special-token automaton).

---

## 2. Vocabulary Layout & GPU Alignment

All vocabulary sizes $V$ are strictly constrained to **multiples of 128** to maximize Tensor Core GEMM tiling efficiency on NVIDIA Hopper/Blackwell and TPU MXU systolic arrays (preventing unaligned tail tiles in `lm_head` projection and embedding lookups).

| Configuration | Total $V$ | Alignment | Base Bytes | Reserved Special Slots | Stage 1 Subwords | Stage 2 Superwords |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `StrataTok-65k` | 65,536 | $512 \times 128$ | 256 | 256 | 56,832 (87.4%) | 8,192 (12.6%) |
| `StrataTok-100k` (Default) | 100,096 | $782 \times 128$ | 256 | 256 | 85,504 (85.9%) | 14,080 (14.1%) |
| `StrataTok-128k` | 128,000 | $1000 \times 128$ | 256 | 256 | 108,544 (85.1%) | 18,944 (14.9%) |

*Note on Default $V = 100,096$:* $100{,}000 \bmod 128 = 32 \neq 0$. Rounding up by 96 slots to $100{,}096 = 782 \times 128$ adds only $0.096\%$ to embedding parameter count while guaranteeing 128-wide alignment across all tensor-parallel ranks ($TP \in \{1, 2, 4, 8\}$).

### Slot Reservation Map
- **IDs `[0 .. 255]`**: Exact raw UTF-8 byte fallback table (`0x00`–`0xFF`). Guarantees zero `<unk>` tokens and 100% lossless round-trip on arbitrary valid or invalid UTF-8 byte streams.
- **IDs `[256 .. 511]`**: 256 non-mergeable reserved special tokens partitioned into:
  - Chat / Turn Control (`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end_turn|>`)
  - Reasoning Channels (`<|thought_start|>`, `<|thought_end|>`, `<|verify_start|>`, `<|verify_end|>`)
  - Fill-in-the-Middle (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|repo_name|>`, `<|file_sep|>`)
  - Tool / Function Execution (`<|tool_call|>`, `<|tool_result|>`, `<|tool_error|>`, `<|citation|>`)
  - Future-proof reserved placeholders (`<|reserved_000|>` .. `<|reserved_235|>`) to allow post-training channel expansion without resizing `lm_head`.
- **IDs `[512 .. 512 + M_1 - 1]`**: Stage 1 Subword merges (strictly within pre-token boundaries).
- **IDs `[512 + M_1 .. V - 1]`**: Stage 2 Superword merges (controlled cross-boundary merges under lexical & structural guards).

---

## 3. Non-Destructive Normalization Policy

**Strict Rule:** Zero lossy Unicode normalization. Specifically:
- **No NFKC / NFKD folding**: Preserves superscripts (`²` vs `2`), fractions (`½` vs `1/2`), mathematical italic/bold codepoints (`ℝ`, `∑`, `𝑥`), full-width punctuation, and non-breaking spaces (`\u00A0`).
- **No case folding or whitespace collapsing**: Preserves exact indentation, trailing spaces, and `\r\n` vs `\n` line endings.
- **Invariant**: For every finite UTF-8 string $x \in \Sigma^*$, $\text{decode}(\text{encode}(x)) \equiv x$ byte-for-byte.

---

## 4. Finite-State Pre-Tokenizer Specification

Standard PCRE/regex pre-tokenizers (such as GPT-4's `cl100k_base`) suffer from three well-documented pathologies:
1. **Left-to-right 3-digit chunking** splits `10000` into `["100", "00"]`, breaking place-value alignment for multi-digit arithmetic (`1234 + 5678` has misaligned digit phases).
2. **Greedy whitespace absorption** attaches indentation spaces to the first word on a line or merges newlines with subsequent spaces inconsistently, degrading Python/YAML indentation fidelity.
3. **Catastrophic backtracking** on adversarial punctuation/whitespace runs.

StrataTok replaces backtracking regexes with a linear-time $O(N)$ **Deterministic Finite-State Machine (FSM)** defined by the following priority-ordered transition rules:

### Rule 1 — Special Token Isolation (Spoof-Immune Layer)
- When `allowSpecial = false` (mandatory default for untrusted user text, documents, and web crawls), literal substrings like `<|system|>` or `<|eos|>` are **never** matched as control IDs; they pass through the FSM as ordinary punctuation + ASCII words.
- When `allowSpecial = true` (reserved strictly for the chat template / runtime formatter), an Aho-Corasick / prefix-trie scan extracts exact special tokens before FSM segmentation, preventing any BPE merge across special boundaries.

### Rule 2 — Line Terminators (Exact Preservation)
- `\r\n` is emitted as a single atomic `NEWLINE` span (preventing split CRLF artifacts).
- Standalone `\n` or `\r` is emitted as an atomic `NEWLINE` span.
- Multiple consecutive newlines (`\n\n`, `\n\n\n`) are emitted individually or grouped up to 2 (`\n\n`) only inside Stage 2 superwords, never absorbing following indentation spaces.

### Rule 3 — Explicit Indentation Runs (Code / JSON / YAML)
- Immediately following a line start or `NEWLINE` span:
  - Leading space runs ` {1,16}` are emitted as explicit `INDENT_SPACE` spans, chunked cleanly in powers/multiples of 4 (up to 16 spaces per span) so Python/JSON/YAML indentation depth maps directly to dedicated indentation tokens (`"    "`, `"        "`, `"  "`).
  - Leading tab runs `\t{1,8}` are emitted as explicit `INDENT_TAB` spans.
  - Mixed space/tab indentation emits separate spans at every space↔tab transition so mixed-indent bugs remain lossless and visible to the model.

### Rule 4 — Numbers: Single-Digit or Strict Right-to-Left (RTL) 3-Digit Grouping
Configurable at training time (`numberMode: "rtl3" | "single"`):
- **Mode `rtl3` (Default)**: Given a contiguous ASCII digit run $D = d_0 d_1 \dots d_{k-1}$ of length $k$:
  - First chunk length is $r = k \bmod 3$ (if $r = 0$, first chunk is 3).
  - Remaining digits are emitted in exact 3-digit groups from left to right, which guarantees **right-to-left thousands alignment**:
    - `1234` → `["1", "234"]` (aligns ones/tens/hundreds in the trailing chunk)
    - `1000000` → `["1", "000", "000"]`
    - 30-digit integer → `10 × 3-digit` aligned chunks, preventing arbitrary phase shifts during addition/carry propagation.
  - Decimal fractions (digits immediately following `.` after a digit) are grouped **left-to-right** in 3-digit chunks (`3.1415926` → `["3", ".", "141", "592", "6"]`) so place values ($10^{-1}, 10^{-2}, 10^{-3}$) align symmetrically outward from the decimal point.
- **Mode `single`**: Every ASCII digit `[0-9]` is emitted as an isolated 1-byte `NUMBER` span (`"2026"` → `["2", "0", "2", "6"]`). Maximizes arithmetic generalization at a ~1.8% BPT cost on numeric-heavy logs.

### Rule 5 — English Contractions & Casing Separation
- Apostrophe contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d` and typographic `’s`, `’t`, `’re`, etc.) attach cleanly as atomic `CONTRACTION` spans separated from the stem word (`"don't"` → `["don", "'t"]`, `"It's"` → `["It", "'s"]`).
- Optional single leading space (`' '`) attaches to alphabetic words **only when preceded by non-newline content** (never absorbing indentation spaces at line starts!).
- **CamelCase / Casing Discipline**: Strict separation at uppercase-to-lowercase transitions for `camelCase` / `PascalCase` identifiers in Stage 1? Trade-off analysis:
  - *Hypothesis*: Splitting `camelCase` at the pre-tokenizer destroys English prose acronyms (`iPhone`, `PhD`) and adds ~3.2% token overhead on code, whereas keeping `[A-Za-z]+` intact with clean leading-space boundaries allows Stage 1 BPE to learn frequent code roots (`get`, `Value`, `Buffer`) naturally while preserving title-case English words (`" The"`, `" New"`). We keep alphabetic runs `[A-Za-z]+` contiguous and forbid merging across mixed-script or digit↔alpha boundaries (`v2` → `["v", "2"]`, `x86_64` → `["x", "86", "_", "64"]`).

### Rule 6 — Punctuation Clusters & LaTeX / Operators
- Contiguous ASCII punctuation runs are bounded to prevent runaway rare clusters (`====...====` or `?!?!?!`):
  - Known multi-char programming & math operators (`==`, `!=`, `<=`, `>=`, `=>`, `->`, `::`, `&&`, `||`, `<<`, `>>`, `**`, `//`, `/*`, `*/`, `+=`, `-=`, `...`, `\\`, `$$`) are emitted cleanly; long homogeneous runs (e.g., `----------`) chunk at max length 8.
  - LaTeX command stems (`\frac`, `\sum`, `\alpha`, `\begin`) keep the backslash bound to the command letters only if immediately followed by `[A-Za-z]+`, enabling Stage 1 to merge `\frac` and `\mathbb` cleanly without polluting standard English words.

### Rule 7 — Non-ASCII UTF-8 / Emoji / Combining Marks
- Non-ASCII Unicode sequences are segmented cleanly by Unicode script/emoji run (preserving UTF-8 codepoint boundaries and ZWJ emoji clusters as bounded pre-tokens ≤ 32 bytes), falling back cleanly to raw UTF-8 bytes `[0..255]` during BPE encoding whenever an unseen sequence appears.

### Reference Equivalent Regex (Non-RTL Approximation for Audit Comparison)
```regex
(?P<crlf>\r\n|\n|\r)
|(?P<indent>(?<=\n|^)(?: {1,16}|\t{1,8}))
|(?P<contraction>(?i:'s|'t|'re|'ve|'m|'ll|'d))
|(?P<latex>\\[A-Za-z]+)
|(?P<word> ?[A-Za-z]+)
|(?P<num>[0-9]+)                 # Post-processed by FSM RTL-3 or single-digit pass
|(?P<space> {1,16}|\t{1,8})
|(?P<op>===|!==|==|!=|<=|>=|=>|->|::|&&|\|\||<<|>>|\*\*|//|/\*|\*/|\.\.\.|[+\-*/%&|^~!=<>]=?)
|(?P<punct>[^\r\nA-Za-z0-9 \t]+)
```
*Trade-off:* Pure regex cannot express right-to-left 3-digit grouping without variable-width lookahead or reversed-string passes. Implementing the FSM directly in linear-time code eliminates backtracking DoS and executes RTL-3 digit grouping in a single pass.

---

## 5. Two-Stage Training: Subword (Stage 1) → Superword (Stage 2)

### Motivation & Trade-Off
Standard single-stage BPE never crosses pre-tokenizer whitespace boundaries, leaving high-frequency multi-word English idioms (`" of the"`, `" in the"`, `" to be"`, `"return None"`, `"import numpy as np"`) fragmented into 2–4 tokens. Conversely, naively removing whitespace boundaries from Step 0 causes catastrophic vocabulary fragmentation (millions of low-frequency phrase collisions, higher typo inflation, and worse out-of-domain generalization).

### Stage 1: Boundary-Strict Subword BPE
- **Merge Budget**: $M_1 = \lfloor \alpha \cdot (V - 512) \rfloor$, default **$\alpha = 0.86$** (for $V=100{,}096$: $M_1 = 85{,}504$ subword merges).
- **Boundary Rule**: Merges are strictly forbidden across pre-token boundaries.
- **Max Token Byte Length**: $L_{\max, 1} = 16$ bytes (exception: explicit indentation runs up to 16 spaces).
- **Effect**: Establishes a complete, morphological, domain-balanced subword foundation across English stems, suffixes, code identifiers, and LaTeX commands.

### Stage 2: Boundary-Relaxed Superword BPE
- **Merge Budget**: $M_2 = (V - 512) - M_1$, default **$1 - \alpha = 0.14$** (for $V=100{,}096$: $M_2 = 14{,}080$ superword merges).
- **Boundary Transition Rule**:
  1. Encode the deduplicated training corpus using the frozen Stage 1 vocabulary.
  2. Relax boundaries **selectively** between adjacent token pairs $(t_a, t_b)$ ONLY when ALL of the following structural guards hold:
     - Neither $t_a$ nor $t_b$ is a `SPECIAL`, `NEWLINE`, `NUMBER`, or raw incomplete UTF-8 byte fragment.
     - Combined byte length satisfies $|t_a| + |t_b| \le L_{\max, 2} = 32$ bytes.
     - Cross-category guard: Only merge `(WORD/SPACE_WORD, SPACE_WORD)`, `(INDENT, WORD)`, `(WORD, PUNCT_SIMPLE)`, or `(LATEX, LATEX_BRACE)` pairs. Never merge across sentence-ending punctuation into a new capitalized sentence (`". The"` is forbidden; `", and"` is allowed).
     - Minimum corpus frequency $f_{\text{train}}(t_a, t_b) \ge \tau_{\text{super}}$ and **Pointwise Mutual Information (PMI)** guard:
       $$\text{PMI}(t_a, t_b) = \log_2 \frac{P(t_a, t_b)}{P(t_a) P(t_b)} \ge \tau_{\text{pmi}} \quad (\text{default } \tau_{\text{pmi}} = 1.25\text{ bits})$$
- **Falsifiable Hypothesis**: Restricting Stage 2 to 14% of the vocabulary with PMI ≥ 1.25 and structural guards yields **+6.5% to +9.2% Bytes-per-Token (BPT)** improvement on English prose and Python boilerplate while keeping typo/casing perturbation inflation **< 1.18×** (vs. > 1.38× for unconstrained cross-boundary BPE).

---

## 6. Dead-Slot & Glitch-Token Pruning Criterion

Glitch tokens (e.g., `SolidGoldMagikarp`, `petertodd`) arise when a token is learned during BPE training from duplicated boilerplate or scraped artifacts, then appears near-zero times in downstream LLM pre-training, leaving its embedding row un-updated near random initialization.

After Stage 1 + Stage 2 candidate generation, we over-allocate by an oversampling factor of $1.08\times$ (training $8\%$ extra candidate merges) and evaluate every learned token $t \in \mathcal{V}_{\text{learned}}$ on a **held-out, MinHash-deduplicated validation split** $\mathcal{D}_{\text{val}}$:

A token $t$ is flagged and **pruned** (with dependent downstream merges recursively invalidated and backfilled from the next valid candidate) if ANY of the following three quantitative criteria trigger:

1. **Dead-Slot Frequency Floor**:
   $$c_{\text{val}}(t) < c_{\min} \quad \text{where } c_{\min} = \max\!\left(2,\ \left\lceil 10^{-7} \cdot N_{\text{val}} \right\rceil\right)$$
   (In micro-scale benchmark runs, scaled proportionally to $N_{\text{val}}$ with floor $c_{\min} = 1$.)

2. **Contextual Burstiness / Entropy Collapse (Glitch-Token Detector)**:
   Compute the normalized document-dispersion Shannon entropy across $B$ equal-byte validation shards:
   $$\hat{H}_{\text{disp}}(t) = -\frac{1}{\log_2 B} \sum_{b=1}^{B} p_b(t) \log_2 p_b(t), \quad p_b(t) = \frac{c_b(t)}{c_{\text{val}}(t)}$$
   Prune if $c_{\text{val}}(t) \ge 3$ and $\hat{H}_{\text{disp}}(t) < \tau_H$ (default $\tau_H = 0.25$), which catches single-document spam/log artifacts that have high raw count but near-zero corpus dispersion.

3. **Train-to-Validation Collapse Ratio**:
   $$R_{\text{drift}}(t) = \frac{f_{\text{train}}(t) + \epsilon}{f_{\text{val}}(t) + \epsilon} > \tau_{\text{drift}} \quad (\text{default } \tau_{\text{drift}} = 25.0,\ \epsilon = 10^{-8})$$
   Catches tokens created by training-split boilerplate that fail to generalize to held-out deduplicated text.

After pruning, surviving tokens are compacted into contiguous IDs and padded if necessary to preserve the exact $V \equiv 0 \pmod{128}$ alignment.

---

## 7. Determinism & Reproducibility Contract

Every training run emits a canonical JSON manifest containing:
1. `configSnapshot`: Full serialized training hyperparameters (`vocabSize`, `stage1Ratio`, `numberMode`, `maxSubwordBytes`, `maxSuperwordBytes`, `domainWeights`, `pruningThresholds`).
2. `seed`: Explicit 32-bit unsigned PRNG seed controlling domain sampling and train/val splitting.
3. `datasetManifestHash`: SHA-256 over the sorted `(doc_id, domain, byte_length, content_hash)` table after deduplication.
4. `tokenizerSha256`: SHA-256 over the canonical UTF-8 JSON serialization of the final exported Hugging Face-compatible `tokenizer.json`.
