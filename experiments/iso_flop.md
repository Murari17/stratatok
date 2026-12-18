# Iso-FLOP Small-Model Validation Plan (`experiments/iso_flop.md`)

> **Phase-1 vs. Phase-2 Experimental Scope**
> - **Phase 1 (Completed in This Repo — Mechanics & Leakage-Free Harness)**: The built-in `37 Train / 9 Val / 6 Test` organic micro-corpus (`~24 KB` Train) verifies pre-tokenizer invariants, Stage 1/2 mechanics, synthetic glitch-canary pruning (`0` Val/Test overlap), canonical `BPT = utf8_bytes / token_count (↑)` accounting, and `10,000`-string round-trip/spoof immunity (`eval/ablation_report.md`). Phase-1 BPT numbers at `V ≈ 2,048` are **not** used to claim frontier scaling superiority.
> - **Phase 2 (This Document — Production Scaling & Iso-FLOP Pretraining)**: Executed on a Rust + GPU host after verifying `eval/verify_rust_parity.py` (`crates/stratatok-core/` is uncompiled in `v0.1.0-phase1`). Trains `V ∈ {16,384, 65,536, 100,096}` on `10B+` deduplicated English/Code/Math tokens and runs controlled ~150M and ~340M Iso-FLOP pretraining comparisons below.

## 1. Objective & Scientific Hypothesis

Compression ratio (Bytes per Token, `BPT = utf8_bytes / token_count`, higher ↑ = better) alone is an invalid proxy for downstream LLM quality: a larger vocabulary increases `nn.Embedding` and `lm_head` parameter counts ($2 \cdot V \cdot d_{\text{model}}$ untied, or $V \cdot d_{\text{model}}$ tied) and softmax compute per step, which directly steals FLOPs from Transformer backbone layers under a fixed compute budget.

**Primary Phase-2 Validation Experiment (~150M Non-Embedding Transformer, Matched Compute & Identical English Bytes/FLOP Budget):**
We compare three primary arms (plus Stage-1 and scale-sweep ablations) trained from scratch on the **exact same strictly disjoint English/Code/Math pretraining byte stream**:
- **(a) Vanilla Corpus-Matched BPE (`VanillaBPE-100k`)**: Standard single-stage regex BPE trained on the exact same `Train` split at matched $V = 100{,}096$.
- **(b) `o200k_base` (Unmatched-Budget Reference)**: External 200,019-token multilingual baseline (explicitly accounted for its 2× embedding parameter & `lm_head` FLOP tax).
- **(c) `StrataTok-100k` (Proposed Two-Stage)**: Linear FSM pre-tokenizer (RTL-3 digits, explicit space/tab indentation, U+2019/ASCII contractions, anti-NFKC) + Stage 1/2 superwords + held-out `Val` glitch pruning at $V = 100{,}096$.

**Falsifiable Hypotheses ($H_1$):** Under identical total training FLOPs ($C = 6 N_{\text{non-emb}} D + 6 V d D + 12 L S d D$) and identical raw UTF-8 byte exposure on the held-out `Test` corpus, `StrataTok-100k` must achieve:
1. **Lower validation Bits Per Byte (BPB)** by $\ge 0.008$ BPB vs. `VanillaBPE-100k` and $\ge 0.012$ BPB vs. `o200k_base`.
2. **Higher exact-match 4–6 digit arithmetic accuracy** ($\ge +4.0$ pp vs. `VanillaBPE-100k`) due to RTL 3-digit place-value alignment (with a `single`-digit arm run as an explicit ablation).
3. **Higher Python/JSON syntax validity** ($\ge +3.5$ pp AST/JSON parse rate) due to explicit space/tab indentation runs and zero cross-newline superword corruption.
4. **Higher net decode throughput (bytes/sec and tokens/sec)** and **lower KV-cache footprint** ($\ge 7\%$ fewer tokens per 16 KB document) after accounting for `lm_head` softmax projection latency.

---

## 2. Controlled Experimental Arms

Every matched arm uses the **exact same SHA-256 deduplicated `Train` stream** (65% English prose, 20% code/structured, 10% math/LaTeX, 5% conversational/noisy web), identical random seeds, and byte-offset synchronized data ordering:

| Arm | Tokenizer | Budget Class | Vocab Size $V$ | Pre-Tokenizer | Stage 2 Superwords | Role |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| **(a) Control 1** | `VanillaBPE-100k` | **Matched V & Train** | 100,096 | Single-stage `cl100k`-style regex | No | Primary apples-to-apples baseline |
| **(b) Control 2** | `o200k_base` | **Unmatched Ref (200k)** | 200,019 | OpenAI regex (LTR 1–3 digit) | No | Frontier multilingual reference (high $V \cdot d$ tax) |
| **(c) Proposed** | `StrataTok-100k` | **Matched V & Train** | 100,096 | StrataTok FSM (RTL-3 + indent) | Yes (86/14, PMI $\ge 1.25$) | Full two-stage system with `Val` pruning |
| **(d) Ablation S1** | `StrataTok-100k-S1` | **Matched V & Train** | 100,096 | StrataTok FSM (RTL-3 + indent) | No (100% S1) | Isolates FSM pre-tokenizer vs. Stage 2 |
| **(e) Ablation Num** | `StrataTok-100k-1d` | **Matched V & Train** | 100,096 | StrataTok FSM (`single` digit) | Yes (86/14) | Isolates `rtl3` vs. `single` arithmetic trade-off |
| **(f) Scale Sweep** | `StrataTok-65k` / `128k` | **Matched Train** | 65,536 / 128,000 | StrataTok FSM (RTL-3 + indent) | Yes | Sweeps embedding share vs. compression Pareto |

---

## 3. Model Scales & Exact Iso-FLOP Accounting (~150M Primary + 340M Verification)

We use a Llama-style decoder-only Transformer (RoPE, RMSNorm, SwiGLU, GQA 4:1, **untied** input/output embeddings by default, plus a tied-embedding sensitivity check):

### Scale 1 (Primary): ~150M Non-Embedding Parameters (`d = 768`, `L = 16`, `H = 12`, `d_ff = 2048`)
- **Target Compute Budget**: $C_1 = 6.0 \times 10^{19}$ FLOPs at sequence length $S = 2048$.
- **Exact Per-Token FLOP Formula**:
  $$F_{\text{tok}}(N_{\text{non-emb}}, V, d, S) = 6 N_{\text{non-emb}} + 6 (V \cdot d) + 12 L \cdot S \cdot d$$
  *(Accounts for forward + backward `lm_head` GEMM cost $6Vd$ and causal self-attention $12LSd$.)*
- **Exact Parameter Share & Token Budget Shift (Untied Embeddings, $d = 768$)**:
  - **`o200k_base` ($V = 200{,}019$)**: Untied embeddings = **307.2M params** (**67.2%** of total 457.2M model params!). `lm_head` adds `0.92 GFLOPs/tok` -> `2.07 GFLOPs/tok` total -> **29.0B tokens** at $C_1$.
  - **`VanillaBPE-100k` / `StrataTok-100k` ($V = 100{,}096$)**: Untied embeddings = **153.7M params** (**50.6%** of total 303.7M params). `lm_head` adds `0.46 GFLOPs/tok` -> `1.61 GFLOPs/tok` total -> **37.3B tokens (+28.6% more gradient updates under the exact same FLOP cap)**.
  - **`StrataTok-65k` ($V = 65{,}536$)**: Untied embeddings = **100.7M params** (**40.2%** of total params), making 65k a strong candidate whenever $d \le 768$ and embeddings are untied.

### Scale 2 (Confirmation): ~340M Non-Embedding Parameters (`d = 1024`, `L = 24`, `H = 16`, `d_ff = 2816`)
- **Target Compute Budget**: $C_2 = 1.8 \times 10^{20}$ FLOPs ($S = 4096$).
- Both **Iso-FLOP** (equal total GPU compute) and **Iso-Byte** (equal total raw UTF-8 bytes exposed, logging GPU wall-clock hours) checkpoints are evaluated every $10\%$ of training budget.

---

## 4. Required Tracked Metrics (All Tokenizer-Invariant)

### 4.1 Validation Bits Per Byte (BPB)
Cross-entropy per token is non-comparable across different vocabularies. We compute exact corpus-level BPB on the strictly disjoint `Test` splits (English prose, Python/C++/JSON code, Math/LaTeX, Noisy Web):
$$\text{BPB}(\mathcal{D}_{\text{test}}) = \frac{\sum_{i=1}^{|\mathcal{D}_{\text{test}}|} \text{NLL}_{\text{nats}}(x_i)}{B_{\text{UTF8}}(\mathcal{D}_{\text{test}}) \cdot \ln 2}$$

### 4.2 Arithmetic Accuracy (Stratified by Carry & Digit Length)
- **Benchmarks**: 3-digit to 8-digit integer addition, subtraction, multiplication, decimal rounding, and multi-step carry chains (2,000 held-out prompts per digit length; zero-shot & 4-shot).
- **Metric**: Exact-match accuracy stratified by `digit_len mod 3` to detect LTR phase-shift cliffs at 4, 7, and 10 digits vs. RTL-3 stability vs. `single`-digit baseline.

### 4.3 Code & Structured Syntax Validity
- **Benchmarks**: 500 held-out Python function completions (`ast.parse` syntax validity + indentation depth exactness), JSON object completions (`JSON.parse` validity), and YAML manifest completions.
- **Metric**: Syntactic parse validity (%) and functional Pass@1.

### 4.4 Decode Throughput (`tokens/sec` & `bytes/sec`) & KV-Cache Footprint
Measured on fixed-byte prompts (16 KB English doc + 8 KB Python module) at batch sizes $B \in \{1, 16, 64\}$ on identical GPU hardware (BF16, FlashAttention-2, `torch.compile`):
- **Decode `tokens/sec`** (explicitly reflects `lm_head` GEMM cost scaling linearly with $V$ — `StrataTok-100k` decodes faster per step than `o200k_base`).
- **Net Byte Generation Rate (`bytes/sec = tokens/sec × BPT`)** (captures both per-token speed and superword compression).
- **KV-Cache Bytes per 16 KB Document**: $2 \cdot L \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot 2 \cdot (16384 / \text{BPT})$.

---

## 5. Falsification Criteria & Promotion Gates

`StrataTok-100k` is **rejected** for frontier deployment unless all four gates pass cleanly against the matched-budget `VanillaBPE-100k` control and the `o200k_base` reference:
1. **BPB Gate**: $\text{BPB}(\text{StrataTok-100k}) \le \text{BPB}(\text{VanillaBPE-100k}) - 0.005$ across English + Code held-out splits under Iso-FLOP compute.
2. **Arithmetic Gate**: 4–6 digit addition exact-match accuracy beats `VanillaBPE-100k` by $\ge +4.0$ pp without regressing prose BPB.
3. **Code & Glitch-Safety Gate**: Python `ast.parse` validity beats `VanillaBPE-100k` by $\ge +3.5$ pp, and 0% untrained/dead tokens appear in final embedding norm audit ($\min_i \|E_i\|_2 / \text{median}_j \|E_j\|_2 > 0.35$).
4. **Decode Systems Gate**: Net wall-clock decode throughput (`bytes/sec`) at $B = 16$ exceeds `o200k_base` by $\ge 10\%$ after accounting for `lm_head` projection latency.
