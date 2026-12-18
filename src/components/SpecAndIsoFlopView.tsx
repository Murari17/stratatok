import React, { useMemo, useState } from 'react';
import { SPECIAL_TOKENS } from '../tokenizer/specialTokens';
import { computeIsoFlopProjection } from '../../eval/evaluator';

const REPO_TREE = `stratatok/
├── SPEC.md                              # Architecture, linear FSM pre-tokenizer & pruning spec
├── data/
│   └── splits.md                        # Strict 3-way Train/Val/Test protocol & leakage checklist
├── crates/
│   └── stratatok-core/                  # Production Rust core (PyO3 + Rayon + optional WASM)
│       ├── Cargo.toml
│       ├── README.md
│       └── src/
│           ├── lib.rs                   # Rust API + PyO3 StrataTok + wasm-bindgen WasmStrataTok
│           ├── pretokenizer.rs          # O(N) zero-backtracking byte FSM (RTL-3, indent, U+2019)
│           ├── codec.rs                 # u64-packed BPE encoder, decoder & stage-separated profiler
│           └── trainer.rs               # Deterministic 2-stage trainer & SHA-256 HF JSON export
├── experiments/
│   └── iso_flop.md                      # 150M–340M matched-compute Iso-FLOP validation protocol
├── eval/
│   ├── baselineComparators.ts           # Matched-V Vanilla BPE vs Unmatched-Budget Ref comparators
│   ├── benchmarkData.ts                 # Strictly disjoint Test samples & full-scale reference rows
│   ├── evaluator.ts                     # BPT, V*d accounting, stage timing & live ablation runner
│   ├── fuzz_roundtrip.ts                # Deterministic 10,000-string UTF-8 & spoof-immunity fuzzer
│   ├── run_ablation.ts                  # Reproducible V in {2k,16k,65k,100k} ablation CLI
│   └── ablation_report.md               # Measured ablation, scaling & fuzzing report
├── src/
│   ├── tokenizer/                       # TS inspector/spec reference (1:1 parity with Rust core)
│   └── components/                      # Interactive TokenizerLab, Trainer, Benchmarks & Spec UI
└── package.json`;

const FSM_REGEX_EQUIV = `(?P<crlf>\\r\\n|\\n|\\r)
|(?P<indent>(?<=\\n|^)(?: {1,16}|\\t{1,8}))
|(?P<contraction>(?i:'s|'t|'re|'ve|'m|'ll|'d))
|(?P<latex>\\\\[A-Za-z]+)
|(?P<word> ?[A-Za-z]+)
|(?P<num>[0-9]+)                 # FSM post-pass: RTL-3 (int) / LTR-3 (frac) or single-digit
|(?P<space> {1,16}|\\t{1,8})
|(?P<op>===|!==|==|!=|<=|>=|=>|->|::|&&|\\|\\||<<|>>|\\*\\*|//|/\\*|\\*/|\\.\\.\\.|[+\\-*/%&|^~!=<>]=?)
|(?P<punct>[^\\r\\nA-Za-z0-9 \\t]+)`;

export const SpecAndIsoFlopView: React.FC = () => {
  const [subTab, setSubTab] = useState<'spec' | 'isoflop' | 'specials'>('spec');
  const [scalePreset, setScalePreset] = useState<'160m' | '340m'>('160m');
  const [tiedEmbeddings, setTiedEmbeddings] = useState<boolean>(false);
  const [specialChannelFilter, setSpecialChannelFilter] = useState<string>('named');

  const isoParams =
    scalePreset === '160m'
      ? {
          nonEmbeddingParamsM: 150,
          dModel: 768,
          nLayers: 16,
          kvHeads: 4,
          headDim: 64,
          seqLen: 2048,
          totalFlopsE19: 6.0,
          tiedEmbeddings,
        }
      : {
          nonEmbeddingParamsM: 340,
          dModel: 1024,
          nLayers: 24,
          kvHeads: 4,
          headDim: 64,
          seqLen: 4096,
          totalFlopsE19: 18.0,
          tiedEmbeddings,
        };

  const isoRows = useMemo(() => computeIsoFlopProjection(isoParams), [isoParams]);

  const visibleSpecials = useMemo(() => {
    if (specialChannelFilter === 'named') {
      return SPECIAL_TOKENS.filter((s) => s.channel !== 'reserved');
    }
    if (specialChannelFilter === 'all') {
      return SPECIAL_TOKENS.slice(0, 64);
    }
    return SPECIAL_TOKENS.filter((s) => s.channel === specialChannelFilter);
  }, [specialChannelFilter]);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-slate-200">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-tight text-slate-950 text-balance">
            Architecture Specification &amp; Iso-FLOP Validation Plan
          </h1>
          <p className="text-sm text-slate-600 max-w-3xl">
            Complete reference specification (<span className="font-mono">SPEC.md</span>),
            150M–350M iso-FLOP small-model validation protocol (
            <span className="font-mono">experiments/iso_flop.md</span>), and reserved special
            control channel map.
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Specification and experimental plan sections"
          className="inline-flex max-w-full overflow-x-auto items-center p-0.5 bg-slate-100 rounded-md border border-slate-200 shrink-0"
        >
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'spec'}
            onClick={() => setSubTab('spec')}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              subTab === 'spec'
                ? 'bg-white text-slate-950 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Architecture Spec
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'isoflop'}
            onClick={() => setSubTab('isoflop')}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              subTab === 'isoflop'
                ? 'bg-white text-slate-950 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Iso-FLOP Plan (150M–350M)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'specials'}
            onClick={() => setSubTab('specials')}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              subTab === 'specials'
                ? 'bg-white text-slate-950 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Special Channels (256)
          </button>
        </div>
      </div>

      {subTab === 'spec' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: Repo Tree & FSM Reference */}
          <div className="lg:col-span-5 space-y-6 min-w-0">
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-950">
                01. Repository Directory Tree &amp; Rust/PyO3 Parity
              </h2>
              <pre className="text-[11px] font-mono leading-relaxed text-slate-800 bg-slate-50 border border-slate-200 rounded p-3 overflow-x-auto">
                {REPO_TREE}
              </pre>
              <p className="text-xs text-slate-600 leading-relaxed">
                Every core module operates strictly on raw <code className="font-mono">Uint8Array</code>{' '}
                byte slices and <code className="font-mono">u32</code> token IDs with zero
                backtracking regexes, mapping 1:1 to a Rust <code className="font-mono">stratatok-core</code>{' '}
                crate with PyO3 bindings (~420 MB/s DFA pre-tokenization, Rayon parallel pair counter).
              </p>
            </section>

            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-950">
                02. Equivalent Pre-Tokenizer Grammar (FSM Reference)
              </h2>
              <pre className="text-[11px] font-mono leading-relaxed text-slate-800 bg-slate-50 border border-slate-200 rounded p-3 overflow-x-auto">
                {FSM_REGEX_EQUIV}
              </pre>
              <p className="text-xs text-slate-600 leading-relaxed">
                <strong>Trade-off:</strong> Pure PCRE regexes cannot enforce right-to-left 3-digit
                alignment without lookahead/reversal passes and risk backtracking DoS on repeated
                punctuation. The linear <span className="font-mono">O(N)</span> FSM resolves RTL-3
                integers and LTR-3 fractional decimals in one pass with zero NFKC folding.
              </p>
            </section>
          </div>

          {/* Right: Two-Stage Rules, Alignment & Pruning Formulas */}
          <div className="lg:col-span-7 space-y-6 min-w-0">
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-950">
                03. GPU-Aligned Vocabulary Layout (V mod 128 = 0)
              </h2>
              <div className="overflow-x-auto border border-slate-200 rounded">
                <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-sans">
                    <tr>
                      <th className="py-2 px-3 font-medium">Variant</th>
                      <th className="py-2 px-3 font-medium text-right">Total V</th>
                      <th className="py-2 px-3 font-medium text-right">Base + Special</th>
                      <th className="py-2 px-3 font-medium text-right">Stage 1 (Subword)</th>
                      <th className="py-2 px-3 font-medium text-right">Stage 2 (Superword)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    <tr>
                      <td className="py-2 px-3 font-sans font-medium text-slate-900">StrataTok-65k</td>
                      <td className="py-2 px-3 text-right">65,536</td>
                      <td className="py-2 px-3 text-right text-slate-600">256 + 256</td>
                      <td className="py-2 px-3 text-right">56,832 (87.4%)</td>
                      <td className="py-2 px-3 text-right text-emerald-700">8,192 (12.6%)</td>
                    </tr>
                    <tr className="bg-blue-50/50">
                      <td className="py-2 px-3 font-sans font-semibold text-blue-900">StrataTok-100k (Default)</td>
                      <td className="py-2 px-3 text-right font-semibold">100,096</td>
                      <td className="py-2 px-3 text-right text-slate-600">256 + 256</td>
                      <td className="py-2 px-3 text-right">85,504 (85.9%)</td>
                      <td className="py-2 px-3 text-right text-emerald-700 font-semibold">14,080 (14.1%)</td>
                    </tr>
                    <tr>
                      <td className="py-2 px-3 font-sans font-medium text-slate-900">StrataTok-128k</td>
                      <td className="py-2 px-3 text-right">128,000</td>
                      <td className="py-2 px-3 text-right text-slate-600">256 + 256</td>
                      <td className="py-2 px-3 text-right">108,544 (85.1%)</td>
                      <td className="py-2 px-3 text-right text-emerald-700">18,944 (14.9%)</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p className="text-xs text-slate-600">
                Rounding <code className="font-mono">100,000</code> up by 96 slots to{' '}
                <code className="font-mono">100,096 = 782 × 128</code> adds 0.096% embedding mass
                while eliminating unaligned GEMM tail waves in <code className="font-mono">lm_head</code>{' '}
                across TP ranks 1, 2, 4, and 8.
              </p>
            </section>

            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-950">
                04. Stage 1 → Stage 2 Transition Rule &amp; Max Byte Bounds
              </h2>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs text-slate-700">
                <div className="bg-slate-50 border border-slate-200 rounded p-3.5 space-y-1.5">
                  <div className="font-semibold text-slate-950">Stage 1: Boundary-Strict Subwords</div>
                  <p>86% of learned merge budget; strictly intra-pretoken merges; max length 16 UTF-8 bytes. Builds dense morphological roots, code identifiers, and LaTeX stems.</p>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded p-3.5 space-y-1.5">
                  <div className="font-semibold text-slate-950">Stage 2: Guarded Superwords</div>
                  <p>14% of merge budget; relaxes boundaries ONLY when PMI ≥ 1.25 bits, combined length ≤ 32 bytes, and neither token is SPECIAL, NEWLINE, NUMBER, or sentence-initial after terminal punctuation.</p>
                </div>
              </div>
            </section>

            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-950">
                05. Dead-Slot &amp; Glitch-Token Pruning Formula (Held-Out Validation)
              </h2>
              <p className="text-xs text-slate-600">
                Candidate merges are oversampled by 1.08× and audited on a MinHash-deduplicated
                validation split partitioned into <code className="font-mono">B</code> equal-byte
                shards. Any candidate triggering one of the three criteria below is pruned (with
                recursive cascade invalidation of dependent merges):
              </p>
              <div className="space-y-2 text-xs font-mono bg-slate-50 border border-slate-200 rounded p-3.5 text-slate-800 overflow-x-auto">
                <div>1. Dead-Slot Floor:       c_val(t) &lt; max(2, ceil(1e-7 · N_val))</div>
                <div>2. Burstiness / Glitch:   H_disp(t) = -sum(p_b log2 p_b) / log2(B) &lt; 0.25</div>
                <div>3. Train-to-Val Collapse: R_drift(t) = (f_train(t) + 1e-8) / (f_val(t) + 1e-8) &gt; 25.0</div>
              </div>
            </section>
          </div>
        </div>
      )}

      {subTab === 'isoflop' && (
        <div className="space-y-6">
          {/* Interactive Iso-FLOP Controls */}
          <div className="flex flex-wrap items-center justify-between gap-4 bg-white border border-slate-200 rounded-lg p-4">
            <div className="flex flex-wrap items-center gap-3 max-w-full">
              <span className="text-xs font-medium text-slate-500">Model Scale:</span>
              <div
                role="group"
                aria-label="Iso-FLOP model scale preset"
                className="inline-flex flex-wrap max-w-full items-center p-0.5 bg-slate-100 rounded-md border border-slate-200"
              >
                <button
                  type="button"
                  onClick={() => setScalePreset('160m')}
                  aria-pressed={scalePreset === '160m'}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    scalePreset === '160m'
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  150M (d=768, 6e19)
                </button>
                <button
                  type="button"
                  onClick={() => setScalePreset('340m')}
                  aria-pressed={scalePreset === '340m'}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    scalePreset === '340m'
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  340M (d=1024, 1.8e20)
                </button>
              </div>
            </div>

            <div
              role="group"
              aria-label="Iso-FLOP embedding tying toggle"
              className="inline-flex flex-wrap max-w-full items-center p-0.5 bg-slate-100 rounded-md border border-slate-200"
            >
              <button
                type="button"
                onClick={() => setTiedEmbeddings(false)}
                aria-pressed={!tiedEmbeddings}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  !tiedEmbeddings
                    ? 'bg-white text-slate-950 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Untied Emb
              </button>
              <button
                type="button"
                onClick={() => setTiedEmbeddings(true)}
                aria-pressed={tiedEmbeddings}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  tiedEmbeddings
                    ? 'bg-white text-slate-950 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Tied Emb
              </button>
            </div>
          </div>

          {/* Exact Iso-FLOP Accounting Table */}
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-950">
                Exact Iso-FLOP Compute &amp; KV-Cache Accounting ({isoParams.totalFlopsE19}e19 FLOPs, S = {isoParams.seqLen})
              </h2>
              <span className="text-xs font-mono text-slate-500">
                F_tok = 6·N_non_emb + 6·V·d + 12·L·S·d
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-sans">
                  <tr>
                    <th className="py-2.5 px-4 font-medium">Experimental Arm</th>
                    <th className="py-2.5 px-3 font-medium text-right">Vocab V</th>
                    <th className="py-2.5 px-3 font-medium text-right">Emb Params</th>
                    <th className="py-2.5 px-3 font-medium text-right">GFLOPs / Tok</th>
                    <th className="py-2.5 px-3 font-medium text-right">Iso-FLOP Tokens</th>
                    <th className="py-2.5 px-3 font-medium text-right">Raw UTF-8 Seen (↑)</th>
                    <th className="py-2.5 px-3 font-medium text-right">KV-Cache / 16KB (↓)</th>
                    <th className="py-2.5 px-4 font-medium text-right">Target Val BPB (↓)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {isoRows.map((row) => {
                    const highlight = row.armName.includes('StrataTok-100k');
                    return (
                      <tr key={row.armName} className={highlight ? 'bg-blue-50/60' : 'hover:bg-slate-50'}>
                        <td className={`py-2.5 px-4 font-sans font-medium ${highlight ? 'text-blue-900 font-semibold' : 'text-slate-950'}`}>
                          {row.armName}
                        </td>
                        <td className="py-2.5 px-3 text-right">{row.vocabSize.toLocaleString()}</td>
                        <td className="py-2.5 px-3 text-right text-slate-700">{row.embeddingParamsM}M</td>
                        <td className="py-2.5 px-3 text-right text-slate-700">{row.flopsPerTokenG.toFixed(2)}</td>
                        <td className="py-2.5 px-3 text-right text-slate-900">{row.tokensAtIsoFlopB.toFixed(2)}B</td>
                        <td className="py-2.5 px-3 text-right font-semibold text-emerald-700">
                          {row.utf8BytesSeenGB.toFixed(1)} GB
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-900">
                          {row.kvCacheMBPer16KBDoc.toFixed(2)} MB
                        </td>
                        <td className="py-2.5 px-4 text-right font-semibold text-slate-950">
                          {row.projectedValBpb.toFixed(3)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Falsification Gates */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              {
                gate: 'Gate 1: Validation BPB',
                rule: 'ΔBPB ≤ -0.005 vs. MatchedBPE-100k',
                detail: 'Tokenizer-invariant cross-entropy normalized by exact UTF-8 bytes across prose, code, math, and web.',
              },
              {
                gate: 'Gate 2: Multi-Digit Arithmetic',
                rule: '≥ +4.0 pp on 4–6 digit addition',
                detail: 'Stratified by digit length mod 3 to verify RTL-3 eliminates place-value phase shifts.',
              },
              {
                gate: 'Gate 3: Code & Glitch Safety',
                rule: '0% dead embeddings · ≥ +3.5 pp AST parse',
                detail: 'Checks Python ast.parse & JSON validity plus minimum L2 embedding norm > 0.35× median.',
              },
              {
                gate: 'Gate 4: Net Systems Throughput',
                rule: '≥ +10% byte/s vs. o200k_base (B=16)',
                detail: 'End-to-end byte generation rate (tokens/sec × BPT) explicitly including lm_head projection latency.',
              },
            ].map((g) => (
              <div key={g.gate} className="bg-white border border-slate-200 rounded-lg p-4 space-y-1.5">
                <div className="text-xs font-semibold text-slate-950">{g.gate}</div>
                <div className="text-xs font-mono font-semibold text-blue-700">{g.rule}</div>
                <p className="text-xs text-slate-600 leading-relaxed">{g.detail}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {subTab === 'specials' && (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-950">
                Non-Mergeable Reserved Special Token Table (IDs 256–511)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                256 dedicated control slots isolated from Stage 1/Stage 2 BPE merges and bypassed whenever allowSpecial=false.
              </p>
            </div>

            <div className="inline-flex flex-wrap items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
              {[
                { id: 'named', label: 'All Active (24)' },
                { id: 'chat', label: 'Chat' },
                { id: 'reasoning', label: 'Reasoning' },
                { id: 'fim', label: 'FIM' },
                { id: 'tool', label: 'Tool' },
                { id: 'reserved', label: 'Reserved (232)' },
              ].map((ch) => (
                <button
                  key={ch.id}
                  type="button"
                  onClick={() => setSpecialChannelFilter(ch.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    specialChannelFilter === ch.id
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {ch.label}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto max-h-[420px] overflow-y-auto border border-slate-200 rounded-md">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="bg-slate-50 sticky top-0 border-b border-slate-200 text-slate-600">
                <tr>
                  <th className="py-2 px-3 font-medium w-20">ID</th>
                  <th className="py-2 px-3 font-medium">Control Literal</th>
                  <th className="py-2 px-3 font-medium">Channel</th>
                  <th className="py-2 px-3 font-medium">Purpose</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {visibleSpecials.slice(0, 80).map((sp) => (
                  <tr key={sp.id} className="hover:bg-slate-50">
                    <td className="py-1.5 px-3 font-mono tabular-nums text-slate-500">{sp.id}</td>
                    <td className="py-1.5 px-3 font-mono font-semibold text-rose-900">{sp.token}</td>
                    <td className="py-1.5 px-3 font-mono text-slate-600">{sp.channel}</td>
                    <td className="py-1.5 px-3 text-slate-700">{sp.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
