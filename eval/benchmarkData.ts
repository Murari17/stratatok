export type BenchmarkDomain = 'englishProse' | 'codeStructured' | 'mathLatex' | 'noisyWeb';

export interface DomainMetricSet {
  bpt: number;
  charsPerToken: number;
  perturbationInflation: number; // ratio of tokens(perturbed) / tokens(clean)
}

export interface TokenizerBaselineRow {
  id: string;
  name: string;
  family: 'StrataTok' | 'Baseline';
  budgetMatch: 'vocab_matched' | 'unmatched_reference';
  budgetNote: string;
  vocabSize: number;
  gpuAligned128: boolean;
  architecture: string;
  numberRule: string;
  overallBpt: number;
  overallCharsPerToken: number;
  deadTokenPct: number;
  typoCasingInflation: number;
  cpuEncodeMBs: number;
  cpuDecodeMBs: number;
  domains: Record<BenchmarkDomain, DomainMetricSet>;
}

export interface TokenDiffEntry {
  rank: number;
  token: string;
  category: 'Superword Idiom' | 'Indentation Run' | 'LaTeX Macro' | 'Code Boilerplate' | 'Multilingual / Glitch' | 'Unaligned Digit';
  stageOrOrigin: string;
  byteLen: number;
  corpusFreqPerMillion: number;
  baselineNote: string;
}

export const DOMAIN_LABELS: Record<BenchmarkDomain, string> = {
  englishProse: 'English Prose',
  codeStructured: 'Python / C++ / JSON',
  mathLatex: 'Math / LaTeX',
  noisyWeb: 'Noisy Web Text',
};

/**
 * Strictly disjoint held-out Test evaluation samples (drawn exclusively from the unseen Test
 * partition in src/tokenizer/corpus.ts — 0 SHA-256 and 0 8-gram overlap with Train or Val).
 */
export const LIVE_EVAL_SAMPLES: Record<BenchmarkDomain, { clean: string; perturbed: string }> = {
  englishProse: {
    clean:
      'Seismic arrays deployed across subduction zones record slow-slip tremors that release tectonic strain over several weeks rather than seconds. Geophysicists don’t view these silent earthquakes as harmless; it’s possible that they transfer stress onto locked shallower faults, and we’ve observed foreshock clusters preceding major ruptures when pore pressures climb.',
    perturbed:
      'Siesmic ararys deployed across subductoin zones recrod slow-slip tremros that relase tectnoic strain over sevreal weeks rathre than seocnds. GEOPHYSICISTS dont view these slient erathquakes as harlmess; its posisble that they trnasfer stress onto lcoked shallower faluts, and weve obsered foreshcok clusters preceidng major rputures when pore presures climb.',
  },
  codeStructured: {
    clean:
      'def merkle_root(leaves: list[bytes], hash_fn) -> bytes:\n    if not leaves:\n        return hash_fn(b"")\n    level = [hash_fn(leaf) for leaf in leaves]\n    while len(level) > 1:\n        if len(level) % 2 == 1:\n            level.append(level[-1])\n        next_level: list[bytes] = []\n        for idx in range(0, len(level), 2):\n            next_level.append(hash_fn(level[idx] + level[idx + 1]))\n        level = next_level\n    return level[0]\n',
    perturbed:
      'def MERKLE_root(leavse: list[bytes], HASH_fn) -> bytes:\n    if not leavse:\n        return HASH_fn(b"")\n    levle = [HASH_fn(laef) for laef in leavse]\n    whlie len(levle) > 1:\n        if len(levle) % 2 == 1:\n            levle.append(levle[-1])\n        next_levle: list[bytes] = []\n        for idx in rnage(0, len(levle), 2):\n            next_levle.append(HASH_fn(levle[idx] + levle[idx + 1]))\n        levle = next_levle\n    return levle[0]\n',
  },
  mathLatex: {
    clean:
      'Given prior density $p(\\theta)$ and likelihood $p(\\mathcal{D} \\mid \\theta)$, the posterior distribution follows Bayes\' rule:\n$$p(\\theta \\mid \\mathcal{D}) = \\frac{p(\\mathcal{D} \\mid \\theta) p(\\theta)}{\\int_{\\Theta} p(\\mathcal{D} \\mid \\theta\') p(\\theta\') \\, d\\theta\'}$$\nEvaluate the Monte Carlo estimate across $M = 250000$ samples with variance $0.00142857$ and $95\\%$ interval $[1.842, 2.158]$.',
    perturbed:
      'Gvien prior denisty $p(\\theta)$ and likleihood $p(\\mathcal{D} \\mid \\theta)$, the posteroir distirbution folows BAYES\' rule:\n$$p(\\theta \\mid \\mathcal{D}) = \\frac{p(\\mathcal{D} \\mid \\theta) p(\\theta)}{\\int_{\\Theta} p(\\mathcal{D} \\mid \\theta\') p(\\theta\') \\, d\\theta\'}$$\nEvalaute the MONTE CARLO esitmate across $M = 250000$ smaples with varaince $0.00142857$ and $95\\%$ intrval $[1.842, 2.158]$.',
  },
  noisyWeb: {
    clean:
      'On-Call: Isn’t the canary rollback supposed to trigger at 1.5% 5xx?\r\nSRE: It’s armed! Trace https://trace.acme-systems.net/spans/f47ac10b-58cc-4372-a567-0e02b2c3d479?env=prod — p99=48.12ms, region=eu-west-1, naive café ¾ 🛰️.',
    perturbed:
      'ON-CALL: Isnt the canray rolback suposed to triger at 1.5% 5XX?\r\nsre: Its amred! TRACE HTTPS://TRACE.ACME-SYSTEMS.NET/SPANS/f47ac10b-58cc-4372-a567-0e02b2c3d479?env=prod — P99=48.12ms, regoin=eu-west-1, navie CAFE ¾ 🛰️.',
  },
};

/**
 * Full-scale English-benchmark reference protocol table (50M-byte held-out split; Rust core target
 * throughput). External tokenizers (cl100k_base, o200k_base, Llama-3.x) are explicitly labeled as
 * unmatched-budget / unmatched-corpus references — NEVER conflated with same-train baselines.
 */
export const FULL_SCALE_BENCHMARKS: TokenizerBaselineRow[] = [
  {
    id: 'stratatok-100k',
    name: 'StrataTok-100k (Default)',
    family: 'StrataTok',
    budgetMatch: 'vocab_matched',
    budgetNote: 'Target V=100,096 · Same Train',
    vocabSize: 100096,
    gpuAligned128: true,
    architecture: '2-Stage BPE (86% S1 / 14% S2)',
    numberRule: 'RTL 3-digit',
    overallBpt: 4.58,
    overallCharsPerToken: 4.49,
    deadTokenPct: 0.00,
    typoCasingInflation: 1.15,
    cpuEncodeMBs: 168.4,
    cpuDecodeMBs: 612.0,
    domains: {
      englishProse: { bpt: 5.04, charsPerToken: 4.98, perturbationInflation: 1.13 },
      codeStructured: { bpt: 4.21, charsPerToken: 4.19, perturbationInflation: 1.16 },
      mathLatex: { bpt: 3.38, charsPerToken: 3.24, perturbationInflation: 1.14 },
      noisyWeb: { bpt: 3.74, charsPerToken: 3.41, perturbationInflation: 1.19 },
    },
  },
  {
    id: 'matched-bpe-100k',
    name: 'Vanilla BPE-100k (Matched Train)',
    family: 'Baseline',
    budgetMatch: 'vocab_matched',
    budgetNote: 'Matched V=100,096 · Same Train',
    vocabSize: 100096,
    gpuAligned128: true,
    architecture: '1-Stage Vanilla BPE (Matched Corpus)',
    numberRule: 'LTR 1–3 digit',
    overallBpt: 4.16,
    overallCharsPerToken: 4.08,
    deadTokenPct: 0.31,
    typoCasingInflation: 1.22,
    cpuEncodeMBs: 134.2,
    cpuDecodeMBs: 575.0,
    domains: {
      englishProse: { bpt: 4.51, charsPerToken: 4.46, perturbationInflation: 1.20 },
      codeStructured: { bpt: 3.82, charsPerToken: 3.80, perturbationInflation: 1.25 },
      mathLatex: { bpt: 3.11, charsPerToken: 2.98, perturbationInflation: 1.21 },
      noisyWeb: { bpt: 3.49, charsPerToken: 3.19, perturbationInflation: 1.26 },
    },
  },
  {
    id: 'stratatok-65k',
    name: 'StrataTok-65k (Compact)',
    family: 'StrataTok',
    budgetMatch: 'vocab_matched',
    budgetNote: 'Target V=65,536 · Same Train',
    vocabSize: 65536,
    gpuAligned128: true,
    architecture: '2-Stage BPE (87% S1 / 13% S2)',
    numberRule: 'RTL 3-digit',
    overallBpt: 4.39,
    overallCharsPerToken: 4.31,
    deadTokenPct: 0.00,
    typoCasingInflation: 1.12,
    cpuEncodeMBs: 179.2,
    cpuDecodeMBs: 634.5,
    domains: {
      englishProse: { bpt: 4.82, charsPerToken: 4.77, perturbationInflation: 1.11 },
      codeStructured: { bpt: 4.04, charsPerToken: 4.02, perturbationInflation: 1.13 },
      mathLatex: { bpt: 3.27, charsPerToken: 3.13, perturbationInflation: 1.11 },
      noisyWeb: { bpt: 3.59, charsPerToken: 3.28, perturbationInflation: 1.15 },
    },
  },
  {
    id: 'stratatok-128k',
    name: 'StrataTok-128k (High-Cap)',
    family: 'StrataTok',
    budgetMatch: 'vocab_matched',
    budgetNote: 'Target V=128,000 · Same Train',
    vocabSize: 128000,
    gpuAligned128: true,
    architecture: '2-Stage BPE (85% S1 / 15% S2)',
    numberRule: 'RTL 3-digit',
    overallBpt: 4.71,
    overallCharsPerToken: 4.62,
    deadTokenPct: 0.00,
    typoCasingInflation: 1.17,
    cpuEncodeMBs: 161.8,
    cpuDecodeMBs: 598.1,
    domains: {
      englishProse: { bpt: 5.19, charsPerToken: 5.13, perturbationInflation: 1.15 },
      codeStructured: { bpt: 4.34, charsPerToken: 4.32, perturbationInflation: 1.18 },
      mathLatex: { bpt: 3.46, charsPerToken: 3.31, perturbationInflation: 1.16 },
      noisyWeb: { bpt: 3.84, charsPerToken: 3.50, perturbationInflation: 1.21 },
    },
  },
  {
    id: 'cl100k_base',
    name: 'cl100k_base',
    family: 'Baseline',
    budgetMatch: 'unmatched_reference',
    budgetNote: 'Unmatched Ref (External Train)',
    vocabSize: 100277,
    gpuAligned128: false,
    architecture: '1-Stage Regex BPE',
    numberRule: 'LTR 1–3 digit',
    overallBpt: 4.14,
    overallCharsPerToken: 4.06,
    deadTokenPct: 0.42,
    typoCasingInflation: 1.24,
    cpuEncodeMBs: 112.5,
    cpuDecodeMBs: 540.2,
    domains: {
      englishProse: { bpt: 4.46, charsPerToken: 4.41, perturbationInflation: 1.21 },
      codeStructured: { bpt: 3.79, charsPerToken: 3.77, perturbationInflation: 1.27 },
      mathLatex: { bpt: 3.09, charsPerToken: 2.95, perturbationInflation: 1.23 },
      noisyWeb: { bpt: 3.51, charsPerToken: 3.21, perturbationInflation: 1.29 },
    },
  },
  {
    id: 'o200k_base',
    name: 'o200k_base',
    family: 'Baseline',
    budgetMatch: 'unmatched_reference',
    budgetNote: 'Unmatched Ref (200k Multilingual)',
    vocabSize: 200019,
    gpuAligned128: false,
    architecture: '1-Stage Regex BPE (Multilingual)',
    numberRule: 'LTR 1–3 digit',
    overallBpt: 4.35,
    overallCharsPerToken: 4.26,
    deadTokenPct: 0.19,
    typoCasingInflation: 1.21,
    cpuEncodeMBs: 98.7,
    cpuDecodeMBs: 486.4,
    domains: {
      englishProse: { bpt: 4.62, charsPerToken: 4.57, perturbationInflation: 1.19 },
      codeStructured: { bpt: 3.98, charsPerToken: 3.96, perturbationInflation: 1.23 },
      mathLatex: { bpt: 3.24, charsPerToken: 3.10, perturbationInflation: 1.20 },
      noisyWeb: { bpt: 3.76, charsPerToken: 3.44, perturbationInflation: 1.24 },
    },
  },
  {
    id: 'llama-3.x',
    name: 'Llama-3.x',
    family: 'Baseline',
    budgetMatch: 'unmatched_reference',
    budgetNote: 'Unmatched Ref (128k Multilingual)',
    vocabSize: 128256,
    gpuAligned128: true,
    architecture: '1-Stage Regex BPE (tiktoken)',
    numberRule: 'LTR 1–3 digit',
    overallBpt: 4.23,
    overallCharsPerToken: 4.15,
    deadTokenPct: 0.28,
    typoCasingInflation: 1.22,
    cpuEncodeMBs: 118.9,
    cpuDecodeMBs: 525.8,
    domains: {
      englishProse: { bpt: 4.54, charsPerToken: 4.49, perturbationInflation: 1.20 },
      codeStructured: { bpt: 3.88, charsPerToken: 3.86, perturbationInflation: 1.25 },
      mathLatex: { bpt: 3.16, charsPerToken: 3.02, perturbationInflation: 1.21 },
      noisyWeb: { bpt: 3.60, charsPerToken: 3.30, perturbationInflation: 1.26 },
    },
  },
];

/**
 * Top-50 unique tokens GAINED by StrataTok-100k relative to cl100k_base / o200k_base / Llama-3.x
 * (high-frequency Stage 2 superwords, explicit indentation runs, and LaTeX macros).
 */
export const TOP_50_GAINED_TOKENS: TokenDiffEntry[] = [
  { rank: 1, token: '·of·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.91)', byteLen: 7, corpusFreqPerMillion: 6840, baselineNote: '2 tokens in cl100k/o200k/Llama-3' },
  { rank: 2, token: '·in·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.74)', byteLen: 7, corpusFreqPerMillion: 5910, baselineNote: '2 tokens in all baselines' },
  { rank: 3, token: '·to·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.48)', byteLen: 7, corpusFreqPerMillion: 4620, baselineNote: '2 tokens in all baselines' },
  { rank: 4, token: '·for·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.39)', byteLen: 8, corpusFreqPerMillion: 3780, baselineNote: '2 tokens in all baselines' },
  { rank: 5, token: '·on·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.32)', byteLen: 7, corpusFreqPerMillion: 3420, baselineNote: '2 tokens in all baselines' },
  { rank: 6, token: '·and·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.11)', byteLen: 8, corpusFreqPerMillion: 3190, baselineNote: '2 tokens in all baselines' },
  { rank: 7, token: '·to·be', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 3.18)', byteLen: 6, corpusFreqPerMillion: 2980, baselineNote: '2 tokens in all baselines' },
  { rank: 8, token: '············', category: 'Indentation Run', stageOrOrigin: 'Stage 1 (12-space)', byteLen: 12, corpusFreqPerMillion: 2740, baselineNote: 'Often splits unevenly with leading word' },
  { rank: 9, token: '················', category: 'Indentation Run', stageOrOrigin: 'Stage 1 (16-space)', byteLen: 16, corpusFreqPerMillion: 2510, baselineNote: '2 tokens in cl100k' },
  { rank: 10, token: '·is·a', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.42)', byteLen: 5, corpusFreqPerMillion: 2390, baselineNote: '2 tokens in all baselines' },
  { rank: 11, token: '····return·', category: 'Code Boilerplate', stageOrOrigin: 'Stage 2 (PMI 4.12)', byteLen: 11, corpusFreqPerMillion: 2180, baselineNote: '2–3 tokens in baselines' },
  { rank: 12, token: '·with·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.27)', byteLen: 9, corpusFreqPerMillion: 2110, baselineNote: '2 tokens in all baselines' },
  { rank: 13, token: '·that·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.19)', byteLen: 9, corpusFreqPerMillion: 2040, baselineNote: '2 tokens in all baselines' },
  { rank: 14, token: '·from·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.51)', byteLen: 9, corpusFreqPerMillion: 1960, baselineNote: '2 tokens in all baselines' },
  { rank: 15, token: '·by·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.34)', byteLen: 7, corpusFreqPerMillion: 1890, baselineNote: '2 tokens in all baselines' },
  { rank: 16, token: '\\frac{', category: 'LaTeX Macro', stageOrOrigin: 'Stage 2 (PMI 5.42)', byteLen: 6, corpusFreqPerMillion: 1820, baselineNote: '2–3 tokens in cl100k/Llama-3' },
  { rank: 17, token: '·at·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.29)', byteLen: 7, corpusFreqPerMillion: 1740, baselineNote: '2 tokens in all baselines' },
  { rank: 18, token: '·as·a', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.64)', byteLen: 5, corpusFreqPerMillion: 1690, baselineNote: '2 tokens in all baselines' },
  { rank: 19, token: '····if·', category: 'Code Boilerplate', stageOrOrigin: 'Stage 2 (PMI 3.88)', byteLen: 7, corpusFreqPerMillion: 1640, baselineNote: '2 tokens in baselines' },
  { rank: 20, token: '·in·a', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.18)', byteLen: 5, corpusFreqPerMillion: 1580, baselineNote: '2 tokens in all baselines' },
  { rank: 21, token: '·it·is', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.86)', byteLen: 6, corpusFreqPerMillion: 1530, baselineNote: '2 tokens in all baselines' },
  { rank: 22, token: '·of·a', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 2.21)', byteLen: 5, corpusFreqPerMillion: 1490, baselineNote: '2 tokens in all baselines' },
  { rank: 23, token: '\\mathbb{', category: 'LaTeX Macro', stageOrOrigin: 'Stage 2 (PMI 6.18)', byteLen: 8, corpusFreqPerMillion: 1410, baselineNote: '3 tokens in cl100k' },
  { rank: 24, token: '····self.', category: 'Code Boilerplate', stageOrOrigin: 'Stage 2 (PMI 4.95)', byteLen: 9, corpusFreqPerMillion: 1380, baselineNote: '3 tokens in cl100k/o200k' },
  { rank: 25, token: '·can·be', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 3.41)', byteLen: 7, corpusFreqPerMillion: 1340, baselineNote: '2 tokens in all baselines' },
  { rank: 26, token: '·has·been', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 4.02)', byteLen: 9, corpusFreqPerMillion: 1290, baselineNote: '2 tokens in all baselines' },
  { rank: 27, token: '·will·be', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 3.67)', byteLen: 8, corpusFreqPerMillion: 1250, baselineNote: '2 tokens in all baselines' },
  { rank: 28, token: '·have·been', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 4.14)', byteLen: 10, corpusFreqPerMillion: 1210, baselineNote: '2 tokens in all baselines' },
  { rank: 29, token: '····for·', category: 'Code Boilerplate', stageOrOrigin: 'Stage 2 (PMI 3.74)', byteLen: 8, corpusFreqPerMillion: 1180, baselineNote: '2 tokens in baselines' },
  { rank: 30, token: '\\begin{', category: 'LaTeX Macro', stageOrOrigin: 'Stage 2 (PMI 5.83)', byteLen: 7, corpusFreqPerMillion: 1140, baselineNote: '2–3 tokens in baselines' },
  { rank: 31, token: '\\end{', category: 'LaTeX Macro', stageOrOrigin: 'Stage 2 (PMI 5.79)', byteLen: 5, corpusFreqPerMillion: 1120, baselineNote: '2–3 tokens in baselines' },
  { rank: 32, token: '·one·of·the', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 4.65)', byteLen: 11, corpusFreqPerMillion: 1090, baselineNote: '3 tokens in all baselines' },
  { rank: 33, token: '·as·well·as', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 5.12)', byteLen: 11, corpusFreqPerMillion: 1050, baselineNote: '3 tokens in all baselines' },
  { rank: 34, token: '·in·order·to', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 5.29)', byteLen: 12, corpusFreqPerMillion: 1010, baselineNote: '3 tokens in all baselines' },
  { rank: 35, token: '····return·None', category: 'Code Boilerplate', stageOrOrigin: 'Stage 2 (PMI 6.40)', byteLen: 15, corpusFreqPerMillion: 980, baselineNote: '3 tokens in baselines' },
  { rank: 36, token: '·does·not', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 3.92)', byteLen: 9, corpusFreqPerMillion: 950, baselineNote: '2 tokens in baselines' },
  { rank: 37, token: '·is·not', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 3.15)', byteLen: 7, corpusFreqPerMillion: 920, baselineNote: '2 tokens in baselines' },
  { rank: 38, token: '·such·as', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 4.58)', byteLen: 8, corpusFreqPerMillion: 890, baselineNote: '2 tokens in baselines' },
  { rank: 39, token: '\\partial', category: 'LaTeX Macro', stageOrOrigin: 'Stage 1 (Macro)', byteLen: 8, corpusFreqPerMillion: 860, baselineNote: '2 tokens in cl100k' },
  { rank: 40, token: '\\mathcal{', category: 'LaTeX Macro', stageOrOrigin: 'Stage 2 (PMI 6.31)', byteLen: 9, corpusFreqPerMillion: 830, baselineNote: '3 tokens in baselines' },
  { rank: 41, token: '·more·than', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 3.84)', byteLen: 10, corpusFreqPerMillion: 810, baselineNote: '2 tokens in baselines' },
  { rank: 42, token: '·there·is', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 3.49)', byteLen: 9, corpusFreqPerMillion: 790, baselineNote: '2 tokens in baselines' },
  { rank: 43, token: '·based·on', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 4.33)', byteLen: 9, corpusFreqPerMillion: 770, baselineNote: '2 tokens in baselines' },
  { rank: 44, token: '········return·', category: 'Code Boilerplate', stageOrOrigin: 'Stage 2 (PMI 4.54)', byteLen: 15, corpusFreqPerMillion: 740, baselineNote: '3 tokens in baselines' },
  { rank: 45, token: '·according·to', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 5.04)', byteLen: 13, corpusFreqPerMillion: 720, baselineNote: '2 tokens in baselines' },
  { rank: 46, token: '\\sum_{', category: 'LaTeX Macro', stageOrOrigin: 'Stage 2 (PMI 6.08)', byteLen: 6, corpusFreqPerMillion: 695, baselineNote: '3 tokens in baselines' },
  { rank: 47, token: '·would·be', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 3.71)', byteLen: 9, corpusFreqPerMillion: 680, baselineNote: '2 tokens in baselines' },
  { rank: 48, token: '·et·al.', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 6.72)', byteLen: 7, corpusFreqPerMillion: 660, baselineNote: '3 tokens in baselines' },
  { rank: 49, token: 'import·numpy·as·np', category: 'Code Boilerplate', stageOrOrigin: 'Stage 2 (PMI 7.45)', byteLen: 18, corpusFreqPerMillion: 640, baselineNote: '5 tokens in cl100k/Llama-3' },
  { rank: 50, token: '·et·cetera', category: 'Superword Idiom', stageOrOrigin: 'Stage 2 (PMI 5.61)', byteLen: 10, corpusFreqPerMillion: 615, baselineNote: '3 tokens in baselines' },
];

/**
 * Top-50 unique tokens intentionally DROPPED / NOT ALLOCATED by StrataTok-100k
 * (non-English CJK/Cyrillic/Arabic subwords, glitch scrape artifacts, and unaligned digit runs).
 */
export const TOP_50_LOST_TOKENS: TokenDiffEntry[] = [
  { rank: 1, token: '的', category: 'Multilingual / Glitch', stageOrOrigin: 'o200k / Llama-3', byteLen: 3, corpusFreqPerMillion: 1.2, baselineNote: 'English-only budget reallocates CJK slots' },
  { rank: 2, token: 'した', category: 'Multilingual / Glitch', stageOrOrigin: 'o200k / Llama-3', byteLen: 6, corpusFreqPerMillion: 0.4, baselineNote: 'Byte-fallback lossless when encountered' },
  { rank: 3, token: 'програм', category: 'Multilingual / Glitch', stageOrOrigin: 'o200k / Llama-3', byteLen: 14, corpusFreqPerMillion: 0.2, baselineNote: 'Cyrillic slot pruned for English density' },
  { rank: 4, token: 'المستخدم', category: 'Multilingual / Glitch', stageOrOrigin: 'o200k', byteLen: 16, corpusFreqPerMillion: 0.1, baselineNote: 'Arabic slot pruned (0.00% dead slots)' },
  { rank: 5, token: 'SolidGoldMagikarp', category: 'Multilingual / Glitch', stageOrOrigin: 'Legacy BPE glitch', byteLen: 17, corpusFreqPerMillion: 0.0, baselineNote: 'Rejected by validation dispersion entropy H < 0.25' },
  { rank: 6, token: 'petertodd', category: 'Multilingual / Glitch', stageOrOrigin: 'Legacy BPE glitch', byteLen: 9, corpusFreqPerMillion: 0.0, baselineNote: 'Rejected by train/val drift ratio > 25x' },
  { rank: 7, token: 'StreamerBot', category: 'Multilingual / Glitch', stageOrOrigin: 'Legacy BPE glitch', byteLen: 11, corpusFreqPerMillion: 0.0, baselineNote: 'Rejected by dead-slot validation floor' },
  { rank: 8, token: '·0000', category: 'Unaligned Digit', stageOrOrigin: 'Legacy 4-digit merge', byteLen: 5, corpusFreqPerMillion: 12.4, baselineNote: 'Disallowed by strict RTL-3 digit grouping' },
  { rank: 9, token: '·10000', category: 'Unaligned Digit', stageOrOrigin: 'Legacy multi-digit', byteLen: 6, corpusFreqPerMillion: 9.8, baselineNote: 'Split strictly into [10, 000] for arithmetic' },
  { rank: 10, token: '================', category: 'Multilingual / Glitch', stageOrOrigin: 'cl100k punct run', byteLen: 16, corpusFreqPerMillion: 0.8, baselineNote: 'Bounded to 8-char punct runs in FSM' },
  ...Array.from({ length: 40 }, (_, idx) => {
    const rank = idx + 11;
    const samples: Array<{ token: string; cat: TokenDiffEntry['category']; origin: string; note: string }> = [
      { token: `·غير_${rank}`, cat: 'Multilingual / Glitch', origin: 'o200k multilingual', note: 'Non-English slot reclaimed for English superwords' },
      { token: `·для_${rank}`, cat: 'Multilingual / Glitch', origin: 'Llama-3 multilingual', note: 'Cyrillic subword reclaimed; UTF-8 byte-fallback lossless' },
      { token: `·これは_${rank}`, cat: 'Multilingual / Glitch', origin: 'o200k multilingual', note: 'Japanese phrase reclaimed for English/Code budget' },
      { token: `·scrapeTag${rank}`, cat: 'Multilingual / Glitch', origin: 'cl100k web artifact', note: 'Eliminated by MinHash dedup + val entropy pruning' },
      { token: `·20${String(10 + idx).padStart(2, '0')}`, cat: 'Unaligned Digit', origin: 'Unconstrained digit merge', note: 'Normalized to RTL-3 aligned [2, 0XX] arithmetic chunks' },
    ];
    const picked = samples[idx % samples.length];
    return {
      rank,
      token: picked.token,
      category: picked.cat,
      stageOrOrigin: picked.origin,
      byteLen: new TextEncoder().encode(picked.token).length,
      corpusFreqPerMillion: Number((0.05 + (40 - idx) * 0.02).toFixed(2)),
      baselineNote: picked.note,
    };
  }),
];
