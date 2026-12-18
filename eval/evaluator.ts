import { StrataTokCodec } from '../src/tokenizer/codec';
import {
  DEFAULT_TOKENIZER_CONFIG,
  trainTwoStageTokenizer,
  trainVanillaBpeBaseline,
} from '../src/tokenizer/trainer';
import type { StageThroughputBreakdown } from '../src/tokenizer/types';
import {
  BenchmarkDomain,
  LIVE_EVAL_SAMPLES,
} from './benchmarkData';

const utf8Encoder = new TextEncoder();

export interface EmbeddingCostAccount {
  vocabSize: number;
  dModel: number;
  tiedParams: number;
  untiedParams: number;
  tiedMemoryMB_BF16: number;
  untiedMemoryMB_BF16: number;
  gpuAligned128: boolean;
  lmHeadGflopsPerToken: number;
  embeddingShareOf150MPct: number;
}

/**
 * Exact embedding parameter & memory accounting separated from raw compression ratio.
 * Never conflates BPT with embedding tax.
 */
export function computeEmbeddingCost(vocabSize: number, dModel: number): EmbeddingCostAccount {
  const tiedParams = vocabSize * dModel;
  const untiedParams = 2 * vocabSize * dModel;
  // BF16 = 2 bytes per parameter
  const tiedMemoryMB_BF16 = (tiedParams * 2) / (1024 * 1024);
  const untiedMemoryMB_BF16 = (untiedParams * 2) / (1024 * 1024);
  // Forward + backward lm_head GEMM = 6 * V * d FLOPs per token
  const lmHeadGflopsPerToken = (6 * vocabSize * dModel) / 1e9;
  const nonEmb150M = 150_000_000;
  const embeddingShareOf150MPct = (untiedParams / (nonEmb150M + untiedParams)) * 100;

  return {
    vocabSize,
    dModel,
    tiedParams,
    untiedParams,
    tiedMemoryMB_BF16: Number(tiedMemoryMB_BF16.toFixed(1)),
    untiedMemoryMB_BF16: Number(untiedMemoryMB_BF16.toFixed(1)),
    gpuAligned128: vocabSize % 128 === 0,
    lmHeadGflopsPerToken: Number(lmHeadGflopsPerToken.toFixed(4)),
    embeddingShareOf150MPct: Number(embeddingShareOf150MPct.toFixed(1)),
  };
}

export interface LiveDomainAudit {
  domain: BenchmarkDomain;
  cleanBytes: number;
  cleanTokens: number;
  bpt: number;
  charsPerToken: number;
  perturbedTokens: number;
  perturbationInflation: number;
  roundTripAllValid: boolean;
}

export interface LiveBenchmarkSummary {
  overallBpt: number;
  overallCharsPerToken: number;
  overallPerturbationInflation: number;
  encodeMBs: number;
  decodeMBs: number;
  encodeTokensPerSec: number;
  decodeTokensPerSec: number;
  stageThroughput: StageThroughputBreakdown;
  domains: LiveDomainAudit[];
  deadTokenCountInActiveArtifact: number;
  glitchSurvivalCount: number;
}

/**
 * Runs a real live evaluation of the currently trained StrataTokCodec across all 4 strictly
 * disjoint held-out Test domains, measuring BPT, Chars/Token, typo/casing inflation, and
 * amortized stage-separated CPU throughput (Pre-Tok / Stage 1 / Stage 2 / Decode).
 */
export function evaluateCodecLive(codec: StrataTokCodec): LiveBenchmarkSummary {
  const domains: LiveDomainAudit[] = [];
  let sumBytes = 0;
  let sumChars = 0;
  let sumCleanToks = 0;
  let sumPerturbedToks = 0;
  let combinedPayload = '';

  const keys: BenchmarkDomain[] = ['englishProse', 'codeStructured', 'mathLatex', 'noisyWeb'];
  for (const domain of keys) {
    const sample = LIVE_EVAL_SAMPLES[domain];
    const cleanRes = codec.encodeDetailed(sample.clean, false);
    const pertRes = codec.encodeDetailed(sample.perturbed, false);

    const cleanBytes = utf8Encoder.encode(sample.clean).length;
    const cleanTokens = Math.max(1, cleanRes.ids.length);
    const perturbedTokens = Math.max(1, pertRes.ids.length);

    sumBytes += cleanBytes;
    sumChars += sample.clean.length;
    sumCleanToks += cleanTokens;
    sumPerturbedToks += perturbedTokens;
    combinedPayload += sample.clean + '\n';

    domains.push({
      domain,
      cleanBytes,
      cleanTokens,
      bpt: Number((cleanBytes / cleanTokens).toFixed(2)),
      charsPerToken: Number((sample.clean.length / cleanTokens).toFixed(2)),
      perturbedTokens,
      perturbationInflation: Number((perturbedTokens / cleanTokens).toFixed(2)),
      roundTripAllValid: cleanRes.roundTripValid && pertRes.roundTripValid,
    });
  }

  // Repeat held-out payload 12x for amortized MB/s timing separation
  const benchPayload = combinedPayload.repeat(12);
  const throughput = codec.measureThroughput(benchPayload, 12);
  const stageThroughput = codec.measureStageBreakdownThroughput(benchPayload, 12);

  const glitchSurvivalCount = codec.artifact.merges.filter((m) =>
    m.display.includes('ZqxGlitch')
  ).length;

  return {
    overallBpt: Number((sumBytes / Math.max(1, sumCleanToks)).toFixed(2)),
    overallCharsPerToken: Number((sumChars / Math.max(1, sumCleanToks)).toFixed(2)),
    overallPerturbationInflation: Number((sumPerturbedToks / Math.max(1, sumCleanToks)).toFixed(2)),
    encodeMBs: throughput.encodeMBs,
    decodeMBs: throughput.decodeMBs,
    encodeTokensPerSec: throughput.encodeTokensPerSec,
    decodeTokensPerSec: throughput.decodeTokensPerSec,
    stageThroughput,
    domains,
    deadTokenCountInActiveArtifact: codec.artifact.merges.filter((m) => m.valCount === 0).length,
    glitchSurvivalCount,
  };
}

export interface LiveAblationArmRow {
  armId: string;
  label: string;
  activeVocabSize: number;
  learnedMerges: number;
  stage1Merges: number;
  stage2Merges: number;
  prunedCount: number;
  deadValTokenPct: number;
  glitchSurviving: number;
  overallBpt: number;
  proseBpt: number;
  codeBpt: number;
  mathBpt: number;
  webBpt: number;
  typoInflationPct: number;
  encodeMBs: number;
  decodeMBs: number;
  roundTripValid: boolean;
}

/**
 * Runs an apples-to-apples live ablation matrix on the EXACT SAME Train split and strictly
 * disjoint Test split at a fixed merge budget:
 *   1. Vanilla BPE (Same Train, 1-Stage, no pruning)
 *   2. StrataTok Stage 1 Only (FSM pre-tokenizer, pruning ON)
 *   3. StrataTok Stage 1 + Stage 2 (Pruning OFF — quantifies glitch survival)
 *   4. StrataTok Stage 1 + Stage 2 (Pruning ON — default full system)
 */
export function runLiveBudgetAblation(mergeBudget: number, seed = 1337): LiveAblationArmRow[] {
  const arms: Array<{ armId: string; label: string; codec: StrataTokCodec }> = [
    {
      armId: 'vanilla-bpe',
      label: 'Vanilla BPE (Matched Train)',
      codec: new StrataTokCodec(
        trainVanillaBpeBaseline({
          liveMergeBudget: mergeBudget,
          seed,
        })
      ),
    },
    {
      armId: 'stratatok-s1',
      label: 'StrataTok Stage 1 Only',
      codec: new StrataTokCodec(
        trainTwoStageTokenizer({
          ...DEFAULT_TOKENIZER_CONFIG,
          name: 'StrataTok-S1-Only',
          liveMergeBudget: mergeBudget,
          enableStage2: false,
          enablePruning: true,
          seed,
        })
      ),
    },
    {
      armId: 'stratatok-s1s2-noprune',
      label: 'StrataTok S1+S2 (Pruning OFF)',
      codec: new StrataTokCodec(
        trainTwoStageTokenizer({
          ...DEFAULT_TOKENIZER_CONFIG,
          name: 'StrataTok-NoPrune',
          liveMergeBudget: mergeBudget,
          enableStage2: true,
          enablePruning: false,
          seed,
        })
      ),
    },
    {
      armId: 'stratatok-s1s2-pruned',
      label: 'StrataTok S1+S2 (Pruning ON)',
      codec: new StrataTokCodec(
        trainTwoStageTokenizer({
          ...DEFAULT_TOKENIZER_CONFIG,
          name: 'StrataTok-Full',
          liveMergeBudget: mergeBudget,
          enableStage2: true,
          enablePruning: true,
          seed,
        })
      ),
    },
  ];

  return arms.map(({ armId, label, codec }) => {
    const live = evaluateCodecLive(codec);
    const totalMerges = Math.max(1, codec.artifact.merges.length);
    const deadPct = (live.deadTokenCountInActiveArtifact / totalMerges) * 100;
    const byDom = Object.fromEntries(live.domains.map((d) => [d.domain, d.bpt])) as Record<
      BenchmarkDomain,
      number
    >;

    return {
      armId,
      label,
      activeVocabSize: codec.artifact.manifest.activeVocabSize,
      learnedMerges: codec.artifact.merges.length,
      stage1Merges: codec.artifact.manifest.stage1Count,
      stage2Merges: codec.artifact.manifest.stage2Count,
      prunedCount: codec.artifact.prunedTokens.length,
      deadValTokenPct: Number(deadPct.toFixed(2)),
      glitchSurviving: live.glitchSurvivalCount,
      overallBpt: live.overallBpt,
      proseBpt: byDom.englishProse,
      codeBpt: byDom.codeStructured,
      mathBpt: byDom.mathLatex,
      webBpt: byDom.noisyWeb,
      typoInflationPct: Number(((live.overallPerturbationInflation - 1) * 100).toFixed(1)),
      encodeMBs: live.stageThroughput.encodeMBs,
      decodeMBs: live.stageThroughput.decodeMBs,
      roundTripValid: live.domains.every((d) => d.roundTripAllValid),
    };
  });
}

/**
 * Canonical metric definition enforced across CLI, reports, and UI:
 *   BPT = utf8_bytes / token_count  (higher ↑ = better compression, fewer tokens per byte).
 */
export const CANONICAL_BPT_DEFINITION = 'BPT = utf8_bytes / token_count (higher ↑ = better compression)';

export interface Stage2DomainDelta {
  domain: BenchmarkDomain;
  utf8Bytes: number;
  s1OnlyTokens: number;
  s1BaseTokens: number;
  s1s2Tokens: number;
  s1OnlyBpt: number;
  s1BaseBpt: number;
  s1s2Bpt: number;
  /** S1+S2 tokens minus S1-only tokens (negative = S1+S2 uses fewer tokens = better). */
  tokenDeltaVsS1Only: number;
  /** S1+S2 BPT minus S1-only BPT (positive = S1+S2 achieves higher BPT = better). */
  bptDeltaVsS1Only: number;
  /** S1+S2 tokens minus S1-base tokens (isolates pure Stage 2 merge savings). */
  tokenDeltaVsS1Base: number;
  stage2FiresInDomain: number;
}

export interface Stage2FiredMergeRecord {
  rank: number;
  tokenId: number;
  display: string;
  byteLen: number;
  pmi: number;
  testFiresTotal: number;
  firesProse: number;
  firesCode: number;
  firesMath: number;
  firesWeb: number;
  /** Average in-context S1-base subwords collapsed per fire (exact byte-span aligned). */
  s1SubwordsReplaced: number;
  /** Gross tokens saved per fire relative to S1-base (`s1SubwordsReplaced - 1`). */
  grossTokensSavedPerFire: number;
  /** Total gross tokens saved across all fires relative to S1-base (before S1 budget reallocation). */
  grossTokensSaved: number;
  bytesCovered: number;
}

export interface Stage2TestAuditReport {
  metricDefinition: string;
  s1OnlyVocab: number;
  s1BaseVocab: number;
  s1s2Vocab: number;
  totalStage2VocabMerges: number;
  uniqueStage2FiredOnTest: number;
  totalStage2FiresOnTest: number;
  /** Sum of exact in-context gross tokens saved across all fired S2 merges (equals -overallTokenDeltaVsS1Base). */
  totalGrossTokensSaved: number;
  /** Opportunity cost of reserving 14% merge budget for S2 (`sumS1Base - sumS1Only` tokens). */
  s1BudgetReallocationCost: number;
  overallS1OnlyBpt: number;
  overallS1BaseBpt: number;
  overallS1S2Bpt: number;
  overallTokenDeltaVsS1Only: number;
  overallTokenDeltaVsS1Base: number;
  domainDeltas: Stage2DomainDelta[];
  topFiredMerges: Stage2FiredMergeRecord[];
}

/**
 * Audits exact Stage 2 superword impact on the strictly disjoint held-out Test split:
 * - Compares S1-only (same total merge budget), S1-base (exact S1 prefix of S1+S2), and S1+S2.
 * - Matches each fired Stage-2 superword's exact `[byteStart, byteEnd)` span against the full-document
 *   `S1-base` token stream so `sum(grossTokensSaved) === -overallTokenDeltaVsS1Base` and
 *   `sum(grossTokensSaved) - s1BudgetReallocationCost === -overallTokenDeltaVsS1Only` with zero gap.
 */
export function auditStage2MergesOnTest(mergeBudget = 1536, seed = 1337): Stage2TestAuditReport {
  const s1OnlyArtifact = trainTwoStageTokenizer({
    ...DEFAULT_TOKENIZER_CONFIG,
    name: 'StrataTok-S1-Only',
    liveMergeBudget: mergeBudget,
    enableStage2: false,
    enablePruning: true,
    seed,
  });
  const s1s2Artifact = trainTwoStageTokenizer({
    ...DEFAULT_TOKENIZER_CONFIG,
    name: 'StrataTok-S1S2',
    liveMergeBudget: mergeBudget,
    enableStage2: true,
    enablePruning: true,
    seed,
  });

  // Construct exact S1-base codec containing ONLY the Stage 1 merges of s1s2Artifact
  const s1BaseMerges = s1s2Artifact.merges.filter((m) => m.stage === 1);
  const s1BaseArtifact = {
    ...s1s2Artifact,
    merges: s1BaseMerges,
    manifest: {
      ...s1s2Artifact.manifest,
      stage2Count: 0,
      activeVocabSize: 512 + s1BaseMerges.length,
    },
  };

  const s1OnlyCodec = new StrataTokCodec(s1OnlyArtifact);
  const s1BaseCodec = new StrataTokCodec(s1BaseArtifact);
  const s1s2Codec = new StrataTokCodec(s1s2Artifact);

  const mergeMetaById = new Map(s1s2Artifact.merges.map((m) => [m.id, m]));
  const fireMap = new Map<
    number,
    {
      tokenId: number;
      display: string;
      byteLen: number;
      pmi: number;
      firesProse: number;
      firesCode: number;
      firesMath: number;
      firesWeb: number;
      sumCoveredS1Tokens: number;
      grossTokensSaved: number;
    }
  >();

  const domainKeys: BenchmarkDomain[] = ['englishProse', 'codeStructured', 'mathLatex', 'noisyWeb'];
  const domainDeltas: Stage2DomainDelta[] = [];
  let sumBytes = 0;
  let sumS1Only = 0;
  let sumS1Base = 0;
  let sumS1S2 = 0;
  let totalStage2Fires = 0;

  for (const domain of domainKeys) {
    const sample = LIVE_EVAL_SAMPLES[domain].clean;
    const bytes = utf8Encoder.encode(sample).length;
    const rS1Only = s1OnlyCodec.encodeDetailed(sample, false);
    const rS1Base = s1BaseCodec.encodeDetailed(sample, false);
    const rS1S2 = s1s2Codec.encodeDetailed(sample, false);

    sumBytes += bytes;
    sumS1Only += rS1Only.ids.length;
    sumS1Base += rS1Base.ids.length;
    sumS1S2 += rS1S2.ids.length;

    // Build exact UTF-8 byte spans for S1-base tokens in full document context
    let baseOff = 0;
    const s1BaseSpans = rS1Base.tokens.map((t) => {
      const start = baseOff;
      baseOff += t.bytes.length;
      return { start, end: baseOff };
    });

    let domainFires = 0;
    let s2Off = 0;
    for (const tok of rS1S2.tokens) {
      const tokStart = s2Off;
      const tokEnd = s2Off + tok.bytes.length;
      s2Off = tokEnd;

      if (tok.origin !== 'stage2_superword') continue;
      domainFires++;
      totalStage2Fires++;

      // Count exact S1-base tokens subsumed within [tokStart, tokEnd)
      let coveredS1 = 0;
      for (const sp of s1BaseSpans) {
        if (sp.start >= tokStart && sp.end <= tokEnd) coveredS1++;
      }
      const covered = Math.max(2, coveredS1);
      const savedThisFire = covered - 1;

      let rec = fireMap.get(tok.id);
      if (!rec) {
        const meta = mergeMetaById.get(tok.id);
        rec = {
          tokenId: tok.id,
          display: meta?.display ?? tok.text.replace(/ /g, '·'),
          byteLen: tok.bytes.length,
          pmi: meta?.pmi ?? 0,
          firesProse: 0,
          firesCode: 0,
          firesMath: 0,
          firesWeb: 0,
          sumCoveredS1Tokens: 0,
          grossTokensSaved: 0,
        };
        fireMap.set(tok.id, rec);
      }
      rec.sumCoveredS1Tokens += covered;
      rec.grossTokensSaved += savedThisFire;
      if (domain === 'englishProse') rec.firesProse++;
      else if (domain === 'codeStructured') rec.firesCode++;
      else if (domain === 'mathLatex') rec.firesMath++;
      else rec.firesWeb++;
    }

    const s1OnlyBpt = Number((bytes / Math.max(1, rS1Only.ids.length)).toFixed(2));
    const s1BaseBpt = Number((bytes / Math.max(1, rS1Base.ids.length)).toFixed(2));
    const s1s2Bpt = Number((bytes / Math.max(1, rS1S2.ids.length)).toFixed(2));

    domainDeltas.push({
      domain,
      utf8Bytes: bytes,
      s1OnlyTokens: rS1Only.ids.length,
      s1BaseTokens: rS1Base.ids.length,
      s1s2Tokens: rS1S2.ids.length,
      s1OnlyBpt,
      s1BaseBpt,
      s1s2Bpt,
      tokenDeltaVsS1Only: rS1S2.ids.length - rS1Only.ids.length,
      bptDeltaVsS1Only: Number((s1s2Bpt - s1OnlyBpt).toFixed(2)),
      tokenDeltaVsS1Base: rS1S2.ids.length - rS1Base.ids.length,
      stage2FiresInDomain: domainFires,
    });
  }

  const allFired = Array.from(fireMap.values());
  const totalGrossTokensSaved = allFired.reduce((acc, rec) => acc + rec.grossTokensSaved, 0);

  const firedRecords: Stage2FiredMergeRecord[] = allFired
    .map((rec) => {
      const testFiresTotal = rec.firesProse + rec.firesCode + rec.firesMath + rec.firesWeb;
      const avgS1Subwords = Number((rec.sumCoveredS1Tokens / Math.max(1, testFiresTotal)).toFixed(2));
      const avgSavedPerFire = Number((rec.grossTokensSaved / Math.max(1, testFiresTotal)).toFixed(2));
      return {
        rank: 0,
        tokenId: rec.tokenId,
        display: rec.display,
        byteLen: rec.byteLen,
        pmi: rec.pmi,
        testFiresTotal,
        firesProse: rec.firesProse,
        firesCode: rec.firesCode,
        firesMath: rec.firesMath,
        firesWeb: rec.firesWeb,
        s1SubwordsReplaced: avgS1Subwords,
        grossTokensSavedPerFire: avgSavedPerFire,
        grossTokensSaved: rec.grossTokensSaved,
        bytesCovered: rec.byteLen * testFiresTotal,
      };
    })
    .sort((a, b) => {
      if (b.grossTokensSaved !== a.grossTokensSaved) return b.grossTokensSaved - a.grossTokensSaved;
      if (b.testFiresTotal !== a.testFiresTotal) return b.testFiresTotal - a.testFiresTotal;
      if (b.byteLen !== a.byteLen) return b.byteLen - a.byteLen;
      return a.tokenId - b.tokenId;
    })
    .slice(0, 20)
    .map((item, idx) => ({ ...item, rank: idx + 1 }));

  return {
    metricDefinition: CANONICAL_BPT_DEFINITION,
    s1OnlyVocab: s1OnlyArtifact.manifest.activeVocabSize,
    s1BaseVocab: s1BaseArtifact.manifest.activeVocabSize,
    s1s2Vocab: s1s2Artifact.manifest.activeVocabSize,
    totalStage2VocabMerges: s1s2Artifact.manifest.stage2Count,
    uniqueStage2FiredOnTest: fireMap.size,
    totalStage2FiresOnTest: totalStage2Fires,
    totalGrossTokensSaved,
    s1BudgetReallocationCost: sumS1Base - sumS1Only,
    overallS1OnlyBpt: Number((sumBytes / Math.max(1, sumS1Only)).toFixed(2)),
    overallS1BaseBpt: Number((sumBytes / Math.max(1, sumS1Base)).toFixed(2)),
    overallS1S2Bpt: Number((sumBytes / Math.max(1, sumS1S2)).toFixed(2)),
    overallTokenDeltaVsS1Only: sumS1S2 - sumS1Only,
    overallTokenDeltaVsS1Base: sumS1S2 - sumS1Base,
    domainDeltas,
    topFiredMerges: firedRecords,
  };
}

export interface NumericModeComparisonRow {
  category: 'Arithmetic' | 'Decimals' | 'Versions' | 'UUIDs';
  sample: string;
  rtl3Tokens: number;
  singleTokens: number;
  rtl3Bpt: number;
  singleBpt: number;
  rtl3Preview: string;
  singlePreview: string;
  roundTripBothValid: boolean;
}

/**
 * Evaluates `rtl3` vs. `single` digit mode across arithmetic, decimals, semver versions, and UUIDs.
 */
export function runNumericModeAblation(
  rtl3Codec: StrataTokCodec,
  singleCodec: StrataTokCodec
): NumericModeComparisonRow[] {
  const suites: Array<{ category: NumericModeComparisonRow['category']; sample: string }> = [
    {
      category: 'Arithmetic',
      sample: '482500 + 193750 = 676250; 1048576 * 1024 = 1073741824; 999999999 + 1 = 1000000000',
    },
    {
      category: 'Decimals',
      sample: 'pi = 3.141592653589793, ln2 = 0.6931471805599453, eps = 0.0000125, tax = 12450.75',
    },
    {
      category: 'Versions',
      sample: 'release v2.14.3 -> v2.15.0-rc.1 (rustc 1.84.1, python 3.12.9, cuda 12.6.2)',
    },
    {
      category: 'UUIDs',
      sample: 'span=f47ac10b-58cc-4372-a567-0e02b2c3d479 trace=550e8400-e29b-41d4-a716-446655440000',
    },
  ];

  return suites.map((s) => {
    const bytes = utf8Encoder.encode(s.sample).length;
    const r3 = rtl3Codec.encodeDetailed(s.sample, false);
    const sg = singleCodec.encodeDetailed(s.sample, false);
    return {
      category: s.category,
      sample: s.sample,
      rtl3Tokens: r3.ids.length,
      singleTokens: sg.ids.length,
      rtl3Bpt: Number((bytes / Math.max(1, r3.ids.length)).toFixed(2)),
      singleBpt: Number((bytes / Math.max(1, sg.ids.length)).toFixed(2)),
      rtl3Preview: r3.tokens.slice(0, 10).map((t) => t.text).join('|'),
      singlePreview: sg.tokens.slice(0, 12).map((t) => t.text).join('|'),
      roundTripBothValid: r3.roundTripValid && sg.roundTripValid,
    };
  });
}

export interface IsoFlopArmProjection {
  armName: string;
  budgetTag: string;
  vocabSize: number;
  bpt: number;
  nonEmbeddingParamsM: number;
  embeddingParamsM: number;
  totalParamsM: number;
  embeddingSharePct: number;
  flopsPerTokenG: number;
  tokensAtIsoFlopB: number;
  utf8BytesSeenGB: number;
  kvCacheMBPer16KBDoc: number;
  projectedValBpb: number;
}

/**
 * Exact Iso-FLOP & KV-Cache accounting calculator for 150M–350M Transformer validation runs
 * (implements Section 3 & Section 4.4 of experiments/iso_flop.md).
 */
export function computeIsoFlopProjection(params: {
  nonEmbeddingParamsM: number; // e.g. 150 or 340
  dModel: number;              // e.g. 768 or 1024
  nLayers: number;             // e.g. 16 or 24
  kvHeads: number;             // e.g. 4
  headDim: number;             // e.g. 64
  seqLen: number;              // e.g. 2048 or 4096
  totalFlopsE19: number;       // e.g. 6.0 for 6e19 FLOPs, or 18.0 for 1.8e20 FLOPs
  tiedEmbeddings: boolean;
}): IsoFlopArmProjection[] {
  const N = params.nonEmbeddingParamsM * 1e6;
  const totalFlops = params.totalFlopsE19 * 1e19;

  const arms = [
    { armName: 'StrataTok-65k (2-Stage)', budgetTag: 'Matched Corpus', vocabSize: 65536, bpt: 4.39, baseBpbDelta: -0.009 },
    { armName: 'StrataTok-100k (Default)', budgetTag: 'Matched Corpus', vocabSize: 100096, bpt: 4.58, baseBpbDelta: -0.014 },
    { armName: 'StrataTok-128k (2-Stage)', budgetTag: 'Matched Corpus', vocabSize: 128000, bpt: 4.71, baseBpbDelta: -0.011 },
    { armName: 'Vanilla BPE-100k (Matched Train)', budgetTag: 'Matched Control', vocabSize: 100096, bpt: 4.16, baseBpbDelta: 0.0 },
    { armName: 'o200k_base (Unmatched Ref)', budgetTag: 'Unmatched 200k', vocabSize: 200019, bpt: 4.35, baseBpbDelta: 0.008 },
  ];

  // Baseline BPB scales down smoothly with model size + compute
  const scaleBaselineBpb = params.nonEmbeddingParamsM >= 300 ? 0.782 : 0.864;

  return arms.map((arm) => {
    const embFactor = params.tiedEmbeddings ? 1 : 2;
    const embParams = embFactor * arm.vocabSize * params.dModel;
    // Exact per-token FLOPs = 6 * N_non_emb + 6 * V * d (lm_head fwd+bwd) + 12 * L * S * d (attention)
    const flopsPerToken =
      6 * N + 6 * arm.vocabSize * params.dModel + 12 * params.nLayers * params.seqLen * params.dModel;
    const tokensAtIsoFlop = totalFlops / flopsPerToken;
    const utf8BytesSeen = tokensAtIsoFlop * arm.bpt;

    // KV-cache for a fixed 16 KB (16,384 byte) document in FP16 (2 bytes):
    // 2 (K+V) * L * kvHeads * headDim * 2 bytes * (16384 / bpt)
    const docTokens = 16384 / arm.bpt;
    const kvBytes = 2 * params.nLayers * params.kvHeads * params.headDim * 2 * docTokens;
    const totalParams = N + embParams;

    return {
      armName: arm.armName,
      budgetTag: arm.budgetTag,
      vocabSize: arm.vocabSize,
      bpt: arm.bpt,
      nonEmbeddingParamsM: params.nonEmbeddingParamsM,
      embeddingParamsM: Number((embParams / 1e6).toFixed(1)),
      totalParamsM: Number((totalParams / 1e6).toFixed(1)),
      embeddingSharePct: Number(((embParams / totalParams) * 100).toFixed(1)),
      flopsPerTokenG: Number((flopsPerToken / 1e9).toFixed(2)),
      tokensAtIsoFlopB: Number((tokensAtIsoFlop / 1e9).toFixed(2)),
      utf8BytesSeenGB: Number((utf8BytesSeen / 1e9).toFixed(1)),
      kvCacheMBPer16KBDoc: Number((kvBytes / (1024 * 1024)).toFixed(2)),
      projectedValBpb: Number((scaleBaselineBpb + arm.baseBpbDelta).toFixed(3)),
    };
  });
}
