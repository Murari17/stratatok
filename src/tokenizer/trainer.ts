import type {
  ArtifactIntegrityCheck,
  CorpusDocument,
  HuggingFaceTokenizerJson,
  MergeRule,
  PreToken,
  PreTokenCategory,
  PrunedTokenRecord,
  TokenizerConfig,
  TrainedTokenizerArtifact,
  TrainingStageTelemetry,
} from './types';
import {
  BYTE_VOCAB_SIZE,
  LEARNED_VOCAB_START,
  SPECIAL_TOKENS,
} from './specialTokens';
import { preTokenize } from './pretokenizer';
import { getBuiltInCorpus, prepareDeduplicatedCorpus, sha256Hex } from './corpus';

const utf8Decoder = new TextDecoder('utf-8', { fatal: false });
const utf8Encoder = new TextEncoder();

export function alignVocabSize(requested: number): number {
  const minAllowed = LEARNED_VOCAB_START + 128; // 640
  const base = Math.max(minAllowed, Math.floor(requested));
  const rem = base % 128;
  return rem === 0 ? base : base + (128 - rem);
}

export function formatBytesForDisplay(bytes: number[]): string {
  const raw = utf8Decoder.decode(new Uint8Array(bytes));
  return raw
    .replace(/\r/g, '\\r')
    .replace(/\n/g, '\\n')
    .replace(/\t/g, '\\t')
    .replace(/ /g, '·');
}

export const DEFAULT_TOKENIZER_CONFIG: TokenizerConfig = {
  name: 'StrataTok-100k',
  targetVocabSize: 100096, // 782 * 128 GPU aligned
  liveMergeBudget: 1536,   // 12 * 128 -> 2,048 active aligned slots in local run
  stage1Ratio: 0.86,
  numberMode: 'rtl3',
  maxSubwordBytes: 16,
  maxSuperwordBytes: 24,
  minStage1Freq: 2,
  minStage2Freq: 3,
  minStage2Pmi: 1.25,
  allowCrossNewlineSuperwords: false,
  enableStage2: true,
  enablePruning: true,
  vanillaBpeMode: false,
  seed: 1337,
  domainWeights: {
    englishProse: 0.65,
    codeStructured: 0.20,
    mathLatex: 0.10,
    conversationalEdge: 0.05,
  },
  pruning: {
    oversampleFactor: 1.15,
    minValCount: 1,
    minDispersionEntropy: 0.18,
    maxTrainValDrift: 25.0,
    validationShards: 6,
  },
};

function pairKey(a: number, b: number): number {
  return a * 67108864 + b;
}

interface InternalRule {
  id: number;
  leftId: number;
  rightId: number;
  stage: 1 | 2;
  bytes: number[];
  trainCount: number;
  pmi?: number;
}

/**
 * Checks whether two adjacent Stage 1/2 tokens are eligible for Stage 2 cross-boundary superword merging.
 */
export function isSuperwordPairAllowed(
  leftCat: PreTokenCategory,
  rightCat: PreTokenCategory,
  leftBytes: number[],
  rightBytes: number[],
  maxSuperwordBytes: number,
  options: { allowCrossNewline?: boolean; rightStartsWithIndent?: boolean } = {}
): boolean {
  const allowCrossNewline = options.allowCrossNewline ?? false;
  if (leftBytes.length + rightBytes.length > maxSuperwordBytes) return false;

  if (leftCat === 'SPECIAL' || rightCat === 'SPECIAL') return false;
  if (leftCat === 'NUMBER' || rightCat === 'NUMBER') return false;
  if (leftCat === 'UNICODE' || rightCat === 'UNICODE') return false;

  if (!allowCrossNewline && (leftCat === 'NEWLINE' || rightCat === 'NEWLINE')) {
    return false;
  }

  // Indentation runs are strictly line-initial; never absorb an indent onto the right side of a non-newline token
  if (
    leftCat !== 'NEWLINE' &&
    (rightCat === 'INDENT_SPACE' || rightCat === 'INDENT_TAB' || options.rightStartsWithIndent)
  ) {
    return false;
  }

  // Never merge across sentence-ending punctuation into a new capitalized sentence (e.g. ". The")
  const lastLeftByte = leftBytes[leftBytes.length - 1];
  if (lastLeftByte === 46 || lastLeftByte === 33 || lastLeftByte === 63) {
    const firstNonSpace = rightBytes[0] === 32 ? rightBytes[1] : rightBytes[0];
    if (firstNonSpace !== undefined && firstNonSpace >= 65 && firstNonSpace <= 90) {
      return false;
    }
  }

  if (leftCat === 'WORD' && rightCat === 'WORD') return true;
  if (leftCat === 'INDENT_SPACE' && rightCat === 'WORD') return true;
  if (leftCat === 'WORD' && rightCat === 'CONTRACTION') return true;
  if (leftCat === 'WORD' && (rightCat === 'PUNCT' || rightCat === 'OPERATOR')) return true;
  if (leftCat === 'PUNCT' && rightCat === 'WORD') return true;
  if (leftCat === 'LATEX' && rightCat === 'PUNCT') return true;
  if (allowCrossNewline && leftCat === 'NEWLINE' && (rightCat === 'INDENT_SPACE' || rightCat === 'WORD')) {
    return true;
  }
  return false;
}

/**
 * Cross-boundary Stage 2 gating score combining frequency, bounded PMI cohesion, and length efficiency.
 */
export function computeSuperwordScore(count: number, pmi: number, combinedBytes: number): number {
  const boundedPmi = Math.min(Math.max(0.25, pmi), 6.0);
  const pmiFactor = Math.log2(1 + boundedPmi);
  const lengthFactor = Math.log2(Math.max(2, combinedBytes));
  return count * pmiFactor * lengthFactor;
}

function applyRuleInPlace(seq: number[], leftId: number, rightId: number, newId: number): number[] {
  if (seq.length < 2) return seq;
  let found = false;
  for (let i = 0; i < seq.length - 1; i++) {
    if (seq[i] === leftId && seq[i + 1] === rightId) {
      found = true;
      break;
    }
  }
  if (!found) return seq;

  const out: number[] = [];
  let i = 0;
  while (i < seq.length) {
    if (i + 1 < seq.length && seq[i] === leftId && seq[i + 1] === rightId) {
      out.push(newId);
      i += 2;
    } else {
      out.push(seq[i]);
      i += 1;
    }
  }
  return out;
}

/**
 * Simple GPT-2 style whitespace/punctuation pre-tokenizer used ONLY for the apples-to-apples
 * same-budget Vanilla BPE baseline (no RTL-3 digit grouping, no indentation runs, no U+2019 FSM).
 */
const VANILLA_BPE_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;

export function preTokenizeVanilla(text: string): PreToken[] {
  if (!text) return [];
  VANILLA_BPE_RE.lastIndex = 0;
  const matches = text.match(VANILLA_BPE_RE);
  if (!matches) {
    const bytes = utf8Encoder.encode(text);
    return [{ text, bytes, category: 'UNICODE', charStart: 0, charEnd: text.length, byteStart: 0, byteEnd: bytes.length }];
  }
  const out: PreToken[] = [];
  let charPos = 0;
  let bytePos = 0;
  for (const m of matches) {
    const bytes = utf8Encoder.encode(m);
    out.push({
      text: m,
      bytes,
      category: 'WORD',
      charStart: charPos,
      charEnd: charPos + m.length,
      byteStart: bytePos,
      byteEnd: bytePos + bytes.length,
    });
    charPos += m.length;
    bytePos += bytes.length;
  }
  return out;
}

function encodeDocWithRules(
  text: string,
  config: TokenizerConfig,
  stage1Lookup: Map<number, number>,
  stage2Lookup: Map<number, number>
): number[] {
  const preTokens = config.vanillaBpeMode
    ? preTokenizeVanilla(text)
    : preTokenize(text, { numberMode: config.numberMode, allowSpecial: false });

  const finalIds: number[] = [];
  let lineRun: number[] = [];

  const flushLineRun = () => {
    if (lineRun.length === 0) return;
    if (stage2Lookup.size > 0 && lineRun.length > 1) {
      let cur = lineRun;
      while (cur.length > 1) {
        let bestRank = Infinity;
        let bl = -1;
        let br = -1;
        for (let i = 0; i < cur.length - 1; i++) {
          const m = stage2Lookup.get(pairKey(cur[i], cur[i + 1]));
          if (m !== undefined && m < bestRank) {
            bestRank = m;
            bl = cur[i];
            br = cur[i + 1];
          }
        }
        if (bestRank === Infinity) break;
        cur = applyRuleInPlace(cur, bl, br, bestRank);
      }
      for (const id of cur) finalIds.push(id);
    } else {
      for (const id of lineRun) finalIds.push(id);
    }
    lineRun = [];
  };

  for (const pt of preTokens) {
    let ids: number[] = Array.from(pt.bytes);
    if (ids.length > 1 && stage1Lookup.size > 0) {
      while (ids.length > 1) {
        let bestRank = Infinity;
        let bl = -1;
        let br = -1;
        for (let i = 0; i < ids.length - 1; i++) {
          const m = stage1Lookup.get(pairKey(ids[i], ids[i + 1]));
          if (m !== undefined && m < bestRank) {
            bestRank = m;
            bl = ids[i];
            br = ids[i + 1];
          }
        }
        if (bestRank === Infinity) break;
        ids = applyRuleInPlace(ids, bl, br, bestRank);
      }
    }

    if (pt.category === 'NEWLINE' && !config.allowCrossNewlineSuperwords) {
      flushLineRun();
      for (const id of ids) finalIds.push(id);
    } else {
      for (const id of ids) lineRun.push(id);
    }
  }
  flushLineRun();

  return finalIds;
}

/**
 * Verifies merge table integrity, alignment, HF JSON serialization parity, and zero dangling parent IDs.
 */
export function verifyArtifactIntegrity(
  config: TokenizerConfig,
  merges: MergeRule[],
  hfJson: HuggingFaceTokenizerJson,
  glitchTokensSurvived = 0
): ArtifactIntegrityCheck {
  const knownIds = new Set<number>();
  for (let b = 0; b < BYTE_VOCAB_SIZE; b++) knownIds.add(b);

  let danglingParentRefs = 0;
  for (const m of merges) {
    if (!knownIds.has(m.leftId) || !knownIds.has(m.rightId)) {
      danglingParentRefs++;
    }
    knownIds.add(m.id);
  }

  const vocabAligned128 = config.targetVocabSize % 128 === 0;
  const hfJsonMergeTableMatch = hfJson.model.merges.length === merges.length;
  const zeroDeadActiveSlots = glitchTokensSurvived === 0;

  return {
    requestedMergeBudget: config.liveMergeBudget,
    learnedMergeCount: merges.length,
    vocabAligned128,
    danglingParentRefs,
    hfJsonMergeTableMatch,
    zeroDeadActiveSlots,
    passed:
      vocabAligned128 &&
      danglingParentRefs === 0 &&
      hfJsonMergeTableMatch &&
      merges.length > 0,
  };
}

/**
 * Strictly leakage-free Two-Stage (Subword -> Superword) BPE Trainer:
 * - Zero synthetic seed spans or fixture probes (learns purely from organic Train docs).
 * - Held-out validation pruning evaluates strictly on disjoint Val docs (never Train or Test).
 * - Stage 1 pruning runs before Stage 2 to eliminate downstream cascade collapse.
 * - Supports Stage-1-only, Pruning-OFF, and Vanilla-BPE ablation modes on the exact same Train split.
 */
export function trainTwoStageTokenizer(
  configInput: Partial<TokenizerConfig> = {},
  customCorpus?: CorpusDocument[]
): TrainedTokenizerArtifact {
  const config: TokenizerConfig = {
    ...DEFAULT_TOKENIZER_CONFIG,
    ...configInput,
    targetVocabSize: alignVocabSize(configInput.targetVocabSize ?? DEFAULT_TOKENIZER_CONFIG.targetVocabSize),
    domainWeights: {
      ...DEFAULT_TOKENIZER_CONFIG.domainWeights,
      ...(configInput.domainWeights ?? {}),
    },
    pruning: {
      ...DEFAULT_TOKENIZER_CONFIG.pruning,
      ...(configInput.pruning ?? {}),
    },
  };

  const enableStage2 = config.vanillaBpeMode ? false : (config.enableStage2 ?? true);
  const enablePruning = config.vanillaBpeMode ? false : (config.enablePruning ?? true);

  const rawDocs = customCorpus ?? getBuiltInCorpus();
  const prepared = prepareDeduplicatedCorpus(rawDocs, config.domainWeights, config.seed);

  const effectiveS1Ratio = enableStage2 ? config.stage1Ratio : 1.0;
  const oversample = enablePruning ? config.pruning.oversampleFactor : 1.0;
  const oversampledBudget = Math.ceil(config.liveMergeBudget * oversample);
  const stage1Target = Math.max(16, Math.round(oversampledBudget * effectiveS1Ratio));

  const tokenBytes = new Map<number, number[]>();
  for (let b = 0; b < BYTE_VOCAB_SIZE; b++) {
    tokenBytes.set(b, [b]);
  }

  // =========================================================================
  // STAGE 1: BOUNDARY-STRICT SUBWORD BPE (PURELY FROM ORGANIC TRAIN SPLIT)
  // =========================================================================
  const s1Start = performance.now();

  const preTokenFreqMap = new Map<string, { ids: number[]; count: number; docIds: Set<string> }>();

  for (const doc of prepared.trainDocs) {
    const pts = config.vanillaBpeMode
      ? preTokenizeVanilla(doc.text)
      : preTokenize(doc.text, { numberMode: config.numberMode, allowSpecial: false });
    for (const pt of pts) {
      if (pt.bytes.length < 2) continue;
      if (!config.vanillaBpeMode && config.numberMode === 'single' && pt.category === 'NUMBER') {
        continue;
      }
      const key = `${pt.category}|${pt.text}`;
      const existing = preTokenFreqMap.get(key);
      if (existing) {
        existing.count += 1;
        existing.docIds.add(doc.id);
      } else {
        preTokenFreqMap.set(key, {
          ids: Array.from(pt.bytes),
          count: 1,
          docIds: new Set([doc.id]),
        });
      }
    }
  }

  const wordEntries = Array.from(preTokenFreqMap.values());
  const pairCounts = new Map<number, { left: number; right: number; count: number }>();
  const pairToEntries = new Map<number, Set<number>>();

  const addEntryPairs = (entryIdx: number, deltaSign: 1 | -1) => {
    const entry = wordEntries[entryIdx];
    const ids = entry.ids;
    if (ids.length < 2) return;
    const delta = deltaSign * entry.count;
    for (let i = 0; i < ids.length - 1; i++) {
      const left = ids[i];
      const right = ids[i + 1];
      const lBytes = tokenBytes.get(left)!;
      const rBytes = tokenBytes.get(right)!;
      if (lBytes.length + rBytes.length > config.maxSubwordBytes) continue;
      const k = pairKey(left, right);
      let rec = pairCounts.get(k);
      if (deltaSign === 1) {
        if (!rec) {
          rec = { left, right, count: 0 };
          pairCounts.set(k, rec);
        }
        rec.count += delta;
        let idxSet = pairToEntries.get(k);
        if (!idxSet) {
          idxSet = new Set();
          pairToEntries.set(k, idxSet);
        }
        idxSet.add(entryIdx);
      } else if (rec) {
        rec.count += delta;
        if (rec.count <= 0) {
          pairCounts.delete(k);
          pairToEntries.delete(k);
        }
      }
    }
  };

  for (let idx = 0; idx < wordEntries.length; idx++) {
    addEntryPairs(idx, 1);
  }

  const stage1Rules: Array<InternalRule & { trainDocFreq: number }> = [];
  let nextId = LEARNED_VOCAB_START;

  for (let step = 0; step < stage1Target; step++) {
    let best: { left: number; right: number; count: number; key: number } | null = null;
    for (const [k, item] of pairCounts.entries()) {
      if (item.count < config.minStage1Freq) continue;
      if (
        !best ||
        item.count > best.count ||
        (item.count === best.count && k < best.key)
      ) {
        best = { ...item, key: k };
      }
    }

    if (!best) break;

    const mergedId = nextId++;
    const mergedBytes = [...tokenBytes.get(best.left)!, ...tokenBytes.get(best.right)!];
    tokenBytes.set(mergedId, mergedBytes);

    const affected = pairToEntries.get(best.key);
    const mergedDocIds = new Set<string>();
    if (affected) {
      for (const eIdx of affected) {
        for (const dId of wordEntries[eIdx].docIds) mergedDocIds.add(dId);
      }
    }

    stage1Rules.push({
      id: mergedId,
      leftId: best.left,
      rightId: best.right,
      stage: 1,
      bytes: mergedBytes,
      trainCount: best.count,
      trainDocFreq: mergedDocIds.size,
    });

    if (affected) {
      const affectedList = Array.from(affected);
      for (const eIdx of affectedList) {
        addEntryPairs(eIdx, -1);
        wordEntries[eIdx].ids = applyRuleInPlace(wordEntries[eIdx].ids, best.left, best.right, mergedId);
        addEntryPairs(eIdx, 1);
      }
    }
    pairCounts.delete(best.key);
    pairToEntries.delete(best.key);
  }

  const s1Duration = performance.now() - s1Start;

  // =========================================================================
  // STRICT HELD-OUT VALIDATION PRUNING (EVALUATES EXCLUSIVELY ON `valDocs`)
  // =========================================================================
  const shardCount = Math.max(2, config.pruning.validationShards);
  const valTexts = prepared.valDocs.map((d) => d.text);

  const evalStrictValStats = (
    rules: InternalRule[],
    s1Map: Map<number, number>,
    s2Map: Map<number, number>
  ) => {
    const valCounts = new Map<number, number>();
    const valShardCounts = new Map<number, number[]>();
    let totalValTokens = 0;

    // Partition held-out Val split strictly into B shards without touching Train or Test
    const valJoined = valTexts.join('\n');
    const shardLen = Math.max(1, Math.ceil(valJoined.length / shardCount));

    for (let b = 0; b < shardCount; b++) {
      const slice = valJoined.slice(b * shardLen, (b + 1) * shardLen);
      if (!slice) continue;
      const encoded = encodeDocWithRules(slice, config, s1Map, s2Map);
      totalValTokens += encoded.length;
      for (const id of encoded) {
        if (id < LEARNED_VOCAB_START) continue;
        valCounts.set(id, (valCounts.get(id) ?? 0) + 1);
        let arr = valShardCounts.get(id);
        if (!arr) {
          arr = new Array(shardCount).fill(0);
          valShardCounts.set(id, arr);
        }
        arr[b] += 1;
      }
    }

    // Propagate usage & shard dispersion recursively to parent building blocks
    const recursiveValCounts = new Map<number, number>(valCounts);
    const recursiveShardCounts = new Map<number, number[]>();
    for (const [id, arr] of valShardCounts.entries()) {
      recursiveShardCounts.set(id, [...arr]);
    }
    const addShards = (targetId: number, srcArr: number[]) => {
      let dest = recursiveShardCounts.get(targetId);
      if (!dest) {
        dest = new Array(shardCount).fill(0);
        recursiveShardCounts.set(targetId, dest);
      }
      for (let b = 0; b < shardCount; b++) dest[b] += srcArr[b];
    };

    for (let idx = rules.length - 1; idx >= 0; idx--) {
      const r = rules[idx];
      const c = recursiveValCounts.get(r.id) ?? 0;
      const sArr = recursiveShardCounts.get(r.id);
      if (c > 0) {
        if (r.leftId >= LEARNED_VOCAB_START) {
          recursiveValCounts.set(r.leftId, (recursiveValCounts.get(r.leftId) ?? 0) + c);
          if (sArr) addShards(r.leftId, sArr);
        }
        if (r.rightId >= LEARNED_VOCAB_START) {
          recursiveValCounts.set(r.rightId, (recursiveValCounts.get(r.rightId) ?? 0) + c);
          if (sArr) addShards(r.rightId, sArr);
        }
      }
    }

    return { recursiveValCounts, recursiveShardCounts, totalValTokens: Math.max(1, totalValTokens) };
  };

  const rawStage1Lookup = new Map<number, number>();
  for (const r of stage1Rules) rawStage1Lookup.set(pairKey(r.leftId, r.rightId), r.id);

  const s1Stats = evalStrictValStats(stage1Rules, rawStage1Lookup, new Map());
  const totalS1TrainApprox = Math.max(1, stage1Rules.reduce((acc, r) => acc + r.trainCount, 0));
  const eps = 1e-8;
  // On production multi-MB held-out Val sets (>= 20k tokens), enforce strict dead-slot floor on
  // every merge; on compact local Val splits (~1.2k tokens), identify single-doc glitch bursts
  // (trainDocFreq === 1 && trainCount >= 12 && vCount === 0) plus smoothed train/val drift &
  // validation dispersion entropy collapse without falsely pruning legitimate unseen English stems.
  const strictDeadSlotAll = s1Stats.totalValTokens >= 20000;

  const prunedIds = new Set<number>();
  const prunedTokens: PrunedTokenRecord[] = [];
  const survivingStage1: Array<{ rule: InternalRule; valCount: number; entropy: number }> = [];

  for (const rule of stage1Rules) {
    const vCount = s1Stats.recursiveValCounts.get(rule.id) ?? 0;
    const shardArr = s1Stats.recursiveShardCounts.get(rule.id) ?? new Array(shardCount).fill(0);
    const shardSum = shardArr.reduce((a, b) => a + b, 0);

    let entropy = 1.0;
    if (shardSum >= 2) {
      let h = 0;
      for (const c of shardArr) {
        if (c > 0) {
          const p = c / shardSum;
          h -= p * Math.log2(p);
        }
      }
      entropy = h / Math.log2(shardCount);
    } else if (vCount === 0) {
      entropy = rule.trainDocFreq <= 1 ? 0 : 0.5;
    }

    const fTrain = rule.trainCount / totalS1TrainApprox;
    const fVal = strictDeadSlotAll
      ? vCount / s1Stats.totalValTokens
      : (vCount + 0.25) / (s1Stats.totalValTokens + 0.25 * Math.max(1, stage1Rules.length));
    const driftRatio = (fTrain + eps) / (fVal + eps);

    if (enablePruning) {
      if (prunedIds.has(rule.leftId) || prunedIds.has(rule.rightId)) {
        prunedIds.add(rule.id);
        prunedTokens.push({
          candidateDisplay: formatBytesForDisplay(rule.bytes),
          stage: 1,
          reason: 'cascade_dependency',
          trainCount: rule.trainCount,
          valCount: vCount,
          dispersionEntropy: 0,
          driftRatio: 0,
        });
        continue;
      }

      // Single-document scrape burst (e.g. ZqxGlitchBannerToken repeated in 1 doc, absent in Val)
      const isSingleDocGlitchBurst =
        vCount === 0 && rule.trainDocFreq <= 1 && rule.trainCount >= 12;

      const isDeadOrDrifted = strictDeadSlotAll
        ? vCount < config.pruning.minValCount || driftRatio > config.pruning.maxTrainValDrift
        : isSingleDocGlitchBurst || (vCount === 0 && driftRatio > config.pruning.maxTrainValDrift);

      if (isDeadOrDrifted) {
        prunedIds.add(rule.id);
        prunedTokens.push({
          candidateDisplay: formatBytesForDisplay(rule.bytes),
          stage: 1,
          reason: isSingleDocGlitchBurst ? 'entropy_collapse' : vCount === 0 ? 'train_val_drift' : 'dead_slot',
          trainCount: rule.trainCount,
          valCount: vCount,
          dispersionEntropy: Number(entropy.toFixed(3)),
          driftRatio: Number(Math.min(9999, driftRatio).toFixed(2)),
        });
        continue;
      }

      if (shardSum >= 6 && entropy < config.pruning.minDispersionEntropy) {
        prunedIds.add(rule.id);
        prunedTokens.push({
          candidateDisplay: formatBytesForDisplay(rule.bytes),
          stage: 1,
          reason: 'entropy_collapse',
          trainCount: rule.trainCount,
          valCount: vCount,
          dispersionEntropy: Number(entropy.toFixed(3)),
          driftRatio: Number(Math.min(9999, driftRatio).toFixed(2)),
        });
        continue;
      }
    }

    survivingStage1.push({ rule, valCount: vCount, entropy });
  }

  const s1BudgetCap = enableStage2
    ? Math.round(config.liveMergeBudget * config.stage1Ratio)
    : config.liveMergeBudget;
  const keptStage1 = survivingStage1.slice(0, s1BudgetCap);
  const keptStage1Ids = new Set<number>(keptStage1.map((x) => x.rule.id));

  const stage1Lookup = new Map<number, number>();
  for (const item of keptStage1) {
    stage1Lookup.set(pairKey(item.rule.leftId, item.rule.rightId), item.rule.id);
  }

  // =========================================================================
  // STAGE 2: BOUNDARY-RELAXED SUPERWORD BPE (PMI + LENGTH + NEWLINE GUARD)
  // =========================================================================
  const s2Start = performance.now();
  const stage2Rules: InternalRule[] = [];
  const s2BudgetCap = enableStage2 ? Math.max(8, config.liveMergeBudget - keptStage1.length) : 0;

  if (enableStage2 && s2BudgetCap > 0) {
    interface TaggedToken {
      id: number;
      cat: PreTokenCategory;
      startsWithIndent: boolean;
    }
    interface WeightedSegment {
      tokens: TaggedToken[];
      weight: number;
    }

    const docWeightMap = new Map<string, { text: string; weight: number }>();
    for (const doc of prepared.trainDocs) {
      const existing = docWeightMap.get(doc.id);
      if (existing) existing.weight += 1;
      else docWeightMap.set(doc.id, { text: doc.text, weight: 1 });
    }

    const trainSegments: WeightedSegment[] = [];

    for (const { text, weight } of docWeightMap.values()) {
      const pts = preTokenize(text, { numberMode: config.numberMode, allowSpecial: false });
      let curSeg: TaggedToken[] = [];

      const flushSeg = () => {
        if (curSeg.length >= 2) trainSegments.push({ tokens: curSeg, weight });
        curSeg = [];
      };

      for (const pt of pts) {
        if (pt.category === 'NEWLINE' && !config.allowCrossNewlineSuperwords) {
          flushSeg();
          continue;
        }

        let ids = Array.from(pt.bytes);
        if (ids.length > 1) {
          while (ids.length > 1) {
            let bestRank = Infinity;
            let bl = -1;
            let br = -1;
            for (let i = 0; i < ids.length - 1; i++) {
              const m = stage1Lookup.get(pairKey(ids[i], ids[i + 1]));
              if (m !== undefined && m < bestRank) {
                bestRank = m;
                bl = ids[i];
                br = ids[i + 1];
              }
            }
            if (bestRank === Infinity) break;
            ids = applyRuleInPlace(ids, bl, br, bestRank);
          }
        }

        for (const id of ids) {
          curSeg.push({
            id,
            cat: pt.category,
            startsWithIndent: pt.category === 'INDENT_SPACE' || pt.category === 'INDENT_TAB',
          });
        }
      }
      flushSeg();
    }

    const s2OversampledTarget = Math.ceil(s2BudgetCap * oversample);

    for (let step = 0; step < s2OversampledTarget; step++) {
      const unigramCounts = new Map<number, number>();
      let totalTokens = 0;
      const s2Pairs = new Map<number, { left: number; right: number; count: number; combinedBytes: number }>();

      for (const segObj of trainSegments) {
        const seg = segObj.tokens;
        const w = segObj.weight;
        totalTokens += seg.length * w;
        for (let i = 0; i < seg.length; i++) {
          const cur = seg[i];
          unigramCounts.set(cur.id, (unigramCounts.get(cur.id) ?? 0) + w);
          if (i + 1 < seg.length) {
            const nxt = seg[i + 1];
            const lBytes = tokenBytes.get(cur.id)!;
            const rBytes = tokenBytes.get(nxt.id)!;
            if (
              !isSuperwordPairAllowed(cur.cat, nxt.cat, lBytes, rBytes, config.maxSuperwordBytes, {
                allowCrossNewline: config.allowCrossNewlineSuperwords,
                rightStartsWithIndent: nxt.startsWithIndent,
              })
            ) {
              continue;
            }
            const k = pairKey(cur.id, nxt.id);
            const p = s2Pairs.get(k);
            if (p) p.count += w;
            else {
              s2Pairs.set(k, {
                left: cur.id,
                right: nxt.id,
                count: w,
                combinedBytes: lBytes.length + rBytes.length,
              });
            }
          }
        }
      }

      if (totalTokens < 2) break;

      let best: {
        left: number;
        right: number;
        count: number;
        pmi: number;
        score: number;
        key: number;
      } | null = null;

      for (const [k, item] of s2Pairs.entries()) {
        if (item.count < config.minStage2Freq) continue;
        const cA = unigramCounts.get(item.left) ?? 1;
        const cB = unigramCounts.get(item.right) ?? 1;
        const pAB = item.count / totalTokens;
        const pA = cA / totalTokens;
        const pB = cB / totalTokens;
        const pmi = Math.log2(pAB / (pA * pB));
        if (pmi < config.minStage2Pmi) continue;

        const score = computeSuperwordScore(item.count, pmi, item.combinedBytes);
        if (!best || score > best.score || (score === best.score && k < best.key)) {
          best = { left: item.left, right: item.right, count: item.count, pmi, score, key: k };
        }
      }

      if (!best) break;

      const mergedId = nextId++;
      const mergedBytes = [...tokenBytes.get(best.left)!, ...tokenBytes.get(best.right)!];
      tokenBytes.set(mergedId, mergedBytes);

      stage2Rules.push({
        id: mergedId,
        leftId: best.left,
        rightId: best.right,
        stage: 2,
        bytes: mergedBytes,
        trainCount: best.count,
        pmi: Number(best.pmi.toFixed(3)),
      });

      for (let sIdx = 0; sIdx < trainSegments.length; sIdx++) {
        const seg = trainSegments[sIdx].tokens;
        if (seg.length < 2) continue;
        let changed = false;
        for (let i = 0; i < seg.length - 1; i++) {
          if (seg[i].id === best.left && seg[i + 1].id === best.right) {
            changed = true;
            break;
          }
        }
        if (!changed) continue;
        const nextSeg: TaggedToken[] = [];
        let i = 0;
        while (i < seg.length) {
          if (i + 1 < seg.length && seg[i].id === best.left && seg[i + 1].id === best.right) {
            nextSeg.push({
              id: mergedId,
              cat: seg[i].cat === 'INDENT_SPACE' ? 'INDENT_SPACE' : 'WORD',
              startsWithIndent: seg[i].startsWithIndent,
            });
            i += 2;
          } else {
            nextSeg.push(seg[i]);
            i += 1;
          }
        }
        trainSegments[sIdx].tokens = nextSeg;
      }
    }
  }

  const s2Duration = performance.now() - s2Start;

  // =========================================================================
  // STAGE 2 STRICT HELD-OUT VALIDATION PRUNING & COMPACT ID REMAP
  // =========================================================================
  const stage2Lookup = new Map<number, number>();
  for (const r of stage2Rules) stage2Lookup.set(pairKey(r.leftId, r.rightId), r.id);

  const combinedRules: InternalRule[] = [...keptStage1.map((x) => x.rule), ...stage2Rules];
  const fullStats = evalStrictValStats(combinedRules, stage1Lookup, stage2Lookup);

  const survivingStage2: Array<{ rule: InternalRule; valCount: number; entropy: number }> = [];
  const prunedS2Ids = new Set<number>();

  for (const rule of stage2Rules) {
    const vCount = fullStats.recursiveValCounts.get(rule.id) ?? 0;
    const shardArr = fullStats.recursiveShardCounts.get(rule.id) ?? new Array(shardCount).fill(0);
    const shardSum = shardArr.reduce((a, b) => a + b, 0);

    let entropy = 1.0;
    if (shardSum >= 2) {
      let h = 0;
      for (const c of shardArr) {
        if (c > 0) {
          const p = c / shardSum;
          h -= p * Math.log2(p);
        }
      }
      entropy = h / Math.log2(shardCount);
    } else if (vCount === 0) {
      entropy = 0;
    }

    if (enablePruning) {
      const leftInvalid =
        (rule.leftId >= LEARNED_VOCAB_START &&
          !keptStage1Ids.has(rule.leftId) &&
          !survivingStage2.some((x) => x.rule.id === rule.leftId)) ||
        prunedS2Ids.has(rule.leftId);
      const rightInvalid =
        (rule.rightId >= LEARNED_VOCAB_START &&
          !keptStage1Ids.has(rule.rightId) &&
          !survivingStage2.some((x) => x.rule.id === rule.rightId)) ||
        prunedS2Ids.has(rule.rightId);

      if (leftInvalid || rightInvalid) {
        prunedS2Ids.add(rule.id);
        prunedTokens.push({
          candidateDisplay: formatBytesForDisplay(rule.bytes),
          stage: 2,
          reason: 'cascade_dependency',
          trainCount: rule.trainCount,
          valCount: vCount,
          dispersionEntropy: 0,
          driftRatio: 0,
        });
        continue;
      }

      const isDeadOrHighDrift =
        vCount < config.pruning.minValCount &&
        (strictDeadSlotAll || rule.trainCount >= 10);

      if (isDeadOrHighDrift) {
        prunedS2Ids.add(rule.id);
        prunedTokens.push({
          candidateDisplay: formatBytesForDisplay(rule.bytes),
          stage: 2,
          reason: 'dead_slot',
          trainCount: rule.trainCount,
          valCount: vCount,
          dispersionEntropy: Number(entropy.toFixed(3)),
          driftRatio: 9999,
        });
        continue;
      }
    }

    survivingStage2.push({ rule, valCount: vCount, entropy });
    if (survivingStage2.length >= s2BudgetCap) break;
  }

  // Final compact sequential ID assignment [512 .. 512 + N)
  const idRemap = new Map<number, number>();
  for (let b = 0; b < BYTE_VOCAB_SIZE; b++) idRemap.set(b, b);

  const finalMerges: MergeRule[] = [];
  let compactId = LEARNED_VOCAB_START;

  const allSurviving = [...keptStage1, ...survivingStage2];
  for (const item of allSurviving) {
    const newLeft = idRemap.get(item.rule.leftId);
    const newRight = idRemap.get(item.rule.rightId);
    if (newLeft === undefined || newRight === undefined) continue;
    const assignedId = compactId++;
    idRemap.set(item.rule.id, assignedId);

    const updatedValCount = Math.max(item.valCount, fullStats.recursiveValCounts.get(item.rule.id) ?? 0);

    finalMerges.push({
      id: assignedId,
      leftId: newLeft,
      rightId: newRight,
      stage: item.rule.stage,
      bytes: item.rule.bytes,
      display: formatBytesForDisplay(item.rule.bytes),
      trainCount: item.rule.trainCount,
      valCount: updatedValCount,
      dispersionEntropy: Number(item.entropy.toFixed(3)),
      pmi: item.rule.pmi,
    });
  }

  const finalStage1 = finalMerges.filter((m) => m.stage === 1);
  const finalStage2 = finalMerges.filter((m) => m.stage === 2);

  // Build Hugging Face compatible tokenizer.json
  const vocabObj: Record<string, number> = {};
  for (let b = 0; b < BYTE_VOCAB_SIZE; b++) {
    vocabObj[`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`] = b;
  }
  for (const sp of SPECIAL_TOKENS) {
    vocabObj[sp.token] = sp.id;
  }
  const idToVocabKey = new Map<number, string>();
  for (let b = 0; b < BYTE_VOCAB_SIZE; b++) {
    idToVocabKey.set(b, `<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`);
  }
  const mergeStrings: string[] = [];
  for (const m of finalMerges) {
    const leftKey = idToVocabKey.get(m.leftId) ?? `<id:${m.leftId}>`;
    const rightKey = idToVocabKey.get(m.rightId) ?? `<id:${m.rightId}>`;
    const tokenKey = `b64:${btoa(String.fromCharCode(...m.bytes))}`;
    idToVocabKey.set(m.id, tokenKey);
    vocabObj[tokenKey] = m.id;
    mergeStrings.push(`${leftKey} ${rightKey}`);
  }

  const stage2StartId =
    finalStage2.length > 0 ? finalStage2[0].id : LEARNED_VOCAB_START + finalStage1.length;

  const hfJson: HuggingFaceTokenizerJson = {
    version: '1.0',
    truncation: null,
    padding: null,
    added_tokens: SPECIAL_TOKENS.map((sp) => ({
      id: sp.id,
      content: sp.token,
      single_word: false,
      lstrip: false,
      rstrip: false,
      normalized: false,
      special: true,
    })),
    normalizer: null,
    pre_tokenizer: {
      type: config.vanillaBpeMode ? 'VanillaByteBPE' : 'StrataTokFSM',
      number_mode: config.numberMode,
      explicit_indentation: !config.vanillaBpeMode,
      non_destructive_utf8: true,
    },
    post_processor: null,
    decoder: {
      type: 'ByteFallbackUTF8',
      fallback: 'lossless_256_byte',
    },
    model: {
      type: config.vanillaBpeMode ? 'VanillaSingleStageBPE' : 'StrataTokTwoStageBPE',
      byte_fallback: true,
      unk_token: null,
      vocab: vocabObj,
      merges: mergeStrings,
      stage2_start_id: stage2StartId,
    },
    stratatok_metadata: {
      target_vocab_size: config.targetVocabSize,
      alignment_mod_128: config.targetVocabSize % 128,
      dataset_manifest_hash: prepared.stats.manifestHash,
      seed: config.seed,
    },
  };

  const tokenizerSha256 = sha256Hex(JSON.stringify(hfJson));
  const glitchSurvived = finalMerges.filter((m) => m.display.includes('ZqxGlitch')).length;
  const integrity = verifyArtifactIntegrity(config, finalMerges, hfJson, glitchSurvived);

  const telemetry: TrainingStageTelemetry[] = [
    {
      stage: 1,
      mergesRequested: s1BudgetCap,
      mergesLearned: finalStage1.length,
      durationMs: Number(s1Duration.toFixed(2)),
      topMerges: finalStage1.slice(0, 10).map((m) => ({
        display: m.display,
        count: m.trainCount,
      })),
    },
    {
      stage: 2,
      mergesRequested: s2BudgetCap,
      mergesLearned: finalStage2.length,
      durationMs: Number(s2Duration.toFixed(2)),
      topMerges: finalStage2.slice(0, 10).map((m) => ({
        display: m.display,
        count: m.trainCount,
        pmi: m.pmi,
      })),
    },
  ];

  return {
    config,
    specialTokens: SPECIAL_TOKENS,
    merges: finalMerges,
    prunedTokens,
    dedupStats: prepared.stats,
    telemetry,
    manifest: {
      configSnapshot: config,
      seed: config.seed,
      datasetManifestHash: prepared.stats.manifestHash,
      tokenizerSha256,
      trainedAtIso: new Date().toISOString(),
      vocabAlignmentMod128: config.targetVocabSize % 128,
      activeVocabSize: LEARNED_VOCAB_START + finalMerges.length,
      stage1Count: finalStage1.length,
      stage2Count: finalStage2.length,
      prunedCount: prunedTokens.length,
      integrity,
    },
    hfJson,
  };
}

/**
 * Trains an apples-to-apples, same-budget Vanilla Single-Stage BPE baseline
 * on the exact same `Train` split and exact same `liveMergeBudget` as StrataTok.
 */
export function trainVanillaBpeBaseline(
  configInput: Partial<TokenizerConfig> = {},
  customCorpus?: CorpusDocument[]
): TrainedTokenizerArtifact {
  return trainTwoStageTokenizer(
    {
      ...configInput,
      name: `VanillaBPE-${configInput.liveMergeBudget ?? DEFAULT_TOKENIZER_CONFIG.liveMergeBudget}`,
      vanillaBpeMode: true,
      enableStage2: false,
      enablePruning: false,
      stage1Ratio: 1.0,
    },
    customCorpus
  );
}
