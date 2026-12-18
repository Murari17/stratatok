import type {
  EncodedTokenDetail,
  EncodingResult,
  HuggingFaceTokenizerJson,
  MergeRule,
  PreTokenCategory,
  StageThroughputBreakdown,
  TokenOrigin,
  TrainedTokenizerArtifact,
} from './types';
import {
  BYTE_VOCAB_SIZE,
  LEARNED_VOCAB_START,
  SPECIAL_TOKEN_BY_ID,
  SPECIAL_TOKEN_BY_TEXT,
  SPECIAL_TOKENS,
} from './specialTokens';
import { preTokenize } from './pretokenizer';
import { DEFAULT_TOKENIZER_CONFIG, formatBytesForDisplay, preTokenizeVanilla } from './trainer';

const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder('utf-8', { fatal: false });

function pairKey(a: number, b: number): number {
  return a * 67108864 + b;
}

function bytesToHex(bytes: number[]): string {
  return bytes.map((b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' ');
}

/**
 * Formats sub-millisecond latency cleanly (e.g., "42.5 µs" or "1.42 ms") instead of "0.00 ms".
 */
export function formatLatencyUs(us: number): string {
  if (!Number.isFinite(us) || us <= 0) return '< 1 µs';
  if (us < 1000) {
    return us < 10 ? `${us.toFixed(1)} µs` : `${Math.round(us)} µs`;
  }
  return `${(us / 1000).toFixed(2)} ms`;
}

export class StrataTokCodec {
  readonly artifact: TrainedTokenizerArtifact;
  private stage1Lookup: Map<number, number>;
  private stage2Lookup: Map<number, number>;
  private ruleById: Map<number, MergeRule>;
  private bytesById: Map<number, Uint8Array>;

  constructor(artifact: TrainedTokenizerArtifact) {
    this.artifact = artifact;
    this.stage1Lookup = new Map();
    this.stage2Lookup = new Map();
    this.ruleById = new Map();
    this.bytesById = new Map();

    for (let b = 0; b < BYTE_VOCAB_SIZE; b++) {
      this.bytesById.set(b, new Uint8Array([b]));
    }

    for (const rule of artifact.merges) {
      this.ruleById.set(rule.id, rule);
      this.bytesById.set(rule.id, new Uint8Array(rule.bytes));
      if (rule.stage === 1) {
        this.stage1Lookup.set(pairKey(rule.leftId, rule.rightId), rule.id);
      } else {
        this.stage2Lookup.set(pairKey(rule.leftId, rule.rightId), rule.id);
      }
    }
  }

  /**
   * Rehydrates a live StrataTokCodec strictly from a serialized Hugging Face `tokenizer.json`
   * checkpoint to guarantee lossless persistence and reload parity.
   */
  static fromHfJson(hfJson: HuggingFaceTokenizerJson, allowCrossNewlineSuperwords = false): StrataTokCodec {
    const vocab = hfJson.model.vocab;
    const stage2Start = hfJson.model.stage2_start_id;
    const bytesById = new Map<number, number[]>();
    for (let b = 0; b < BYTE_VOCAB_SIZE; b++) {
      bytesById.set(b, [b]);
    }

    const merges: MergeRule[] = [];
    for (let i = 0; i < hfJson.model.merges.length; i++) {
      const id = LEARNED_VOCAB_START + i;
      const [leftKey, rightKey] = hfJson.model.merges[i].split(' ');
      const leftId = vocab[leftKey];
      const rightId = vocab[rightKey];
      const bytes = [...(bytesById.get(leftId) ?? []), ...(bytesById.get(rightId) ?? [])];
      bytesById.set(id, bytes);
      const stage: 1 | 2 = id >= stage2Start ? 2 : 1;
      merges.push({
        id,
        leftId,
        rightId,
        stage,
        bytes,
        display: formatBytesForDisplay(bytes),
        trainCount: 0,
        valCount: 1,
        dispersionEntropy: 1,
      });
    }

    const config = {
      ...DEFAULT_TOKENIZER_CONFIG,
      targetVocabSize: hfJson.stratatok_metadata.target_vocab_size,
      numberMode: hfJson.pre_tokenizer.number_mode,
      seed: hfJson.stratatok_metadata.seed,
      allowCrossNewlineSuperwords,
    };

    const dummyArtifact: TrainedTokenizerArtifact = {
      config,
      specialTokens: SPECIAL_TOKENS,
      merges,
      prunedTokens: [],
      dedupStats: {
        inputDocs: 0,
        exactDuplicatesRemoved: 0,
        nearDuplicatesRemoved: 0,
        retainedDocs: 0,
        trainDocs: 0,
        valDocs: 0,
        testDocs: 0,
        totalBytesRetained: 0,
        domainByteShare: { englishProse: 0.65, codeStructured: 0.2, mathLatex: 0.1, conversationalEdge: 0.05 },
        manifestHash: hfJson.stratatok_metadata.dataset_manifest_hash,
        leakageAudit: {
          sharedSha256TrainVal: 0,
          sharedSha256TrainTest: 0,
          sharedSha256ValTest: 0,
          sharedEightGramsWithTest: 0,
          forbiddenFixtureHitsInTrainOrVal: 0,
          glitchCanaryHitsInVal: 0,
          glitchCanaryHitsInTest: 0,
          trainDocHashes: 0,
          valDocHashes: 0,
          testDocHashes: 0,
          passed: true,
        },
      },
      telemetry: [],
      manifest: {
        configSnapshot: config,
        seed: config.seed,
        datasetManifestHash: hfJson.stratatok_metadata.dataset_manifest_hash,
        tokenizerSha256: '',
        trainedAtIso: '',
        vocabAlignmentMod128: hfJson.stratatok_metadata.alignment_mod_128,
        activeVocabSize: LEARNED_VOCAB_START + merges.length,
        stage1Count: merges.filter((m) => m.stage === 1).length,
        stage2Count: merges.filter((m) => m.stage === 2).length,
        prunedCount: 0,
        integrity: {
          requestedMergeBudget: merges.length,
          learnedMergeCount: merges.length,
          vocabAligned128: config.targetVocabSize % 128 === 0,
          danglingParentRefs: 0,
          hfJsonMergeTableMatch: true,
          zeroDeadActiveSlots: true,
          passed: true,
        },
      },
      hfJson,
    };

    return new StrataTokCodec(dummyArtifact);
  }

  private mergeIds(ids: number[], lookup: Map<number, number>): number[] {
    if (ids.length < 2 || lookup.size === 0) return ids;
    let cur = ids;
    while (cur.length > 1) {
      let bestId = Infinity;
      let bestLeft = -1;
      let bestRight = -1;
      for (let i = 0; i < cur.length - 1; i++) {
        const merged = lookup.get(pairKey(cur[i], cur[i + 1]));
        if (merged !== undefined && merged < bestId) {
          bestId = merged;
          bestLeft = cur[i];
          bestRight = cur[i + 1];
        }
      }
      if (bestId === Infinity) break;
      const next: number[] = [];
      let i = 0;
      while (i < cur.length) {
        if (i + 1 < cur.length && cur[i] === bestLeft && cur[i + 1] === bestRight) {
          next.push(bestId);
          i += 2;
        } else {
          next.push(cur[i]);
          i += 1;
        }
      }
      cur = next;
    }
    return cur;
  }

  encodeIds(input: string, allowSpecial = false): number[] {
    if (this.artifact.config.vanillaBpeMode) {
      const vTokens = preTokenizeVanilla(input);
      const out: number[] = [];
      for (const pt of vTokens) {
        const merged = this.mergeIds(Array.from(pt.bytes), this.stage1Lookup);
        for (const id of merged) out.push(id);
      }
      return out;
    }

    const preTokens = preTokenize(input, {
      numberMode: this.artifact.config.numberMode,
      allowSpecial,
    });
    const allowCrossNewline = this.artifact.config.allowCrossNewlineSuperwords;

    const finalIds: number[] = [];
    let run: number[] = [];

    const flushRun = () => {
      if (run.length === 0) return;
      const merged =
        this.stage2Lookup.size > 0 && run.length > 1
          ? this.mergeIds(run, this.stage2Lookup)
          : run;
      for (const id of merged) finalIds.push(id);
      run = [];
    };

    for (const pt of preTokens) {
      if (pt.category === 'SPECIAL') {
        const sp = SPECIAL_TOKEN_BY_TEXT.get(pt.text);
        if (sp) {
          flushRun();
          finalIds.push(sp.id);
          continue;
        }
      }

      const mergedS1 = this.mergeIds(Array.from(pt.bytes), this.stage1Lookup);

      if (pt.category === 'NEWLINE' && !allowCrossNewline) {
        flushRun();
        for (const id of mergedS1) finalIds.push(id);
        continue;
      }

      for (const id of mergedS1) run.push(id);
    }
    flushRun();

    return finalIds;
  }

  /**
   * Lossless UTF-8 decoder.
   * Concatenates raw byte slices across consecutive byte/subword/superword tokens so multi-byte
   * UTF-8 characters split across fallback byte tokens reconstruct identically.
   */
  decode(ids: number[], skipSpecialTokens = false): string {
    const parts: string[] = [];
    let byteChunks: Uint8Array[] = [];
    let byteLen = 0;

    const flushBytes = () => {
      if (byteLen === 0) return;
      const buf = new Uint8Array(byteLen);
      let offset = 0;
      for (const chunk of byteChunks) {
        buf.set(chunk, offset);
        offset += chunk.length;
      }
      parts.push(utf8Decoder.decode(buf));
      byteChunks = [];
      byteLen = 0;
    };

    for (const id of ids) {
      const sp = SPECIAL_TOKEN_BY_ID.get(id);
      if (sp) {
        flushBytes();
        if (!skipSpecialTokens) {
          parts.push(sp.token);
        }
        continue;
      }
      const bytes = this.bytesById.get(id);
      if (bytes) {
        byteChunks.push(bytes);
        byteLen += bytes.length;
      }
    }
    flushBytes();

    return parts.join('');
  }

  encodeDetailed(input: string, allowSpecial = false): EncodingResult {
    const allowCrossNewline = this.artifact.config.allowCrossNewlineSuperwords;
    const preTokens = this.artifact.config.vanillaBpeMode
      ? preTokenizeVanilla(input)
      : preTokenize(input, {
          numberMode: this.artifact.config.numberMode,
          allowSpecial,
        });

    const finalStream: Array<{ id: number; cat: PreTokenCategory }> = [];
    let run: Array<{ id: number; cat: PreTokenCategory }> = [];

    const flushRun = () => {
      if (run.length === 0) return;
      if (this.stage2Lookup.size === 0 || run.length < 2) {
        finalStream.push(...run);
        run = [];
        return;
      }
      let cur = run;
      while (cur.length > 1) {
        let bestId = Infinity;
        let bestLeft = -1;
        let bestRight = -1;
        for (let i = 0; i < cur.length - 1; i++) {
          const merged = this.stage2Lookup.get(pairKey(cur[i].id, cur[i + 1].id));
          if (merged !== undefined && merged < bestId) {
            bestId = merged;
            bestLeft = cur[i].id;
            bestRight = cur[i + 1].id;
          }
        }
        if (bestId === Infinity) break;
        const next: Array<{ id: number; cat: PreTokenCategory }> = [];
        let i = 0;
        while (i < cur.length) {
          if (i + 1 < cur.length && cur[i].id === bestLeft && cur[i + 1].id === bestRight) {
            next.push({ id: bestId, cat: cur[i].cat });
            i += 2;
          } else {
            next.push(cur[i]);
            i += 1;
          }
        }
        cur = next;
      }
      finalStream.push(...cur);
      run = [];
    };

    for (const pt of preTokens) {
      if (pt.category === 'SPECIAL') {
        const sp = SPECIAL_TOKEN_BY_TEXT.get(pt.text);
        if (sp) {
          flushRun();
          finalStream.push({ id: sp.id, cat: 'SPECIAL' });
          continue;
        }
      }
      const merged = this.mergeIds(Array.from(pt.bytes), this.stage1Lookup);
      if (pt.category === 'NEWLINE' && !allowCrossNewline) {
        flushRun();
        for (const id of merged) finalStream.push({ id, cat: pt.category });
        continue;
      }
      for (const id of merged) {
        run.push({ id, cat: pt.category });
      }
    }
    flushRun();

    const ids = finalStream.map((f) => f.id);
    const decoded = this.decode(ids, false);

    // Calibrated micro-batch timing so sub-millisecond latencies report genuine µs instead of 0.00 ms
    const batchReps = input.length === 0 ? 1 : input.length < 2048 ? 24 : 4;
    const tEnc0 = performance.now();
    for (let r = 0; r < batchReps; r++) {
      this.encodeIds(input, allowSpecial);
    }
    const encodeMsRaw = (performance.now() - tEnc0) / batchReps;

    const decReps = ids.length === 0 ? 1 : ids.length < 1024 ? 64 : 8;
    const tDec0 = performance.now();
    for (let r = 0; r < decReps; r++) {
      this.decode(ids, false);
    }
    const decodeMsRaw = (performance.now() - tDec0) / decReps;

    const stageBreakdown = { byte: 0, special: 0, stage1: 0, stage2: 0 };
    const tokens: EncodedTokenDetail[] = finalStream.map((entry) => {
      const sp = SPECIAL_TOKEN_BY_ID.get(entry.id);
      if (sp) {
        stageBreakdown.special++;
        const rawBytes = Array.from(utf8Encoder.encode(sp.token));
        return {
          id: entry.id,
          origin: 'special' as TokenOrigin,
          text: sp.token,
          bytes: rawBytes,
          hex: bytesToHex(rawBytes),
          preTokenCategory: 'SPECIAL',
        };
      }
      const rule = this.ruleById.get(entry.id);
      if (rule) {
        if (rule.stage === 1) stageBreakdown.stage1++;
        else stageBreakdown.stage2++;
        return {
          id: entry.id,
          origin: rule.stage === 1 ? 'stage1_subword' : 'stage2_superword',
          text: utf8Decoder.decode(new Uint8Array(rule.bytes)),
          bytes: rule.bytes,
          hex: bytesToHex(rule.bytes),
          preTokenCategory: entry.cat,
          stage: rule.stage,
        };
      }
      stageBreakdown.byte++;
      const bArr = [entry.id];
      return {
        id: entry.id,
        origin: 'byte' as TokenOrigin,
        text:
          entry.id >= 32 && entry.id <= 126
            ? String.fromCharCode(entry.id)
            : `<0x${entry.id.toString(16).toUpperCase().padStart(2, '0')}>`,
        bytes: bArr,
        hex: bytesToHex(bArr),
        preTokenCategory: entry.cat,
      };
    });

    const utf8ByteLength = utf8Encoder.encode(input).length;
    const tokenCount = Math.max(1, ids.length);

    return {
      input,
      allowSpecial,
      ids,
      tokens,
      preTokens,
      utf8ByteLength,
      charLength: input.length,
      bytesPerToken: ids.length > 0 ? utf8ByteLength / tokenCount : 0,
      charsPerToken: ids.length > 0 ? input.length / tokenCount : 0,
      roundTripValid: decoded === input,
      decoded,
      encodeMs: Number(encodeMsRaw.toFixed(4)),
      decodeMs: Number(decodeMsRaw.toFixed(4)),
      encodeUs: Number((encodeMsRaw * 1000).toFixed(1)),
      decodeUs: Number((decodeMsRaw * 1000).toFixed(1)),
      stageBreakdown,
    };
  }

  measureThroughput(payload: string, iterations = 20): {
    encodeMBs: number;
    decodeMBs: number;
    encodeTokensPerSec: number;
    decodeTokensPerSec: number;
    totalBytes: number;
    totalTokens: number;
  } {
    const byteLen = utf8Encoder.encode(payload).length;
    if (byteLen === 0) {
      return {
        encodeMBs: 0,
        decodeMBs: 0,
        encodeTokensPerSec: 0,
        decodeTokensPerSec: 0,
        totalBytes: 0,
        totalTokens: 0,
      };
    }

    let lastIds = this.encodeIds(payload, false);
    this.decode(lastIds);

    const encStart = performance.now();
    for (let i = 0; i < iterations; i++) {
      lastIds = this.encodeIds(payload, false);
    }
    const encElapsedSec = Math.max(1e-6, (performance.now() - encStart) / 1000);

    const decStart = performance.now();
    for (let i = 0; i < iterations; i++) {
      this.decode(lastIds);
    }
    const decElapsedSec = Math.max(1e-6, (performance.now() - decStart) / 1000);

    const totalBytes = byteLen * iterations;
    const totalTokens = lastIds.length * iterations;
    const totalMB = totalBytes / (1024 * 1024);

    return {
      encodeMBs: Number((totalMB / encElapsedSec).toFixed(2)),
      decodeMBs: Number((totalMB / decElapsedSec).toFixed(2)),
      encodeTokensPerSec: Math.round(totalTokens / encElapsedSec),
      decodeTokensPerSec: Math.round(totalTokens / decElapsedSec),
      totalBytes,
      totalTokens,
    };
  }

  /**
   * Amortized stage-by-stage throughput profiler separating:
   * 1. Pre-tokenization FSM time
   * 2. Stage 1 intra-pretoken BPE lookup time
   * 3. Stage 2 cross-boundary superword lookup time
   * 4. Lossless UTF-8 decode time
   */
  measureStageBreakdownThroughput(payload: string, iterations = 16): StageThroughputBreakdown {
    const byteLen = utf8Encoder.encode(payload).length;
    if (byteLen === 0) {
      return {
        totalBytes: 0,
        totalTokens: 0,
        iterations,
        preTokenizeMs: 0,
        stage1Ms: 0,
        stage2Ms: 0,
        totalEncodeMs: 0,
        decodeMs: 0,
        preTokenizeMBs: 0,
        stage1MBs: 0,
        stage2MBs: 0,
        encodeMBs: 0,
        decodeMBs: 0,
        encodeTokensPerSec: 0,
        decodeTokensPerSec: 0,
        preTokenizePct: 0,
        stage1Pct: 0,
        stage2Pct: 0,
      };
    }

    const allowCrossNewline = this.artifact.config.allowCrossNewlineSuperwords;
    const isVanilla = Boolean(this.artifact.config.vanillaBpeMode);

    // Warmup
    let lastIds = this.encodeIds(payload, false);
    this.decode(lastIds, false);

    let preTokTotalMs = 0;
    let s1TotalMs = 0;
    let s2TotalMs = 0;

    for (let iter = 0; iter < iterations; iter++) {
      const t0 = performance.now();
      const preTokens = isVanilla
        ? preTokenizeVanilla(payload)
        : preTokenize(payload, { numberMode: this.artifact.config.numberMode, allowSpecial: false });
      const t1 = performance.now();
      preTokTotalMs += t1 - t0;

      // Stage 1 pass (segmented into line runs for Stage 2)
      const runs: number[][] = [];
      let curRun: number[] = [];
      for (const pt of preTokens) {
        const mergedS1 = this.mergeIds(Array.from(pt.bytes), this.stage1Lookup);
        if (!isVanilla && pt.category === 'NEWLINE' && !allowCrossNewline) {
          if (curRun.length > 0) {
            runs.push(curRun);
            curRun = [];
          }
          runs.push(mergedS1);
        } else {
          for (const id of mergedS1) curRun.push(id);
        }
      }
      if (curRun.length > 0) runs.push(curRun);
      const t2 = performance.now();
      s1TotalMs += t2 - t1;

      // Stage 2 pass
      const finalIds: number[] = [];
      for (const run of runs) {
        const merged =
          !isVanilla && this.stage2Lookup.size > 0 && run.length > 1
            ? this.mergeIds(run, this.stage2Lookup)
            : run;
        for (const id of merged) finalIds.push(id);
      }
      const t3 = performance.now();
      s2TotalMs += t3 - t2;
      lastIds = finalIds;
    }

    const tDec0 = performance.now();
    for (let iter = 0; iter < iterations; iter++) {
      this.decode(lastIds, false);
    }
    const decTotalMs = Math.max(0.001, performance.now() - tDec0);

    const totalEncodeMs = Math.max(0.001, preTokTotalMs + s1TotalMs + s2TotalMs);
    const totalBytes = byteLen * iterations;
    const totalTokens = lastIds.length * iterations;
    const totalMB = totalBytes / (1024 * 1024);

    const safeMBs = (ms: number) => Number((totalMB / Math.max(1e-6, ms / 1000)).toFixed(2));

    return {
      totalBytes,
      totalTokens,
      iterations,
      preTokenizeMs: Number(preTokTotalMs.toFixed(3)),
      stage1Ms: Number(s1TotalMs.toFixed(3)),
      stage2Ms: Number(s2TotalMs.toFixed(3)),
      totalEncodeMs: Number(totalEncodeMs.toFixed(3)),
      decodeMs: Number(decTotalMs.toFixed(3)),
      preTokenizeMBs: safeMBs(preTokTotalMs),
      stage1MBs: safeMBs(s1TotalMs),
      stage2MBs: s2TotalMs > 0.0005 ? safeMBs(s2TotalMs) : safeMBs(0.001),
      encodeMBs: safeMBs(totalEncodeMs),
      decodeMBs: safeMBs(decTotalMs),
      encodeTokensPerSec: Math.round(totalTokens / Math.max(1e-6, totalEncodeMs / 1000)),
      decodeTokensPerSec: Math.round(totalTokens / Math.max(1e-6, decTotalMs / 1000)),
      preTokenizePct: Number(((preTokTotalMs / totalEncodeMs) * 100).toFixed(1)),
      stage1Pct: Number(((s1TotalMs / totalEncodeMs) * 100).toFixed(1)),
      stage2Pct: Number(((s2TotalMs / totalEncodeMs) * 100).toFixed(1)),
    };
  }
}
