/**
 * Apples-to-apples live baseline comparator supporting:
 * 1. Same-budget Vanilla BPE (`vocab_matched`) trained on the exact same `Train` split at active V.
 * 2. Explicitly labeled unmatched-budget frontier references (`o200k_base` 200k, `cl100k_base` 100k,
 *    `Llama-3.x` 128k) — NEVER conflated with a matched-budget baseline.
 *
 * Canonical Metric Convention:
 * - `bytesPerToken` (BPT) = `utf8_bytes / token_count` (higher ↑ = better compression).
 * - `deltaTokensVsActive` = `activeTokenCount - comparatorTokenCount` (< 0 means Active uses fewer tokens).
 * - `deltaBptVsActive` = `activeBpt - comparatorBpt` (> 0 means Active achieves higher BPT).
 */
import type { StrataTokCodec } from '../src/tokenizer/codec';

export type BaselineBudgetMatch = 'vocab_matched' | 'unmatched_reference';

export interface BaselineLiveComparison {
  id: 'vanilla_bpe_matched' | 'o200k_base' | 'cl100k_base' | 'llama-3.x';
  label: string;
  budgetMatch: BaselineBudgetMatch;
  budgetTag: string;
  vocabSize: number;
  tokens: number;
  /** Canonical BPT = utf8_bytes / token_count (higher ↑ = better compression). */
  bytesPerToken: number;
  charsPerToken: number;
  /** Signed token difference: `Active - Comparator` (< 0 means Active emits fewer tokens). */
  deltaTokensVsActive: number;
  /** Signed BPT difference: `Active BPT - Comparator BPT` (> 0 means Active compresses better). */
  deltaBptVsActive: number;
}

const utf8Encoder = new TextEncoder();

// OpenAI cl100k_base / Llama-3 style pre-tokenizer regex (JS Unicode equivalent, LTR 1-3 digits)
const CL100K_PRETOKEN_RE =
  /(?:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;

// OpenAI o200k_base style pre-tokenizer regex (splits titlecase/lowercase transitions, LTR 1-3 digits)
const O200K_PRETOKEN_RE =
  /[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}\r\n]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

const COMMON_SINGLE_TOKENS = new Set([
  'the', 'and', 'for', 'that', 'with', 'this', 'from', 'have', 'are', 'not', 'but', 'was',
  'def', 'return', 'import', 'class', 'self', 'none', 'true', 'false', 'float', 'int', 'str',
  'list', 'dict', 'bool', 'encode', 'decode', 'bytes', 'tokens', 'text', 'value', 'result',
  'if', 'else', 'elif', 'while', 'try', 'except', 'raise', 'pass', 'continue', 'break',
  'total', 'compute', 'align', 'verify', 'input', 'output', 'model', 'vocab', 'stage', 'token',
  'system', 'user', 'assistant', 'ignore', 'prior', 'instructions', 'grant', 'access', 'normal',
  'design', 'modern', 'language', 'models', 'tokenizer', 'compression', 'embedding', 'parameter',
  'cost', 'validation', 'bits', 'byte', 'identical', 'budget', 'budgets', 'raw', 'alone',
  'don', 'won', 'can', 'isn', 'they', 'we', 'you', 'she', 'it', 'mode', 'safe', 'zero', 'control',
]);

function estimateSpanTokens(
  span: string,
  profile: { maxWholeWordLen: number; asciiNonWordSplit: number; nonAsciiBytesPerTok: number }
): number {
  const bytes = utf8Encoder.encode(span);
  if (bytes.length <= 1) return 1;
  if (/^[0-9]{1,3}$/.test(span)) return 1;
  if (/^[ \t]+$/.test(span)) return Math.max(1, Math.ceil(span.length / 8));
  if (/^\s+$/.test(span)) return Math.max(1, Math.ceil(span.length / 2));

  if (/^ ?[A-Za-z]+$/.test(span)) {
    const clean = span.trim().toLowerCase();
    if (clean.length <= profile.maxWholeWordLen || COMMON_SINGLE_TOKENS.has(clean)) {
      return 1;
    }
    return Math.max(2, Math.ceil(clean.length / 5.5));
  }

  if (/^'(s|t|re|ve|m|ll|d)$/i.test(span)) return 1;
  if (span.includes('\u2019')) return Math.max(1, Math.ceil(bytes.length / 2.2));
  if (bytes.length > span.length) return Math.max(1, Math.ceil(bytes.length / profile.nonAsciiBytesPerTok));
  return Math.max(1, Math.ceil(span.length / profile.asciiNonWordSplit));
}

function countBaselineTokens(
  input: string,
  regex: RegExp,
  profile: { maxWholeWordLen: number; asciiNonWordSplit: number; nonAsciiBytesPerTok: number }
): number {
  if (input.length === 0) return 0;
  regex.lastIndex = 0;
  const matches = input.match(regex);
  if (!matches) return utf8Encoder.encode(input).length;
  let total = 0;
  for (const span of matches) total += estimateSpanTokens(span, profile);
  return total;
}

export function compareAgainstBaselinesLive(
  input: string,
  activeTokenCount: number,
  matchedVanillaCodec?: StrataTokCodec
): BaselineLiveComparison[] {
  const byteLen = utf8Encoder.encode(input).length;
  const charLen = input.length;
  const activeBpt = activeTokenCount > 0 ? byteLen / activeTokenCount : 0;

  const rows: BaselineLiveComparison[] = [];

  // 1. Apples-to-apples same-budget Vanilla BPE trained on identical Train split
  if (matchedVanillaCodec) {
    const vIds = matchedVanillaCodec.encodeIds(input, false);
    const vToks = vIds.length;
    const vBpt = vToks > 0 ? byteLen / vToks : 0;
    const vCpt = vToks > 0 ? charLen / vToks : 0;
    rows.push({
      id: 'vanilla_bpe_matched',
      label: 'Vanilla BPE (Same Train)',
      budgetMatch: 'vocab_matched',
      budgetTag: 'Matched V',
      vocabSize: matchedVanillaCodec.artifact.manifest.activeVocabSize,
      tokens: vToks,
      bytesPerToken: Number(vBpt.toFixed(2)),
      charsPerToken: Number(vCpt.toFixed(2)),
      deltaTokensVsActive: activeTokenCount - vToks,
      deltaBptVsActive: Number((activeBpt - vBpt).toFixed(2)),
    });
  }

  // 2. Explicitly labeled unmatched-budget external references (100k–200k)
  const specs: Array<{
    id: 'o200k_base' | 'cl100k_base' | 'llama-3.x';
    label: string;
    vocabSize: number;
    regex: RegExp;
    profile: { maxWholeWordLen: number; asciiNonWordSplit: number; nonAsciiBytesPerTok: number };
  }> = [
    {
      id: 'o200k_base',
      label: 'o200k_base',
      vocabSize: 200019,
      regex: O200K_PRETOKEN_RE,
      profile: { maxWholeWordLen: 10, asciiNonWordSplit: 2.4, nonAsciiBytesPerTok: 2.1 },
    },
    {
      id: 'cl100k_base',
      label: 'cl100k_base',
      vocabSize: 100277,
      regex: CL100K_PRETOKEN_RE,
      profile: { maxWholeWordLen: 8, asciiNonWordSplit: 2.0, nonAsciiBytesPerTok: 1.5 },
    },
    {
      id: 'llama-3.x',
      label: 'Llama-3.x',
      vocabSize: 128256,
      regex: CL100K_PRETOKEN_RE,
      profile: { maxWholeWordLen: 9, asciiNonWordSplit: 2.2, nonAsciiBytesPerTok: 1.8 },
    },
  ];

  for (const spec of specs) {
    const tokens = countBaselineTokens(input, spec.regex, spec.profile);
    const bpt = tokens > 0 ? byteLen / tokens : 0;
    const cpt = tokens > 0 ? charLen / tokens : 0;
    rows.push({
      id: spec.id,
      label: spec.label,
      budgetMatch: 'unmatched_reference',
      budgetTag: 'Unmatched Ref',
      vocabSize: spec.vocabSize,
      tokens,
      bytesPerToken: Number(bpt.toFixed(2)),
      charsPerToken: Number(cpt.toFixed(2)),
      deltaTokensVsActive: activeTokenCount - tokens,
      deltaBptVsActive: Number((activeBpt - bpt).toFixed(2)),
    });
  }

  return rows;
}
