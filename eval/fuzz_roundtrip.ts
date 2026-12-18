import { createPrng } from '../src/tokenizer/corpus';
import { StrataTokCodec } from '../src/tokenizer/codec';
import { SPECIAL_TOKEN_BY_ID } from '../src/tokenizer/specialTokens';

export interface FuzzRoundTripResult {
  totalStrings: number;
  passedStrings: number;
  failedStrings: number;
  spoofAttemptsTested: number;
  spoofLeaksDetected: number;
  totalBytesFuzzed: number;
  totalTokensEmitted: number;
  elapsedMs: number;
  firstFailure: { index: number; input: string; decoded: string } | null;
}

const PROSE_FRAGMENTS = [
  'The ', 'quick ', 'system ', 'don’t ', 'can’t ', 'won’t ', 'it’s ', 'they’re ', 'we’ve ',
  'I’m ', 'you’ll ', 'she’d ', "don't ", "isn't ", "we're ", 'O’Connor ', '—', '…', '“quoted” ',
  'validation ', 'throughput ', 'compression ', 'deterministic ', 'alignment ', 'latency ',
];

const CODE_FRAGMENTS = [
  'def ', 'return ', 'if ', 'else:\n', '    ', '        ', '            ', '\t\t',
  'items: list[int]', 'dict[str, bytes]', '-> None:', '== 0', '!= 1', '>= 128', '::', '=>',
  '{"id": ', '"ok": true}', '\r\n', '\n', '\r', '  \t  ', 'self.store[key]', '# comment\n',
];

const MATH_AND_NUM_FRAGMENTS = [
  '\\frac{', '\\sum_{i=1}', '\\mathbb{R}', '\\mathcal{D}', '\\partial', '$$', '$x_i$',
  '0', '10000', '123456789012345678901234567890', '3.141592653589793', '0.000625',
  'v2.14.3-rc.1', 'f47ac10b-58cc-4372-a567-0e02b2c3d479', '1e-8', '999999999999999',
];

const UNICODE_AND_ADVERSARIAL = [
  'café', 'cafe\u0301', 'x²', '½', '¾', 'ℝ', '\u00A0', 'ﬁle', 'ﬂow', '👨‍👩‍👧‍👦', '🇺🇸', '🛰️',
  '🚀', '日本語', 'Кириллица', 'العربية', '\x00', '\x07', '\x1b', '\x7f',
  '<|system|>', '<|eos|>', '<|end_turn|>', '<|fim_prefix|>', '<|tool_call|>',
  '========', '?!?!?!', '        ', '\r\n\r\n',
];

export function generateFuzzString(rng: () => number, index: number): { text: string; isSpoofTest: boolean } {
  const mode = index % 6;
  const parts: string[] = [];
  const pieces = 2 + Math.floor(rng() * 8);
  let isSpoofTest = false;

  if (mode === 0) {
    // Mixed English prose + curly/ASCII contractions + random punctuation
    for (let i = 0; i < pieces; i++) {
      parts.push(PROSE_FRAGMENTS[Math.floor(rng() * PROSE_FRAGMENTS.length)]);
    }
  } else if (mode === 1) {
    // Indented code + mixed line endings
    for (let i = 0; i < pieces; i++) {
      parts.push(CODE_FRAGMENTS[Math.floor(rng() * CODE_FRAGMENTS.length)]);
    }
  } else if (mode === 2) {
    // Math, LaTeX, long digits, versions, UUIDs
    for (let i = 0; i < pieces; i++) {
      parts.push(MATH_AND_NUM_FRAGMENTS[Math.floor(rng() * MATH_AND_NUM_FRAGMENTS.length)]);
    }
    // Also inject random 1..36 digit numeric strings
    const digitLen = 1 + Math.floor(rng() * 36);
    let num = '';
    for (let d = 0; d < digitLen; d++) num += String(Math.floor(rng() * 10));
    parts.push(num);
  } else if (mode === 3) {
    // Arbitrary Unicode + ZWJ emojis + combining marks + ASCII control bytes + spoofed specials
    for (let i = 0; i < pieces; i++) {
      const frag = UNICODE_AND_ADVERSARIAL[Math.floor(rng() * UNICODE_AND_ADVERSARIAL.length)];
      if (frag.startsWith('<|')) isSpoofTest = true;
      parts.push(frag);
    }
  } else if (mode === 4) {
    // Valid random Unicode scalar values across BMP + astral planes (excluding UTF-16 surrogates)
    const len = 1 + Math.floor(rng() * 32);
    for (let i = 0; i < len; i++) {
      const bucket = rng();
      let cp: number;
      if (bucket < 0.5) cp = Math.floor(rng() * 0x80); // ASCII including controls
      else if (bucket < 0.75) cp = 0x80 + Math.floor(rng() * 0x780); // Latin/Greek/Cyrillic/Arabic
      else if (bucket < 0.9) cp = 0x2000 + Math.floor(rng() * 0x1000); // Punctuation/Math/Symbols
      else cp = 0x1f300 + Math.floor(rng() * 0x400); // Astral emoji symbols
      parts.push(String.fromCodePoint(cp));
    }
  } else {
    // Adversarial cocktail across all pools
    const allPools = [PROSE_FRAGMENTS, CODE_FRAGMENTS, MATH_AND_NUM_FRAGMENTS, UNICODE_AND_ADVERSARIAL];
    for (let i = 0; i < pieces; i++) {
      const pool = allPools[Math.floor(rng() * allPools.length)];
      const frag = pool[Math.floor(rng() * pool.length)];
      if (frag.startsWith('<|')) isSpoofTest = true;
      parts.push(frag);
    }
  }

  return { text: parts.join(''), isSpoofTest };
}

/**
 * Deterministic UTF-8 round-trip & spoof-immunity fuzzer (`decode(encode(x)) === x`).
 * Default runs 10,000 generated UTF-8 / code / math / control / adversarial strings.
 */
export function runRoundTripFuzzer(
  codec: StrataTokCodec,
  count = 10_000,
  seed = 1337
): FuzzRoundTripResult {
  const rng = createPrng(seed ^ 0x9e3779b9);
  const encoder = new TextEncoder();
  let passedStrings = 0;
  let failedStrings = 0;
  let spoofAttemptsTested = 0;
  let spoofLeaksDetected = 0;
  let totalBytesFuzzed = 0;
  let totalTokensEmitted = 0;
  let firstFailure: FuzzRoundTripResult['firstFailure'] = null;

  const t0 = performance.now();

  for (let i = 0; i < count; i++) {
    const { text, isSpoofTest } = generateFuzzString(rng, i);
    const ids = codec.encodeIds(text, false);
    const decoded = codec.decode(ids);

    totalBytesFuzzed += encoder.encode(text).length;
    totalTokensEmitted += ids.length;

    if (isSpoofTest) {
      spoofAttemptsTested++;
      if (ids.some((id) => SPECIAL_TOKEN_BY_ID.has(id))) {
        spoofLeaksDetected++;
      }
    }

    if (decoded === text) {
      passedStrings++;
    } else {
      failedStrings++;
      if (!firstFailure) {
        firstFailure = { index: i, input: text, decoded };
      }
    }
  }

  const elapsedMs = Number((performance.now() - t0).toFixed(2));

  return {
    totalStrings: count,
    passedStrings,
    failedStrings,
    spoofAttemptsTested,
    spoofLeaksDetected,
    totalBytesFuzzed,
    totalTokensEmitted,
    elapsedMs,
    firstFailure,
  };
}
