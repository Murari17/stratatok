import type { NumberMode, PreToken, PreTokenCategory } from './types';
import { splitSpecialSegments } from './specialTokens';

const textEncoder = new TextEncoder();

const CONTRACTIONS = new Set([
  "'s", "'t", "'re", "'ve", "'m", "'ll", "'d",
  "'S", "'T", "'RE", "'VE", "'M", "'LL", "'D",
  '\u2019s', '\u2019t', '\u2019re', '\u2019ve', '\u2019m', '\u2019ll', '\u2019d',
  '\u2019S', '\u2019T', '\u2019RE', '\u2019VE', '\u2019M', '\u2019LL', '\u2019D',
]);

const MULTI_CHAR_OPERATORS = [
  '===', '!==', '...', '<<=', '>>=', '**=', '//=',
  '==', '!=', '<=', '>=', '=>', '->', '::', '&&', '||',
  '<<', '>>', '**', '//', '/*', '*/', '+=', '-=', '*=', '/=', '%=', '\\\\', '$$',
];

function isAsciiLetter(code: number): boolean {
  return (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
}

function isAsciiDigit(code: number): boolean {
  return code >= 48 && code <= 57;
}

function isAsciiPunct(code: number): boolean {
  return (
    (code >= 33 && code <= 47) ||
    (code >= 58 && code <= 64) ||
    (code >= 91 && code <= 96) ||
    (code >= 123 && code <= 126)
  );
}

/**
 * Splits an ASCII digit run into strict RTL 3-digit chunks (for integers) or
 * LTR 3-digit chunks (for fractional digits after a decimal point), or single digits.
 */
export function chunkDigits(
  digits: string,
  mode: NumberMode,
  isFractional: boolean
): string[] {
  if (mode === 'single') {
    const out: string[] = [];
    for (let i = 0; i < digits.length; i++) out.push(digits[i]);
    return out;
  }

  if (digits.length <= 3) return [digits];

  const out: string[] = [];
  if (isFractional) {
    // Left-to-right 3-digit grouping after decimal point aligns 10^-1, 10^-2, 10^-3 symmetrically
    for (let i = 0; i < digits.length; i += 3) {
      out.push(digits.slice(i, i + 3));
    }
    return out;
  }

  // Right-to-left 3-digit grouping for integer part: 1234 -> ["1", "234"], 1000000 -> ["1", "000", "000"]
  const lead = digits.length % 3;
  let idx = 0;
  if (lead > 0) {
    out.push(digits.slice(0, lead));
    idx = lead;
  }
  while (idx < digits.length) {
    out.push(digits.slice(idx, idx + 3));
    idx += 3;
  }
  return out;
}

function matchContractionAt(text: string, pos: number): number {
  const ch = text[pos];
  if (ch !== "'" && ch !== '\u2019') return 0;
  // Check 3-char first ('re, 've, 'll), then 2-char ('s, 't, 'm, 'd)
  for (const len of [3, 2]) {
    if (pos + len <= text.length) {
      const sub = text.slice(pos, pos + len);
      if (CONTRACTIONS.has(sub)) {
        // Ensure contraction isn't immediately followed by another ASCII letter (e.g. O'Connor)
        const nextCode = pos + len < text.length ? text.charCodeAt(pos + len) : -1;
        if (!isAsciiLetter(nextCode)) {
          return len;
        }
      }
    }
  }
  return 0;
}

function matchOperatorAt(text: string, pos: number): number {
  for (let i = 0; i < MULTI_CHAR_OPERATORS.length; i++) {
    const op = MULTI_CHAR_OPERATORS[i];
    if (text.startsWith(op, pos)) return op.length;
  }
  return 0;
}

/**
 * Deterministic linear-time Finite-State Pre-Tokenizer.
 * Guarantees:
 * - Zero NFKC/NFKD lossy folding
 * - Exact concatenation invariance: spans.map(s => s.text).join('') === input
 * - Explicit CRLF/LF preservation
 * - Explicit line-start indentation spans (spaces chunked cleanly by 4s up to 16, tabs up to 8)
 * - Strict RTL 3-digit or single-digit numbers
 * - Clean English contraction & LaTeX command isolation
 */
export function preTokenize(
  input: string,
  options: { numberMode?: NumberMode; allowSpecial?: boolean } = {}
): PreToken[] {
  const numberMode: NumberMode = options.numberMode ?? 'rtl3';
  const allowSpecial: boolean = options.allowSpecial ?? false;

  if (input.length === 0) return [];

  const segments = splitSpecialSegments(input, allowSpecial);
  const result: PreToken[] = [];
  let byteCursor = 0;

  const pushSpan = (text: string, category: PreTokenCategory, charStart: number) => {
    const bytes = textEncoder.encode(text);
    result.push({
      text,
      bytes,
      category,
      charStart,
      charEnd: charStart + text.length,
      byteStart: byteCursor,
      byteEnd: byteCursor + bytes.length,
    });
    byteCursor += bytes.length;
  };

  for (const seg of segments) {
    if (seg.isSpecial) {
      pushSpan(seg.text, 'SPECIAL', seg.charStart);
      continue;
    }

    const s = seg.text;
    const baseOffset = seg.charStart;
    let i = 0;
    let atLineStart = seg.charStart === 0 || input.charCodeAt(seg.charStart - 1) === 10 || input.charCodeAt(seg.charStart - 1) === 13;

    while (i < s.length) {
      const code = s.charCodeAt(i);

      // 1. Atomic CRLF / LF / CR line terminators
      if (code === 13 /* \r */) {
        if (i + 1 < s.length && s.charCodeAt(i + 1) === 10 /* \n */) {
          pushSpan('\r\n', 'NEWLINE', baseOffset + i);
          i += 2;
        } else {
          pushSpan('\r', 'NEWLINE', baseOffset + i);
          i += 1;
        }
        atLineStart = true;
        continue;
      }
      if (code === 10 /* \n */) {
        pushSpan('\n', 'NEWLINE', baseOffset + i);
        i += 1;
        atLineStart = true;
        continue;
      }

      // 2. Explicit line-start indentation runs (never fused with following words!)
      if (atLineStart && (code === 32 /* space */ || code === 9 /* tab */)) {
        if (code === 32) {
          let j = i;
          while (j < s.length && s.charCodeAt(j) === 32) j++;
          let rem = j - i;
          let pos = i;
          // Emit clean 16, 8, 4-space indentation chunks first, then remainder
          while (rem > 0) {
            let take = rem;
            if (rem >= 16) take = 16;
            else if (rem >= 12) take = 12;
            else if (rem >= 8) take = 8;
            else if (rem >= 4) take = 4;
            pushSpan(s.slice(pos, pos + take), 'INDENT_SPACE', baseOffset + pos);
            pos += take;
            rem -= take;
          }
          i = j;
          // Remain atLineStart=true only if next char is tab (mixed indent), otherwise false
          atLineStart = i < s.length && s.charCodeAt(i) === 9;
          continue;
        } else {
          let j = i;
          while (j < s.length && s.charCodeAt(j) === 9 && j - i < 8) j++;
          pushSpan(s.slice(i, j), 'INDENT_TAB', baseOffset + i);
          i = j;
          atLineStart = i < s.length && (s.charCodeAt(i) === 32 || s.charCodeAt(i) === 9);
          continue;
        }
      }

      atLineStart = false;

      // 3. Inline single space attached to alphabetic word (only when NOT followed by another space/newline)
      if (code === 32) {
        if (i + 1 < s.length && isAsciiLetter(s.charCodeAt(i + 1))) {
          let j = i + 1;
          while (j < s.length && isAsciiLetter(s.charCodeAt(j))) j++;
          pushSpan(s.slice(i, j), 'WORD', baseOffset + i);
          i = j;
          continue;
        }
        // Contiguous mid-line spaces (bounded to 16)
        let j = i;
        while (j < s.length && s.charCodeAt(j) === 32 && j - i < 16) j++;
        pushSpan(s.slice(i, j), 'SPACE', baseOffset + i);
        i = j;
        continue;
      }

      // 4. Inline tabs
      if (code === 9) {
        let j = i;
        while (j < s.length && s.charCodeAt(j) === 9 && j - i < 8) j++;
        pushSpan(s.slice(i, j), 'INDENT_TAB', baseOffset + i);
        i = j;
        continue;
      }

      // 5. English contractions ('s, 't, 're, 've, 'm, 'll, 'd and curly U+2019 equivalents)
      const contractionLen = matchContractionAt(s, i);
      if (contractionLen > 0) {
        pushSpan(s.slice(i, i + contractionLen), 'CONTRACTION', baseOffset + i);
        i += contractionLen;
        continue;
      }

      // Standalone typographic right single quote / apostrophe U+2019 (e.g. O’Connor, users’)
      if (code === 0x2019) {
        pushSpan('\u2019', 'PUNCT', baseOffset + i);
        i += 1;
        continue;
      }

      // 6. LaTeX command stems (\frac, \alpha, \begin, \mathbb)
      if (code === 92 /* '\\' */ && i + 1 < s.length && isAsciiLetter(s.charCodeAt(i + 1))) {
        let j = i + 1;
        while (j < s.length && isAsciiLetter(s.charCodeAt(j))) j++;
        pushSpan(s.slice(i, j), 'LATEX', baseOffset + i);
        i = j;
        continue;
      }

      // 7. ASCII Alphabetic words (contiguous, no merging into digits/underscores)
      if (isAsciiLetter(code)) {
        let j = i + 1;
        while (j < s.length && isAsciiLetter(s.charCodeAt(j))) j++;
        pushSpan(s.slice(i, j), 'WORD', baseOffset + i);
        i = j;
        continue;
      }

      // 8. Numbers: strict RTL 3-digit (integer) / LTR 3-digit (fractional) or single-digit
      if (isAsciiDigit(code)) {
        let j = i + 1;
        while (j < s.length && isAsciiDigit(s.charCodeAt(j))) j++;
        // Check if immediately preceded by '.' after a digit (decimal fraction)
        const prevIsDot = i > 0 && s.charCodeAt(i - 1) === 46;
        const prevPrevIsDigit = i > 1 && isAsciiDigit(s.charCodeAt(i - 2));
        const isFractional = prevIsDot && prevPrevIsDigit;

        const chunks = chunkDigits(s.slice(i, j), numberMode, isFractional);
        let pos = i;
        for (const chunk of chunks) {
          pushSpan(chunk, 'NUMBER', baseOffset + pos);
          pos += chunk.length;
        }
        i = j;
        continue;
      }

      // 9. Multi-character programming / math operators
      const opLen = matchOperatorAt(s, i);
      if (opLen > 0) {
        pushSpan(s.slice(i, i + opLen), 'OPERATOR', baseOffset + i);
        i += opLen;
        continue;
      }

      // 10. Bounded ASCII punctuation clusters
      if (isAsciiPunct(code)) {
        // Homogeneous repeated punctuation (e.g. "--------", "????") chunked up to 8
        if (i + 1 < s.length && s.charCodeAt(i + 1) === code) {
          let j = i + 1;
          while (j < s.length && s.charCodeAt(j) === code && j - i < 8) j++;
          pushSpan(s.slice(i, j), 'PUNCT', baseOffset + i);
          i = j;
          continue;
        }
        pushSpan(s[i], 'PUNCT', baseOffset + i);
        i += 1;
        continue;
      }

      // 11. Control characters (0x00-0x1F except \r\n\t, or 0x7F)
      if (code < 128) {
        pushSpan(s[i], 'UNICODE', baseOffset + i);
        i += 1;
        continue;
      }

      // 12. Non-ASCII UTF-8 / Unicode / Emoji ZWJ cluster (strictly bounded <= 32 bytes, codepoint-safe)
      let j = i;
      let chunkBytes = 0;
      while (j < s.length && s.charCodeAt(j) >= 128) {
        const nextCode = s.charCodeAt(j);
        // Stop before a curly apostrophe (U+2019) so contractions or quotes stay isolated
        if (j > i && (nextCode === 0x2019 || matchContractionAt(s, j) > 0)) break;
        const cp = s.codePointAt(j)!;
        const charLen = cp > 0xffff ? 2 : 1;
        const utf8Len = cp <= 0x7ff ? 2 : cp <= 0xffff ? 3 : 4;
        if (chunkBytes > 0 && chunkBytes + utf8Len > 32) break;
        j += charLen;
        chunkBytes += utf8Len;
      }
      pushSpan(s.slice(i, j), 'UNICODE', baseOffset + i);
      i = j;
    }
  }

  return result;
}
