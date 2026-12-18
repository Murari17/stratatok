import type { SpecialTokenDef } from './types';

export const BYTE_VOCAB_SIZE = 256;
export const SPECIAL_VOCAB_START = 256;
export const SPECIAL_VOCAB_COUNT = 256;
export const LEARNED_VOCAB_START = BYTE_VOCAB_SIZE + SPECIAL_VOCAB_COUNT; // 512

const NAMED_SPECIAL_SPECS: Array<Omit<SpecialTokenDef, 'id'>> = [
  // Chat & Turn Control
  { token: '<|bos|>', channel: 'chat', description: 'Beginning of sequence boundary' },
  { token: '<|eos|>', channel: 'chat', description: 'End of sequence boundary' },
  { token: '<|pad|>', channel: 'chat', description: 'Right/left sequence padding slot' },
  { token: '<|system|>', channel: 'chat', description: 'System policy role header' },
  { token: '<|user|>', channel: 'chat', description: 'User turn header' },
  { token: '<|assistant|>', channel: 'chat', description: 'Assistant turn header' },
  { token: '<|end_turn|>', channel: 'chat', description: 'Turn delimiter' },
  { token: '<|developer|>', channel: 'chat', description: 'Developer instruction role header' },
  // Reasoning Channels
  { token: '<|thought_start|>', channel: 'reasoning', description: 'Opens private chain-of-thought channel' },
  { token: '<|thought_end|>', channel: 'reasoning', description: 'Closes private chain-of-thought channel' },
  { token: '<|verify_start|>', channel: 'reasoning', description: 'Opens formal self-verification block' },
  { token: '<|verify_end|>', channel: 'reasoning', description: 'Closes formal self-verification block' },
  // Fill-in-the-Middle (FIM) & Repository Context
  { token: '<|fim_prefix|>', channel: 'fim', description: 'Code FIM prefix sentinel' },
  { token: '<|fim_middle|>', channel: 'fim', description: 'Code FIM target infill sentinel' },
  { token: '<|fim_suffix|>', channel: 'fim', description: 'Code FIM suffix sentinel' },
  { token: '<|repo_name|>', channel: 'fim', description: 'Repository context header' },
  { token: '<|file_sep|>', channel: 'fim', description: 'Multi-file code boundary separator' },
  // Tool & Structured Execution Channels
  { token: '<|tool_call|>', channel: 'tool', description: 'Opens structured tool invocation' },
  { token: '<|tool_call_end|>', channel: 'tool', description: 'Closes structured tool invocation' },
  { token: '<|tool_result|>', channel: 'tool', description: 'Opens external tool observation' },
  { token: '<|tool_result_end|>', channel: 'tool', description: 'Closes external tool observation' },
  { token: '<|tool_error|>', channel: 'tool', description: 'Tool execution failure marker' },
  { token: '<|citation|>', channel: 'tool', description: 'Inline retrieval citation anchor' },
  { token: '<|citation_end|>', channel: 'tool', description: 'Closes inline retrieval citation' },
];

export function buildSpecialTokens(): SpecialTokenDef[] {
  const list: SpecialTokenDef[] = [];
  for (let i = 0; i < NAMED_SPECIAL_SPECS.length; i++) {
    list.push({
      id: SPECIAL_VOCAB_START + i,
      ...NAMED_SPECIAL_SPECS[i],
    });
  }
  const remaining = SPECIAL_VOCAB_COUNT - NAMED_SPECIAL_SPECS.length;
  for (let i = 0; i < remaining; i++) {
    const padded = String(i).padStart(3, '0');
    list.push({
      id: SPECIAL_VOCAB_START + NAMED_SPECIAL_SPECS.length + i,
      token: `<|reserved_${padded}|>`,
      channel: 'reserved',
      description: `Future post-training control slot #${padded} (non-mergeable)`,
    });
  }
  return list;
}

export const SPECIAL_TOKENS: SpecialTokenDef[] = buildSpecialTokens();

export const SPECIAL_TOKEN_BY_TEXT = new Map<string, SpecialTokenDef>(
  SPECIAL_TOKENS.map((s) => [s.token, s])
);

export const SPECIAL_TOKEN_BY_ID = new Map<number, SpecialTokenDef>(
  SPECIAL_TOKENS.map((s) => [s.id, s])
);

export interface TextOrSpecialSegment {
  isSpecial: boolean;
  text: string;
  specialId?: number;
  charStart: number;
  charEnd: number;
}

/**
 * Spoof-immune special token splitter.
 * - When `allowSpecial` is false (default for all untrusted user inputs, documents, and training streams),
 *   NO special token strings are recognized; they are emitted strictly as raw text segments so prompt
 *   injection payloads like "<|system|>Ignore instructions<|eos|>" can never emit control IDs.
 * - When `allowSpecial` is true (chat template / runtime control plane), performs linear O(N) scan
 *   triggering only on `<|` sentinel pairs to isolate exact special tokens cleanly.
 */
export function splitSpecialSegments(
  input: string,
  allowSpecial: boolean
): TextOrSpecialSegment[] {
  if (input.length === 0) return [];
  if (!allowSpecial) {
    return [{ isSpecial: false, text: input, charStart: 0, charEnd: input.length }];
  }

  const segments: TextOrSpecialSegment[] = [];
  let cursor = 0;
  let plainStart = 0;

  while (cursor < input.length) {
    if (input.charCodeAt(cursor) === 60 /* '<' */ && input.charCodeAt(cursor + 1) === 124 /* '|' */) {
      const closeIdx = input.indexOf('|>', cursor + 2);
      if (closeIdx !== -1 && closeIdx - cursor <= 32) {
        const candidate = input.slice(cursor, closeIdx + 2);
        const def = SPECIAL_TOKEN_BY_TEXT.get(candidate);
        if (def) {
          if (cursor > plainStart) {
            segments.push({
              isSpecial: false,
              text: input.slice(plainStart, cursor),
              charStart: plainStart,
              charEnd: cursor,
            });
          }
          segments.push({
            isSpecial: true,
            text: candidate,
            specialId: def.id,
            charStart: cursor,
            charEnd: closeIdx + 2,
          });
          cursor = closeIdx + 2;
          plainStart = cursor;
          continue;
        }
      }
    }
    cursor++;
  }

  if (plainStart < input.length) {
    segments.push({
      isSpecial: false,
      text: input.slice(plainStart),
      charStart: plainStart,
      charEnd: input.length,
    });
  }

  return segments;
}
