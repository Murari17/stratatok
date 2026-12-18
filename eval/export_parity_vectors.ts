/**
 * Exports a deterministic StrataTok `tokenizer.json` artifact plus all 10,000 exact
 * fuzzer test vectors (`input`, `ts_ids`, `ts_decoded`, `is_spoof_test`) from
 * `eval/fuzz_roundtrip.ts` so `eval/verify_rust_parity.py` can verify 100% bit-exact
 * token-ID & UTF-8 parity between the TypeScript reference codec and `crates/stratatok-core`.
 *
 * Usage:
 *   npx --yes tsx eval/export_parity_vectors.ts --out /tmp/stratatok_parity --count 10000 --seed 1337
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import { DEFAULT_TOKENIZER_CONFIG, trainTwoStageTokenizer } from '../src/tokenizer/trainer';
import { StrataTokCodec } from '../src/tokenizer/codec';
import { createPrng } from '../src/tokenizer/corpus';
import { generateFuzzString } from './fuzz_roundtrip';
import { ADVERSARIAL_CASES } from '../src/tokenizer/adversarial';
import type { NumberMode } from '../src/tokenizer/types';

interface ExportArgs {
  outDir: string;
  count: number;
  seed: number;
  numberMode: NumberMode;
}

function parseArgs(argv: string[]): ExportArgs {
  let outDir = '/tmp/stratatok_parity';
  let count = 10_000;
  let seed = 1337;
  let numberMode: NumberMode = 'rtl3';

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--out' && argv[i + 1]) {
      outDir = argv[++i];
    } else if (arg === '--count' && argv[i + 1]) {
      count = Math.max(1, Number(argv[++i]) || 10_000);
    } else if (arg === '--seed' && argv[i + 1]) {
      seed = Number(argv[++i]) || 1337;
    } else if (arg === '--number-mode' && argv[i + 1]) {
      const m = argv[++i];
      numberMode = m === 'single' ? 'single' : 'rtl3';
    }
  }

  return { outDir, count, seed, numberMode };
}

function main(): void {
  const args = parseArgs(process.argv.slice(2));
  fs.mkdirSync(args.outDir, { recursive: true });

  const artifact = trainTwoStageTokenizer({
    ...DEFAULT_TOKENIZER_CONFIG,
    seed: args.seed,
    numberMode: args.numberMode,
  });
  const codec = new StrataTokCodec(artifact);

  const tokenizerPath = path.join(args.outDir, 'tokenizer.json');
  const vectorsPath = path.join(args.outDir, 'parity_vectors.jsonl');

  fs.writeFileSync(tokenizerPath, JSON.stringify(artifact.hfJson, null, 2), 'utf-8');

  const encoder = new TextEncoder();
  const lines: string[] = [];
  let totalBytes = 0;
  let totalTokens = 0;

  const t0 = performance.now();

  // 1. Include all 16 adversarial edge cases first (both allowSpecial=false and true where applicable)
  for (const adv of ADVERSARIAL_CASES) {
    const allowSpecial = Boolean(adv.allowSpecial);
    const ids = codec.encodeIds(adv.input, allowSpecial);
    const decoded = codec.decode(ids);
    if (decoded !== adv.input) {
      throw new Error(`TS reference failed round-trip on adversarial case ${adv.id}`);
    }
    totalBytes += encoder.encode(adv.input).length;
    totalTokens += ids.length;
    lines.push(
      JSON.stringify({
        kind: 'adversarial',
        id: adv.id,
        allow_special: allowSpecial,
        is_spoof_test: !allowSpecial && adv.input.includes('<|'),
        input: adv.input,
        ts_ids: ids,
      })
    );
  }

  // 2. Include exact deterministic 10,000-string fuzzer corpus (same seed XOR as runRoundTripFuzzer)
  const rng = createPrng(args.seed ^ 0x9e3779b9);
  for (let i = 0; i < args.count; i++) {
    const { text, isSpoofTest } = generateFuzzString(rng, i);
    const ids = codec.encodeIds(text, false);
    const decoded = codec.decode(ids);
    if (decoded !== text) {
      throw new Error(`TS reference failed round-trip at fuzz index ${i}`);
    }
    totalBytes += encoder.encode(text).length;
    totalTokens += ids.length;
    lines.push(
      JSON.stringify({
        kind: 'fuzz',
        index: i,
        allow_special: false,
        is_spoof_test: isSpoofTest,
        input: text,
        ts_ids: ids,
      })
    );
  }

  const tsElapsedMs = Number((performance.now() - t0).toFixed(2));
  fs.writeFileSync(vectorsPath, lines.join('\n') + '\n', 'utf-8');

  const meta = {
    seed: args.seed,
    number_mode: args.numberMode,
    tokenizer_path: tokenizerPath,
    vectors_path: vectorsPath,
    tokenizer_sha256: artifact.manifest.tokenizerSha256,
    active_vocab_size: artifact.manifest.activeVocabSize,
    stage1_merges: artifact.manifest.stage1Count,
    stage2_merges: artifact.manifest.stage2Count,
    adversarial_count: ADVERSARIAL_CASES.length,
    fuzz_count: args.count,
    total_cases: lines.length,
    total_utf8_bytes: totalBytes,
    total_tokens: totalTokens,
    ts_encode_decode_ms: tsElapsedMs,
    ts_throughput_mbs: Number(((totalBytes / (1024 * 1024)) / Math.max(0.001, tsElapsedMs / 1000)).toFixed(2)),
  };

  console.log(JSON.stringify(meta, null, 2));
}

main();
