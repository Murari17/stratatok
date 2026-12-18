/**
 * StrataTok Reproducible Scaling, Ablation & 10k-String Fuzzing CLI
 *
 * Usage:
 *   npx --yes tsx eval/run_ablation.ts --vocabs 2048,16384,65536,100000 --seed 1337 --fuzz 10000
 *   npx --yes tsx eval/run_ablation.ts --vocabs 2048,16384,65536,100000 --seed 1337 --fuzz 10000 --json
 */
import {
  DEFAULT_TOKENIZER_CONFIG,
  alignVocabSize,
  trainTwoStageTokenizer,
  trainVanillaBpeBaseline,
} from '../src/tokenizer/trainer';
import { StrataTokCodec } from '../src/tokenizer/codec';
import { getBuiltInCorpus, prepareDeduplicatedCorpus } from '../src/tokenizer/corpus';
import {
  CANONICAL_BPT_DEFINITION,
  auditStage2MergesOnTest,
  computeEmbeddingCost,
  evaluateCodecLive,
  runLiveBudgetAblation,
  runNumericModeAblation,
} from './evaluator';
import { runRoundTripFuzzer } from './fuzz_roundtrip';
import { compareAgainstBaselinesLive } from './baselineComparators';
import { LIVE_EVAL_SAMPLES } from './benchmarkData';

interface CliArgs {
  vocabs: number[];
  seed: number;
  fuzzCount: number;
  dModel: number;
  json: boolean;
}

function parseArgs(argv: string[]): CliArgs {
  let vocabs = [2048, 16384, 65536, 100000];
  let seed = 1337;
  let fuzzCount = 10000;
  let dModel = 768;
  let json = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--vocabs' && argv[i + 1]) {
      vocabs = argv[++i]
        .split(',')
        .map((v) => Number(v.trim()))
        .filter((v) => Number.isFinite(v) && v >= 512);
    } else if (arg === '--seed' && argv[i + 1]) {
      seed = Number(argv[++i]) || 1337;
    } else if (arg === '--fuzz' && argv[i + 1]) {
      fuzzCount = Math.max(0, Number(argv[++i]) || 0);
    } else if (arg === '--d-model' && argv[i + 1]) {
      dModel = Number(argv[++i]) || 768;
    } else if (arg === '--json') {
      json = true;
    }
  }

  return { vocabs, seed, fuzzCount, dModel, json };
}

function main(): void {
  const args = parseArgs(process.argv.slice(2));

  // Gate 1: Strict 3-way split leakage audit
  const prepared = prepareDeduplicatedCorpus(
    getBuiltInCorpus(),
    DEFAULT_TOKENIZER_CONFIG.domainWeights,
    args.seed
  );
  const leakage = prepared.stats.leakageAudit;
  if (!leakage.passed) {
    console.error('FATAL: Corpus leakage audit FAILED:', leakage);
    process.exit(1);
  }

  // Gate 2: Live matched-budget ablation (Vanilla BPE vs S1-Only vs S1+S2 Prune OFF vs Prune ON)
  // Run at Phase-1 local budget (1,536 merges => ~2,048 active vocab slots) on the strict Test split
  const localAblation = runLiveBudgetAblation(1536, args.seed);

  // Gate 2b: Stage 2 superword merge audit on held-out Test split (per-domain deltas + Top-20 fired)
  const stage2Audit = auditStage2MergesOnTest(1536, args.seed);

  // Gate 3: Scaling sweep across requested V in {2048, 16384, 65536, 100000}
  // Note: Phase 1 (37 Train / 9 Val / 6 Test) naturally saturates around ~1,849 merges;
  // larger V targets record both Phase-1 local saturation and exact Phase-2 V x d cost.
  const sweepRows = args.vocabs.map((requestedV) => {
    const alignedV = alignVocabSize(requestedV);
    const liveMergeBudget = Math.min(2048, Math.max(512, alignedV - 512));
    const artifact = trainTwoStageTokenizer({
      ...DEFAULT_TOKENIZER_CONFIG,
      name: `StrataTok-${Math.round(alignedV / 1000)}k`,
      targetVocabSize: alignedV,
      liveMergeBudget,
      seed: args.seed,
    });
    const codec = new StrataTokCodec(artifact);
    const evalSummary = evaluateCodecLive(codec);
    const emb = computeEmbeddingCost(alignedV, args.dModel);
    return {
      requestedV,
      alignedV,
      gpuAligned128: alignedV % 128 === 0,
      learnedMerges: artifact.merges.length,
      stage1Merges: artifact.manifest.stage1Count,
      stage2Merges: artifact.manifest.stage2Count,
      prunedCount: artifact.prunedTokens.length,
      overallBpt: evalSummary.overallBpt,
      proseBpt: evalSummary.domains.find((d) => d.domain === 'englishProse')?.bpt ?? 0,
      codeBpt: evalSummary.domains.find((d) => d.domain === 'codeStructured')?.bpt ?? 0,
      mathBpt: evalSummary.domains.find((d) => d.domain === 'mathLatex')?.bpt ?? 0,
      webBpt: evalSummary.domains.find((d) => d.domain === 'noisyWeb')?.bpt ?? 0,
      typoInflationPct: Number(((evalSummary.overallPerturbationInflation - 1) * 100).toFixed(1)),
      deadValTokens: evalSummary.deadTokenCountInActiveArtifact,
      glitchSurviving: evalSummary.glitchSurvivalCount,
      embeddingUntiedParamsM: Number((emb.untiedParams / 1e6).toFixed(1)),
      embeddingShare150MPct: emb.embeddingShareOf150MPct,
      stageThroughput: evalSummary.stageThroughput,
      tokenizerSha256: artifact.manifest.tokenizerSha256,
    };
  });

  // Gate 4: RTL-3 vs Single-Digit numeric ablation
  const rtl3Artifact = trainTwoStageTokenizer({
    ...DEFAULT_TOKENIZER_CONFIG,
    numberMode: 'rtl3',
    seed: args.seed,
  });
  const singleArtifact = trainTwoStageTokenizer({
    ...DEFAULT_TOKENIZER_CONFIG,
    numberMode: 'single',
    seed: args.seed,
  });
  const rtl3Codec = new StrataTokCodec(rtl3Artifact);
  const singleCodec = new StrataTokCodec(singleArtifact);
  const numericAblation = runNumericModeAblation(rtl3Codec, singleCodec);

  // Gate 5: Unmatched external reference check on combined held-out Test split
  const testCombined = Object.values(LIVE_EVAL_SAMPLES)
    .map((s) => s.clean)
    .join('\n');
  const activeTestIds = rtl3Codec.encodeIds(testCombined, false);
  const vanillaArtifact = trainVanillaBpeBaseline({
    liveMergeBudget: rtl3Artifact.config.liveMergeBudget,
    seed: args.seed,
  });
  const baselineCheck = compareAgainstBaselinesLive(
    testCombined,
    activeTestIds.length,
    new StrataTokCodec(vanillaArtifact)
  );

  // Gate 6: 10,000-string deterministic round-trip & spoof-immunity fuzzer
  const fuzzResult = runRoundTripFuzzer(rtl3Codec, args.fuzzCount, args.seed);

  const report = {
    phase: 'Phase 1 (Mechanics & Leakage-Free Harness: 37 Train / 9 Val / 6 Test)',
    metricDefinition: CANONICAL_BPT_DEFINITION,
    seed: args.seed,
    dModel: args.dModel,
    datasetManifestHash: prepared.stats.manifestHash,
    splits: {
      trainUniqueDocs: prepared.stats.trainDocs,
      valDocs: prepared.stats.valDocs,
      testDocs: prepared.stats.testDocs,
      exactDuplicatesRemoved: prepared.stats.exactDuplicatesRemoved,
      nearDuplicatesRemoved: prepared.stats.nearDuplicatesRemoved,
      domainByteShare: prepared.stats.domainByteShare,
    },
    leakageAudit: leakage,
    localAblation,
    stage2Audit,
    sweepRows,
    numericAblation,
    baselineCheck,
    fuzzResult,
  };

  if (args.json) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log('=== StrataTok Phase 1 (Mechanics & Leakage-Free Harness) Ablation & Fuzzing CLI ===');
    console.log(`Canonical Metric: ${CANONICAL_BPT_DEFINITION}`);
    console.log(`Seed: ${args.seed} | Manifest SHA-256: ${prepared.stats.manifestHash}`);
    console.log(
      `Phase-1 Splits: Train=${prepared.stats.trainDocs} | Val=${prepared.stats.valDocs} | Test=${prepared.stats.testDocs} | Dedup removed=${prepared.stats.exactDuplicatesRemoved} exact, ${prepared.stats.nearDuplicatesRemoved} near`
    );
    console.log(
      `Leakage Audit: PASS (SHA-256 overlaps: 0/0/0 | 8-gram overlaps w/ Test: ${leakage.sharedEightGramsWithTest} | Forbidden fixtures: ${leakage.forbiddenFixtureHitsInTrainOrVal} | Synthetic Glitch Canary in Val/Test: ${leakage.glitchCanaryHitsInVal}/${leakage.glitchCanaryHitsInTest})\n`
    );

    console.log(
      '--- 1. Phase-1 Same-Budget Matched-Train Ablation (Held-Out Test Split, Budget = 1,536 merges; BPT ↑ higher = better) ---'
    );
    console.table(
      localAblation.map((r) => ({
        Arm: r.label,
        Vocab: r.activeVocabSize,
        Merges: `${r.stage1Merges}+${r.stage2Merges}`,
        Pruned: r.prunedCount,
        Glitch: r.glitchSurviving,
        'OverallBPT(↑)': r.overallBpt,
        'Prose(↑)': r.proseBpt,
        'Code(↑)': r.codeBpt,
        'Math(↑)': r.mathBpt,
        'Web(↑)': r.webBpt,
        'Typo+%': `${r.typoInflationPct}%`,
        'EncMB/s': r.encodeMBs,
      }))
    );

    console.log(
      '\n--- 1b. Stage 2 Superword Audit on Held-Out Test Split (Per-Domain S1-Only vs S1-Base vs S1+S2) ---'
    );
    console.log(
      `S1-only (V=${stage2Audit.s1OnlyVocab}): ${stage2Audit.overallS1OnlyBpt} BPT (↑) | ` +
        `S1-base (V=${stage2Audit.s1BaseVocab}): ${stage2Audit.overallS1BaseBpt} BPT (↑) | ` +
        `S1+S2 (V=${stage2Audit.s1s2Vocab}, ${stage2Audit.totalStage2VocabMerges} S2 merges): ${stage2Audit.overallS1S2Bpt} BPT (↑) | ` +
        `Reconciliation: ${stage2Audit.totalGrossTokensSaved} Gross S2 Saved (vs S1-base) - ${stage2Audit.s1BudgetReallocationCost} S1 Realloc Cost = ${-stage2Audit.overallTokenDeltaVsS1Only} Net Saved (vs S1-only) | ` +
        `Active S2 fired: ${stage2Audit.uniqueStage2FiredOnTest}/${stage2Audit.totalStage2VocabMerges} (${stage2Audit.totalStage2FiresOnTest} total fires)`
    );
    console.table(
      stage2Audit.domainDeltas.map((d) => ({
        Domain: d.domain,
        Bytes: d.utf8Bytes,
        S1OnlyTok: d.s1OnlyTokens,
        S1BaseTok: d.s1BaseTokens,
        S1S2Tok: d.s1s2Tokens,
        'DeltaTok(S1S2-S1Only)': d.tokenDeltaVsS1Only,
        'DeltaTok(S1S2-S1Base)': d.tokenDeltaVsS1Base,
        'S1OnlyBPT(↑)': d.s1OnlyBpt,
        'S1S2BPT(↑)': d.s1s2Bpt,
        'DeltaBPT(↑)': d.bptDeltaVsS1Only,
        S2Fires: d.stage2FiresInDomain,
      }))
    );

    console.log('\n--- 1c. Top-20 Stage 2 Superwords Fired on Held-Out Test Split (Exact In-Context Gross Savings vs S1-Base) ---');
    console.table(
      stage2Audit.topFiredMerges.map((m) => ({
        Rank: m.rank,
        TokenId: m.tokenId,
        Superword: m.display,
        Bytes: m.byteLen,
        PMI: m.pmi,
        TestFires: m.testFiresTotal,
        S1Subwords: m.s1SubwordsReplaced,
        GrossTokSaved: m.grossTokensSaved,
        BytesCov: m.bytesCovered,
        Prose: m.firesProse,
        Code: m.firesCode,
        Math: m.firesMath,
        Web: m.firesWeb,
      }))
    );

    console.log(
      '\n--- 2. Vocabulary Sweep (V in {2048, 16384, 65536, 100000}) & Embedding Tax (d=' +
        args.dModel +
        ') ---'
    );
    console.table(
      sweepRows.map((r) => ({
        TargetV: r.alignedV,
        'Mod128=0': r.gpuAligned128,
        LocalMerges: r.learnedMerges,
        'OverallBPT(↑)': r.overallBpt,
        'EmbParams(2Vd)': `${r.embeddingUntiedParamsM}M`,
        'EmbShare(150M)': `${r.embeddingShare150MPct}%`,
        'PreTokMB/s': r.stageThroughput.preTokenizeMBs,
        'S1MB/s': r.stageThroughput.stage1MBs,
        'S2MB/s': r.stageThroughput.stage2MBs,
        'DecMB/s': r.stageThroughput.decodeMBs,
      }))
    );

    console.log('\n--- 3. Numeric Mode Ablation (rtl3 vs single; BPT ↑ higher = better) ---');
    console.table(
      numericAblation.map((r) => ({
        Category: r.category,
        RTL3_Toks: r.rtl3Tokens,
        Single_Toks: r.singleTokens,
        'RTL3_BPT(↑)': r.rtl3Bpt,
        'Single_BPT(↑)': r.singleBpt,
        RoundTrip: r.roundTripBothValid ? 'PASS' : 'FAIL',
      }))
    );

    console.log(
      '\n--- 4. Held-Out Test Comparator (Matched-V vs Unmatched-Budget References; DeltaTok = Active - Ref, <0 = Active fewer) ---'
    );
    console.table(
      baselineCheck.map((b) => ({
        Comparator: b.label,
        BudgetClass: b.budgetTag,
        Vocab: b.vocabSize,
        Tokens: b.tokens,
        'BPT(↑)': b.bytesPerToken,
        'DeltaTok(Active-Ref)': b.deltaTokensVsActive,
        'DeltaBPT(Active-Ref)': b.deltaBptVsActive,
      }))
    );

    console.log('\n--- 5. Deterministic UTF-8 Round-Trip & Spoof Fuzzer ---');
    console.log(
      `Fuzz Result: ${fuzzResult.passedStrings}/${fuzzResult.totalStrings} PASS | ` +
        `Spoof attempts: ${fuzzResult.spoofAttemptsTested} (Leaks: ${fuzzResult.spoofLeaksDetected}) | ` +
        `Bytes fuzzed: ${fuzzResult.totalBytesFuzzed.toLocaleString()} B | Elapsed: ${fuzzResult.elapsedMs} ms`
    );
  }

  if (fuzzResult.failedStrings > 0 || fuzzResult.spoofLeaksDetected > 0) {
    console.error('FATAL: Round-trip or spoof-immunity fuzz gate FAILED:', fuzzResult.firstFailure);
    process.exit(1);
  }
}

main();
