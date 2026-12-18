export type NumberMode = 'rtl3' | 'single';

export type PreTokenCategory =
  | 'SPECIAL'
  | 'NEWLINE'
  | 'INDENT_SPACE'
  | 'INDENT_TAB'
  | 'NUMBER'
  | 'CONTRACTION'
  | 'LATEX'
  | 'WORD'
  | 'SPACE'
  | 'OPERATOR'
  | 'PUNCT'
  | 'UNICODE';

export interface PreToken {
  text: string;
  bytes: Uint8Array;
  category: PreTokenCategory;
  charStart: number;
  charEnd: number;
  byteStart: number;
  byteEnd: number;
}

export type SpecialChannel = 'chat' | 'reasoning' | 'fim' | 'tool' | 'reserved';

export interface SpecialTokenDef {
  id: number;
  token: string;
  channel: SpecialChannel;
  description: string;
}

export type TokenOrigin = 'byte' | 'special' | 'stage1_subword' | 'stage2_superword';

export interface MergeRule {
  id: number;
  leftId: number;
  rightId: number;
  stage: 1 | 2;
  bytes: number[]; // raw UTF-8 byte sequence
  display: string;
  trainCount: number;
  valCount: number;
  dispersionEntropy: number;
  pmi?: number;
}

export interface PrunedTokenRecord {
  candidateDisplay: string;
  stage: 1 | 2;
  reason: 'dead_slot' | 'entropy_collapse' | 'train_val_drift' | 'cascade_dependency';
  trainCount: number;
  valCount: number;
  dispersionEntropy: number;
  driftRatio: number;
}

export interface DomainMixWeights {
  englishProse: number;     // default 0.65
  codeStructured: number;   // default 0.20
  mathLatex: number;        // default 0.10
  conversationalEdge: number; // default 0.05
}

export interface PruningConfig {
  oversampleFactor: number;    // default 1.08
  minValCount: number;         // minimum held-out validation count
  minDispersionEntropy: number; // normalized [0, 1] shard entropy floor, default 0.25
  maxTrainValDrift: number;    // max (f_train + eps)/(f_val + eps), default 25.0
  validationShards: number;    // number of validation shards for entropy, default 8
}

export interface TokenizerConfig {
  name: string;
  targetVocabSize: number;     // production aligned target: 2048 | 16384 | 65536 | 100096 | 128000
  liveMergeBudget: number;     // local merge steps trained on bundled/streamed corpus
  stage1Ratio: number;         // default 0.86 (86% subword, 14% superword)
  numberMode: NumberMode;      // 'rtl3' | 'single'
  maxSubwordBytes: number;     // default 16
  maxSuperwordBytes: number;   // default 24
  minStage1Freq: number;       // default 2
  minStage2Freq: number;       // default 3
  minStage2Pmi: number;        // default 1.25 bits
  allowCrossNewlineSuperwords: boolean; // default false: forbid fusing across newline boundaries
  enableStage2?: boolean;      // default true; false for Stage-1-only / vanilla BPE ablations
  enablePruning?: boolean;     // default true; false for pruning OFF ablations
  vanillaBpeMode?: boolean;    // default false; true for matched-budget vanilla single-stage BPE baseline
  seed: number;                // deterministic PRNG seed
  domainWeights: DomainMixWeights;
  pruning: PruningConfig;
}

export type DatasetSplit = 'train' | 'val' | 'test';

export interface CorpusDocument {
  id: string;
  domain: keyof DomainMixWeights;
  source: string;
  split?: DatasetSplit;
  text: string;
}

export interface LeakageAuditReport {
  sharedSha256TrainVal: number;
  sharedSha256TrainTest: number;
  sharedSha256ValTest: number;
  sharedEightGramsWithTest: number;
  forbiddenFixtureHitsInTrainOrVal: number;
  glitchCanaryHitsInVal: number;
  glitchCanaryHitsInTest: number;
  trainDocHashes: number;
  valDocHashes: number;
  testDocHashes: number;
  passed: boolean;
}

export interface DeduplicationStats {
  inputDocs: number;
  exactDuplicatesRemoved: number;
  nearDuplicatesRemoved: number;
  retainedDocs: number;
  trainDocs: number;
  valDocs: number;
  testDocs: number;
  totalBytesRetained: number;
  domainByteShare: Record<keyof DomainMixWeights, number>;
  manifestHash: string;
  leakageAudit: LeakageAuditReport;
}

export interface StageThroughputBreakdown {
  totalBytes: number;
  totalTokens: number;
  iterations: number;
  preTokenizeMs: number;
  stage1Ms: number;
  stage2Ms: number;
  totalEncodeMs: number;
  decodeMs: number;
  preTokenizeMBs: number;
  stage1MBs: number;
  stage2MBs: number;
  encodeMBs: number;
  decodeMBs: number;
  encodeTokensPerSec: number;
  decodeTokensPerSec: number;
  preTokenizePct: number;
  stage1Pct: number;
  stage2Pct: number;
}

export interface TrainingStageTelemetry {
  stage: 1 | 2;
  mergesRequested: number;
  mergesLearned: number;
  durationMs: number;
  topMerges: Array<{ display: string; count: number; pmi?: number }>;
}

export interface ArtifactIntegrityCheck {
  requestedMergeBudget: number;
  learnedMergeCount: number;
  vocabAligned128: boolean;
  danglingParentRefs: number;
  hfJsonMergeTableMatch: boolean;
  zeroDeadActiveSlots: boolean;
  passed: boolean;
}

export interface ReproducibilityManifest {
  configSnapshot: TokenizerConfig;
  seed: number;
  datasetManifestHash: string;
  tokenizerSha256: string;
  trainedAtIso: string;
  vocabAlignmentMod128: number;
  activeVocabSize: number;
  stage1Count: number;
  stage2Count: number;
  prunedCount: number;
  integrity: ArtifactIntegrityCheck;
}

export interface TrainedTokenizerArtifact {
  config: TokenizerConfig;
  specialTokens: SpecialTokenDef[];
  merges: MergeRule[];
  prunedTokens: PrunedTokenRecord[];
  dedupStats: DeduplicationStats;
  telemetry: TrainingStageTelemetry[];
  manifest: ReproducibilityManifest;
  hfJson: HuggingFaceTokenizerJson;
}

export interface EncodedTokenDetail {
  id: number;
  origin: TokenOrigin;
  text: string;
  bytes: number[];
  hex: string;
  preTokenCategory: PreTokenCategory;
  stage?: 1 | 2;
}

export interface EncodingResult {
  input: string;
  allowSpecial: boolean;
  ids: number[];
  tokens: EncodedTokenDetail[];
  preTokens: PreToken[];
  utf8ByteLength: number;
  charLength: number;
  bytesPerToken: number;
  charsPerToken: number;
  roundTripValid: boolean;
  decoded: string;
  encodeMs: number;
  decodeMs: number;
  encodeUs: number;
  decodeUs: number;
  stageBreakdown: {
    byte: number;
    special: number;
    stage1: number;
    stage2: number;
  };
}

export interface HuggingFaceTokenizerJson {
  version: string;
  truncation: null;
  padding: null;
  added_tokens: Array<{
    id: number;
    content: string;
    single_word: boolean;
    lstrip: boolean;
    rstrip: boolean;
    normalized: boolean;
    special: boolean;
  }>;
  normalizer: null;
  pre_tokenizer: {
    type: string;
    number_mode: NumberMode;
    explicit_indentation: boolean;
    non_destructive_utf8: boolean;
  };
  post_processor: null;
  decoder: {
    type: string;
    fallback: string;
  };
  model: {
    type: string;
    byte_fallback: boolean;
    unk_token: null;
    vocab: Record<string, number>;
    merges: string[];
    stage2_start_id: number;
  };
  stratatok_metadata: {
    target_vocab_size: number;
    alignment_mod_128: number;
    dataset_manifest_hash: string;
    seed: number;
  };
}
