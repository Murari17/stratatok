import React, { useState } from 'react';
import { Play, Copy, Check, Download } from 'lucide-react';
import type { NumberMode, TokenizerConfig, TrainedTokenizerArtifact } from '../tokenizer/types';
import { alignVocabSize } from '../tokenizer/trainer';

interface TrainerViewProps {
  artifact: TrainedTokenizerArtifact;
  onRetrain: (nextConfig: Partial<TokenizerConfig>) => void;
  onExportArtifact: () => void;
}

const TARGET_VOCAB_PRESETS = [
  { label: '65,536 (512 × 128)', value: 65536, name: 'StrataTok-65k' },
  { label: '100,096 (782 × 128)', value: 100096, name: 'StrataTok-100k' },
  { label: '128,000 (1000 × 128)', value: 128000, name: 'StrataTok-128k' },
];

const PRUNE_REASON_LABELS: Record<string, string> = {
  dead_slot: 'Dead Slot (Val < min)',
  entropy_collapse: 'Glitch Burst (Entropy < τ)',
  train_val_drift: 'Train/Val Drift > τ',
  cascade_dependency: 'Parent Pruned (Cascade)',
};

export const TrainerView: React.FC<TrainerViewProps> = ({
  artifact,
  onRetrain,
  onExportArtifact,
}) => {
  const [targetVocabSize, setTargetVocabSize] = useState<number>(artifact.config.targetVocabSize);
  const [liveMergeBudget, setLiveMergeBudget] = useState<number>(artifact.config.liveMergeBudget);
  const [stage1Ratio, setStage1Ratio] = useState<number>(artifact.config.stage1Ratio);
  const [numberMode, setNumberMode] = useState<NumberMode>(artifact.config.numberMode);
  const [minStage2Pmi, setMinStage2Pmi] = useState<number>(artifact.config.minStage2Pmi);
  const [minDispersionEntropy, setMinDispersionEntropy] = useState<number>(
    artifact.config.pruning.minDispersionEntropy
  );
  const [allowCrossNewlineSuperwords, setAllowCrossNewlineSuperwords] = useState<boolean>(
    artifact.config.allowCrossNewlineSuperwords
  );
  const [seed, setSeed] = useState<number>(artifact.config.seed);
  const [tableTab, setTableTab] = useState<'stage1' | 'stage2' | 'pruned'>('stage2');
  const [copiedManifest, setCopiedManifest] = useState<boolean>(false);

  const stage1Merges = artifact.merges.filter((m) => m.stage === 1);
  const stage2Merges = artifact.merges.filter((m) => m.stage === 2);

  const handleRunTraining = (e: React.FormEvent) => {
    e.preventDefault();
    const matchedPreset = TARGET_VOCAB_PRESETS.find((p) => p.value === targetVocabSize);
    const aligned = alignVocabSize(targetVocabSize);
    onRetrain({
      name: matchedPreset?.name ?? `StrataTok-${Math.round(aligned / 1000)}k`,
      targetVocabSize: aligned,
      liveMergeBudget,
      stage1Ratio,
      numberMode,
      minStage2Pmi,
      allowCrossNewlineSuperwords,
      seed,
      pruning: {
        ...artifact.config.pruning,
        minDispersionEntropy,
      },
    });
  };

  const handleCopyManifest = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(artifact.manifest, null, 2));
      setCopiedManifest(true);
      setTimeout(() => setCopiedManifest(false), 1800);
    } catch {
      setCopiedManifest(false);
    }
  };

  const { dedupStats, manifest, telemetry } = artifact;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-slate-200">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-tight text-slate-950 text-balance">
            Two-Stage Trainer, Deduplicator &amp; Glitch-Token Pruner
          </h1>
          <p className="text-sm text-slate-600 max-w-3xl">
            Run deterministic Stage 1 subword BPE followed by PMI-guarded Stage 2 superword
            boundary relaxation on the 65/20/10/5 domain-weighted corpus, then audit held-out
            validation pruning and cryptographic SHA-256 artifacts.
          </p>
        </div>

        <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-500">
          <span>Seed {manifest.seed}</span>
          <span aria-hidden="true">·</span>
          <span>Alignment V mod 128 = {manifest.vocabAlignmentMod128}</span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Parameter Column */}
        <form
          onSubmit={handleRunTraining}
          className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-5"
        >
          <h2 className="text-sm font-semibold text-slate-950 border-b border-slate-100 pb-2">
            Training &amp; Pruning Hyperparameters
          </h2>

          {/* Production Vocab Target */}
          <div className="space-y-1.5">
            <label htmlFor="target-vocab" className="block text-xs font-medium text-slate-700">
              Production Vocabulary Size (128-Aligned)
            </label>
            <select
              id="target-vocab"
              value={targetVocabSize}
              onChange={(e) => setTargetVocabSize(Number(e.target.value))}
              className="w-full px-3 py-2 text-xs font-mono bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              {TARGET_VOCAB_PRESETS.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label} — {p.name}
                </option>
              ))}
            </select>
          </div>

          {/* Live Local Merge Budget */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="live-budget" className="font-medium text-slate-700">
                Interactive Merge Budget (Local Run)
              </label>
              <span className="font-mono tabular-nums text-slate-900 font-semibold">
                {liveMergeBudget} merges
              </span>
            </div>
            <input
              id="live-budget"
              type="range"
              min={256}
              max={2048}
              step={128}
              value={liveMergeBudget}
              onChange={(e) => setLiveMergeBudget(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </div>

          {/* Stage 1 / Stage 2 Split Ratio */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="stage1-ratio" className="font-medium text-slate-700">
                Stage 1 / Stage 2 Split Ratio
              </label>
              <span className="font-mono tabular-nums text-slate-900 font-semibold">
                {Math.round(stage1Ratio * 100)}% S1 / {Math.round((1 - stage1Ratio) * 100)}% S2
              </span>
            </div>
            <input
              id="stage1-ratio"
              type="range"
              min={0.75}
              max={0.94}
              step={0.01}
              value={stage1Ratio}
              onChange={(e) => setStage1Ratio(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </div>

          {/* Stage 2 Min PMI */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="min-pmi" className="font-medium text-slate-700">
                Stage 2 Min PMI Guard (bits)
              </label>
              <span className="font-mono tabular-nums text-slate-900 font-semibold">
                {minStage2Pmi.toFixed(2)} bits
              </span>
            </div>
            <input
              id="min-pmi"
              type="range"
              min={0.5}
              max={3.0}
              step={0.25}
              value={minStage2Pmi}
              onChange={(e) => setMinStage2Pmi(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </div>

          {/* Glitch Dispersion Entropy Threshold */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="min-entropy" className="font-medium text-slate-700">
                Validation Dispersion Entropy Floor
              </label>
              <span className="font-mono tabular-nums text-slate-900 font-semibold">
                H ≥ {minDispersionEntropy.toFixed(2)}
              </span>
            </div>
            <input
              id="min-entropy"
              type="range"
              min={0.0}
              max={0.5}
              step={0.05}
              value={minDispersionEntropy}
              onChange={(e) => setMinDispersionEntropy(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </div>

          {/* Number Mode & Deterministic Seed */}
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label htmlFor="train-number-mode" className="block text-xs font-medium text-slate-700">
                Number Grouping
              </label>
              <select
                id="train-number-mode"
                value={numberMode}
                onChange={(e) => setNumberMode(e.target.value as NumberMode)}
                className="w-full px-2.5 py-2 text-xs font-mono bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
              >
                <option value="rtl3">RTL 3-Digit</option>
                <option value="single">Single-Digit</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="train-seed" className="block text-xs font-medium text-slate-700">
                PRNG Seed
              </label>
              <input
                id="train-seed"
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 0)}
                className="w-full px-2.5 py-2 text-xs font-mono tabular-nums bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </div>
          </div>

          {/* Stage 2 Cross-Newline Superword Guard */}
          <div className="space-y-1.5">
            <span className="block text-xs font-medium text-slate-700">
              Stage 2 Cross-Newline Fusion Policy
            </span>
            <div
              role="group"
              aria-label="Stage 2 cross-newline fusion policy"
              className="grid grid-cols-2 p-0.5 bg-slate-100 rounded-md border border-slate-200"
            >
              <button
                type="button"
                onClick={() => setAllowCrossNewlineSuperwords(false)}
                aria-pressed={!allowCrossNewlineSuperwords}
                className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors ${
                  !allowCrossNewlineSuperwords
                    ? 'bg-white text-slate-950 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Blocked (Default)
              </button>
              <button
                type="button"
                onClick={() => setAllowCrossNewlineSuperwords(true)}
                aria-pressed={allowCrossNewlineSuperwords}
                className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors ${
                  allowCrossNewlineSuperwords
                    ? 'bg-white text-amber-800 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Allowed
              </button>
            </div>
          </div>

          <button
            type="submit"
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2"
          >
            <Play className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Run Two-Stage Training</span>
          </button>
        </form>

        {/* Right Inspection Stage */}
        <div className="lg:col-span-8 space-y-6">
          {/* Reproducibility & Determinism Manifest */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-950">
                Deterministic Artifact Manifest
              </h2>
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={handleCopyManifest}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:text-slate-950"
                >
                  {copiedManifest ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                      <span>Copied Snapshot</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Copy Snapshot</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={onExportArtifact}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:text-blue-900"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>HF tokenizer.json</span>
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pb-4 border-b border-slate-100">
              <div>
                <div className="text-xs text-slate-500">Stage 1 Subwords</div>
                <div className="text-xl font-mono font-semibold tabular-nums text-slate-950">
                  {manifest.stage1Count}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  {telemetry[0]?.durationMs ?? 0} ms
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Stage 2 Superwords</div>
                <div className="text-xl font-mono font-semibold tabular-nums text-emerald-700">
                  {manifest.stage2Count}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  {telemetry[1]?.durationMs ?? 0} ms
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Glitch / Dead Pruned</div>
                <div className="text-xl font-mono font-semibold tabular-nums text-amber-700">
                  {manifest.prunedCount}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  0 glitch bursts active
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Active Vocab Slots</div>
                <div className="text-xl font-mono font-semibold tabular-nums text-slate-950">
                  {manifest.activeVocabSize}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  256B + 256Sp + {artifact.merges.length}M
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-mono">
              <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                <div className="text-slate-500 font-sans mb-0.5">Dataset Manifest SHA-256</div>
                <div className="text-slate-900 break-all">{manifest.datasetManifestHash}</div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                <div className="text-slate-500 font-sans mb-0.5">Serialized Tokenizer SHA-256</div>
                <div className="text-slate-900 break-all">{manifest.tokenizerSha256}</div>
              </div>
            </div>

            <div className="pt-2 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums text-slate-600">
              <span className={manifest.integrity.passed ? 'text-emerald-700 font-semibold' : 'text-rose-700 font-semibold'}>
                Integrity: {manifest.integrity.passed ? 'VERIFIED' : 'FAILED'}
              </span>
              <span aria-hidden="true">·</span>
              <span>
                Merges {manifest.integrity.learnedMergeCount}/{manifest.integrity.requestedMergeBudget}
              </span>
              <span aria-hidden="true">·</span>
              <span>{manifest.integrity.danglingParentRefs} dangling refs</span>
              <span aria-hidden="true">·</span>
              <span>
                HF JSON {manifest.integrity.hfJsonMergeTableMatch ? '1:1 parity' : 'mismatch'}
              </span>
              <span aria-hidden="true">·</span>
              <span>
                Cross-Newline S2: {artifact.config.allowCrossNewlineSuperwords ? 'Allowed' : 'Blocked'}
              </span>
            </div>
          </div>

          {/* Corpus Deduplicator, Strict 3-Way Splits & 65/20/10/5 Domain Mix */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-950">
                Strict Disjoint Splits, Deduplicator &amp; Domain Mix
              </h2>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {dedupStats.inputDocs} raw → {dedupStats.retainedDocs} unique ({dedupStats.exactDuplicatesRemoved} exact, {dedupStats.nearDuplicatesRemoved} near-dup removed)
              </span>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums bg-slate-50 border border-slate-200 rounded px-3 py-2">
              <span className="text-slate-700">
                Train {dedupStats.trainDocs} · Val (Prune) {dedupStats.valDocs} · Test (Eval) {dedupStats.testDocs}
              </span>
              <span
                className={
                  dedupStats.leakageAudit.passed
                    ? 'text-emerald-700 font-semibold'
                    : 'text-rose-700 font-semibold'
                }
              >
                Leakage Audit: {dedupStats.leakageAudit.passed ? 'PASS' : 'FAIL'} (
                {dedupStats.leakageAudit.sharedSha256TrainVal +
                  dedupStats.leakageAudit.sharedSha256TrainTest +
                  dedupStats.leakageAudit.sharedSha256ValTest}{' '}
                SHA-256 · {dedupStats.leakageAudit.sharedEightGramsWithTest} 8-gram ·{' '}
                {dedupStats.leakageAudit.forbiddenFixtureHitsInTrainOrVal} fixture hits)
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-1">
              {[
                { label: 'English Prose', target: 65, actual: dedupStats.domainByteShare.englishProse * 100 },
                { label: 'Code / Structured', target: 20, actual: dedupStats.domainByteShare.codeStructured * 100 },
                { label: 'Math / LaTeX', target: 10, actual: dedupStats.domainByteShare.mathLatex * 100 },
                { label: 'Conversational / Edge', target: 5, actual: dedupStats.domainByteShare.conversationalEdge * 100 },
              ].map((d) => (
                <div key={d.label} className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-700 font-medium">{d.label}</span>
                  </div>
                  <div className="h-2 bg-slate-100 rounded-xs overflow-hidden">
                    <div
                      className="h-full bg-blue-700"
                      style={{ width: `${Math.min(100, d.actual)}%` }}
                    />
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-slate-500">
                    Actual {d.actual.toFixed(1)}% · Target {d.target}%
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Learned Merges & Pruned Glitch Tokens Table */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div
                role="tablist"
                aria-label="Merge and pruning inspection tables"
                className="inline-flex max-w-full overflow-x-auto items-center p-0.5 bg-slate-100 rounded-md border border-slate-200"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={tableTab === 'stage2'}
                  onClick={() => setTableTab('stage2')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    tableTab === 'stage2'
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Stage 2 Superwords ({stage2Merges.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tableTab === 'stage1'}
                  onClick={() => setTableTab('stage1')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    tableTab === 'stage1'
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Stage 1 Subwords ({stage1Merges.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tableTab === 'pruned'}
                  onClick={() => setTableTab('pruned')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    tableTab === 'pruned'
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Pruned Glitch / Dead ({artifact.prunedTokens.length})
                </button>
              </div>
            </div>

            {tableTab !== 'pruned' ? (
              <div className="overflow-x-auto max-h-[300px] overflow-y-auto border border-slate-200 rounded-md">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-slate-50 sticky top-0 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="py-2 px-3 font-medium">Token ID</th>
                      <th className="py-2 px-3 font-medium">Merged Token</th>
                      <th className="py-2 px-3 font-medium text-right">Bytes</th>
                      <th className="py-2 px-3 font-medium text-right">Train Count</th>
                      <th className="py-2 px-3 font-medium text-right">Val Count</th>
                      <th className="py-2 px-3 font-medium text-right">Dispersion H</th>
                      {tableTab === 'stage2' && (
                        <th className="py-2 px-3 font-medium text-right">PMI (bits)</th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {(tableTab === 'stage2' ? stage2Merges : stage1Merges.slice(0, 80)).map((m) => (
                      <tr key={m.id} className="hover:bg-slate-50">
                        <td className="py-1.5 px-3 text-slate-500">{m.id}</td>
                        <td className="py-1.5 px-3 font-semibold text-slate-950 whitespace-pre">
                          {m.display}
                        </td>
                        <td className="py-1.5 px-3 text-right text-slate-600">{m.bytes.length}</td>
                        <td className="py-1.5 px-3 text-right text-slate-800">{m.trainCount}</td>
                        <td className="py-1.5 px-3 text-right text-emerald-700 font-medium">
                          {m.valCount}
                        </td>
                        <td className="py-1.5 px-3 text-right text-slate-700">
                          {m.dispersionEntropy.toFixed(2)}
                        </td>
                        {tableTab === 'stage2' && (
                          <td className="py-1.5 px-3 text-right text-blue-700 font-medium">
                            {m.pmi?.toFixed(2) ?? '—'}
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="overflow-x-auto max-h-[300px] overflow-y-auto border border-slate-200 rounded-md">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-slate-50 sticky top-0 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="py-2 px-3 font-medium">Candidate Token</th>
                      <th className="py-2 px-3 font-medium">Stage</th>
                      <th className="py-2 px-3 font-medium">Rejection Criterion</th>
                      <th className="py-2 px-3 font-medium text-right">Train</th>
                      <th className="py-2 px-3 font-medium text-right">Val</th>
                      <th className="py-2 px-3 font-medium text-right">Entropy H</th>
                      <th className="py-2 px-3 font-medium text-right">Drift Ratio</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {artifact.prunedTokens.slice(0, 80).map((p, i) => (
                      <tr key={`${p.candidateDisplay}-${i}`} className="hover:bg-slate-50">
                        <td className="py-1.5 px-3 font-semibold text-rose-900 whitespace-pre">
                          {p.candidateDisplay}
                        </td>
                        <td className="py-1.5 px-3 text-slate-600">S{p.stage}</td>
                        <td className="py-1.5 px-3 font-sans text-slate-700">
                          {PRUNE_REASON_LABELS[p.reason] ?? p.reason}
                        </td>
                        <td className="py-1.5 px-3 text-right text-slate-800">{p.trainCount}</td>
                        <td className="py-1.5 px-3 text-right text-rose-700">{p.valCount}</td>
                        <td className="py-1.5 px-3 text-right text-slate-600">
                          {p.dispersionEntropy.toFixed(2)}
                        </td>
                        <td className="py-1.5 px-3 text-right text-slate-600">
                          {p.driftRatio > 0 ? `${p.driftRatio.toFixed(1)}×` : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
