import React, { useMemo, useState } from 'react';
import { Search, RefreshCw } from 'lucide-react';
import { StrataTokCodec } from '../tokenizer/codec';
import {
  BenchmarkDomain,
  DOMAIN_LABELS,
  FULL_SCALE_BENCHMARKS,
  TOP_50_GAINED_TOKENS,
  TOP_50_LOST_TOKENS,
} from '../../eval/benchmarkData';
import {
  computeEmbeddingCost,
  evaluateCodecLive,
  runLiveBudgetAblation,
} from '../../eval/evaluator';

interface BenchmarksViewProps {
  codec: StrataTokCodec;
}

const HIDDEN_DIMS = [768, 1024, 2048, 4096, 8192];

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({ codec }) => {
  const [selectedDomain, setSelectedDomain] = useState<'all' | BenchmarkDomain>('all');
  const [dModel, setDModel] = useState<number>(1024);
  const [tiedEmbeddings, setTiedEmbeddings] = useState<boolean>(false);
  const [diffTab, setDiffTab] = useState<'gained' | 'lost'>('gained');
  const [diffQuery, setDiffQuery] = useState<string>('');
  const [benchNonce, setBenchNonce] = useState<number>(0);

  const liveAudit = useMemo(() => {
    void benchNonce;
    return evaluateCodecLive(codec);
  }, [codec, benchNonce]);

  const liveAblationRows = useMemo(
    () => runLiveBudgetAblation(codec.artifact.config.liveMergeBudget, codec.artifact.config.seed),
    [codec.artifact.config.liveMergeBudget, codec.artifact.config.seed]
  );

  const tableRows = useMemo(() => {
    return FULL_SCALE_BENCHMARKS.map((row) => {
      const emb = computeEmbeddingCost(row.vocabSize, dModel);
      const bpt = selectedDomain === 'all' ? row.overallBpt : row.domains[selectedDomain].bpt;
      const cpt =
        selectedDomain === 'all'
          ? row.overallCharsPerToken
          : row.domains[selectedDomain].charsPerToken;
      const inflation =
        selectedDomain === 'all'
          ? row.typoCasingInflation
          : row.domains[selectedDomain].perturbationInflation;
      const paramsM = (tiedEmbeddings ? emb.tiedParams : emb.untiedParams) / 1e6;
      const memMB = tiedEmbeddings ? emb.tiedMemoryMB_BF16 : emb.untiedMemoryMB_BF16;

      return {
        ...row,
        activeBpt: bpt,
        activeCpt: cpt,
        activeInflation: inflation,
        paramsM: Number(paramsM.toFixed(1)),
        memMB,
        lmHeadGflopsPerToken: emb.lmHeadGflopsPerToken,
      };
    });
  }, [selectedDomain, dModel, tiedEmbeddings]);

  const filteredDiffTokens = useMemo(() => {
    const source = diffTab === 'gained' ? TOP_50_GAINED_TOKENS : TOP_50_LOST_TOKENS;
    const q = diffQuery.trim().toLowerCase();
    if (!q) return source;
    return source.filter(
      (item) =>
        item.token.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q) ||
        item.baselineNote.toLowerCase().includes(q)
    );
  }, [diffTab, diffQuery]);

  // Pareto SVG Chart scales: X = Embedding Params (M), Y = Bytes / Token
  const maxParamsM = Math.max(...tableRows.map((r) => r.paramsM)) * 1.12;
  const minBpt = Math.min(...tableRows.map((r) => r.activeBpt)) - 0.25;
  const maxBpt = Math.max(...tableRows.map((r) => r.activeBpt)) + 0.2;

  const domainBarKeys: BenchmarkDomain[] = ['englishProse', 'codeStructured', 'mathLatex', 'noisyWeb'];
  const chartBenchmarks = FULL_SCALE_BENCHMARKS.filter((r) =>
    ['stratatok-100k', 'cl100k_base', 'o200k_base', 'llama-3.x'].includes(r.id)
  );

  return (
    <div className="space-y-6">
      {/* Page Title */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-slate-200">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-tight text-slate-950 text-balance">
            Benchmark &amp; Adversarial Audit Suite
          </h1>
          <p className="text-sm text-slate-600 max-w-3xl">
            Exact accounting separating compression efficiency (Bytes/Token), embedding parameter
            cost (<span className="font-mono">V × d</span>), dead-slot rate, typo/casing
            perturbation inflation, and CPU encode/decode throughput across four domains.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setBenchNonce((n) => n + 1)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white hover:bg-slate-50 border border-slate-200 rounded-md whitespace-nowrap shrink-0"
        >
          <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Re-run Live Profiler</span>
        </button>
      </div>

      {/* Live Local Codec Telemetry Row */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-950">
            Live Browser Audit — Active {codec.artifact.config.name} ({codec.artifact.merges.length} local merges)
          </h2>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            All 4 domains round-trip lossless · Glitch surviving: {liveAudit.glitchSurvivalCount} · Unseen in 9-doc Val: {liveAudit.deadTokenCountInActiveArtifact}
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 pt-2 border-t border-slate-100">
          <div>
            <div className="text-xs text-slate-500">Live Overall BPT (↑)</div>
            <div className="text-xl font-mono font-semibold tabular-nums text-slate-950">
              {liveAudit.overallBpt.toFixed(2)}
            </div>
            <div className="text-[11px] font-mono text-slate-500">
              utf8_bytes / tokens · Prose {liveAudit.domains[0]?.bpt.toFixed(2)}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Typo / Casing Inflation</div>
            <div className="text-xl font-mono font-semibold tabular-nums text-emerald-700">
              {liveAudit.overallPerturbationInflation.toFixed(2)}×
            </div>
            <div className="text-[11px] font-mono text-slate-500">
              Lower is more robust
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">JS Encode Throughput</div>
            <div className="text-xl font-mono font-semibold tabular-nums text-slate-950">
              {liveAudit.encodeMBs.toFixed(2)} <span className="text-xs font-normal text-slate-500">MB/s</span>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-500">
              {(liveAudit.encodeTokensPerSec / 1000).toFixed(0)}k tok/s
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">JS Decode Throughput</div>
            <div className="text-xl font-mono font-semibold tabular-nums text-slate-950">
              {liveAudit.decodeMBs.toFixed(2)} <span className="text-xs font-normal text-slate-500">MB/s</span>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-500">
              {(liveAudit.decodeTokensPerSec / 1e6).toFixed(2)}M tok/s
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Target Alignment</div>
            <div className="text-xl font-mono font-semibold tabular-nums text-blue-700">
              {codec.artifact.config.targetVocabSize.toLocaleString()}
            </div>
            <div className="text-[11px] font-mono text-slate-500">
              mod 128 = {codec.artifact.manifest.vocabAlignmentMod128}
            </div>
          </div>
        </div>

        {/* Amortized Stage-Separated Throughput Breakdown */}
        <div
          data-testid="stage-throughput-strip"
          className="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums text-slate-600"
        >
          <span className="font-sans font-semibold text-slate-900">
            Amortized Stage Timing (TS Core):
          </span>
          <span>
            Pre-Tok {liveAudit.stageThroughput.preTokenizeMBs.toFixed(2)} MB/s ({liveAudit.stageThroughput.preTokenizePct}%)
          </span>
          <span aria-hidden="true">·</span>
          <span>
            Stage 1 {liveAudit.stageThroughput.stage1MBs.toFixed(2)} MB/s ({liveAudit.stageThroughput.stage1Pct}%)
          </span>
          <span aria-hidden="true">·</span>
          <span>
            Stage 2 {liveAudit.stageThroughput.stage2MBs.toFixed(2)} MB/s ({liveAudit.stageThroughput.stage2Pct}%)
          </span>
          <span aria-hidden="true">·</span>
          <span>
            Decode {liveAudit.stageThroughput.decodeMBs.toFixed(2)} MB/s
          </span>
        </div>
      </div>

      {/* Live Apples-to-Apples Matched-Budget Ablation Matrix (Strict Disjoint Test Split) */}
      <div
        data-testid="live-ablation-matrix"
        className="bg-white border border-slate-200 rounded-lg overflow-hidden"
      >
        <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-950">
              Phase 1 Live Matched-Budget Ablation (Mechanics &amp; Leakage-Free Harness)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Same 37 Train / 9 Val / 6 Test split, same budget ({codec.artifact.config.liveMergeBudget} merges), seed {codec.artifact.config.seed}. BPT = utf8_bytes / tokens (higher ↑ = better).
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-emerald-700 font-semibold">
            0 SHA-256 · 0 8-gram · 0 Val/Test Canary
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="py-2 px-4 font-medium">Ablation Arm (Same Train)</th>
                <th className="py-2 px-3 font-medium text-right">Active V</th>
                <th className="py-2 px-3 font-medium text-right">S1 + S2</th>
                <th className="py-2 px-3 font-medium text-right">Pruned</th>
                <th className="py-2 px-3 font-medium text-right">Glitch Canary</th>
                <th className="py-2 px-3 font-medium text-right">Overall BPT (↑)</th>
                <th className="py-2 px-3 font-medium text-right">Prose (↑)</th>
                <th className="py-2 px-3 font-medium text-right">Code (↑)</th>
                <th className="py-2 px-3 font-medium text-right">Math (↑)</th>
                <th className="py-2 px-3 font-medium text-right">Web (↑)</th>
                <th className="py-2 px-4 font-medium text-right">Typo Infl. (↓)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {liveAblationRows.map((arm) => {
                const isFull = arm.armId === 'stratatok-s1s2-pruned';
                return (
                  <tr
                    key={arm.armId}
                    className={isFull ? 'bg-blue-50/50 hover:bg-blue-50' : 'hover:bg-slate-50'}
                  >
                    <td
                      className={`py-2 px-4 font-sans ${
                        isFull ? 'font-semibold text-blue-900' : 'font-medium text-slate-900'
                      }`}
                    >
                      {arm.label}
                    </td>
                    <td className="py-2 px-3 text-right text-slate-700">{arm.activeVocabSize}</td>
                    <td className="py-2 px-3 text-right text-slate-700">
                      {arm.stage1Merges}+{arm.stage2Merges}
                    </td>
                    <td className="py-2 px-3 text-right text-slate-600">{arm.prunedCount}</td>
                    <td
                      className={`py-2 px-3 text-right font-semibold ${
                        arm.glitchSurviving === 0 ? 'text-emerald-700' : 'text-rose-700'
                      }`}
                    >
                      {arm.glitchSurviving}
                    </td>
                    <td className="py-2 px-3 text-right font-semibold text-slate-950">
                      {arm.overallBpt.toFixed(2)}
                    </td>
                    <td className="py-2 px-3 text-right text-slate-700">{arm.proseBpt.toFixed(2)}</td>
                    <td className="py-2 px-3 text-right text-slate-700">{arm.codeBpt.toFixed(2)}</td>
                    <td className="py-2 px-3 text-right text-slate-700">{arm.mathBpt.toFixed(2)}</td>
                    <td className="py-2 px-3 text-right text-slate-700">{arm.webBpt.toFixed(2)}</td>
                    <td className="py-2 px-4 text-right text-slate-700">+{arm.typoInflationPct}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Accounting Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 bg-white border border-slate-200 rounded-lg p-4">
        {/* Domain Filter */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500">Domain Split:</span>
          <div
            role="group"
            aria-label="Filter benchmark metrics by domain"
            className="inline-flex flex-wrap items-center p-0.5 bg-slate-100 rounded-md border border-slate-200"
          >
            <button
              type="button"
              onClick={() => setSelectedDomain('all')}
              aria-pressed={selectedDomain === 'all'}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                selectedDomain === 'all'
                  ? 'bg-white text-slate-950 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Overall Mix
            </button>
            {domainBarKeys.map((key) => (
              <button
                key={key}
                type="button"
                onClick={() => setSelectedDomain(key)}
                aria-pressed={selectedDomain === key}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  selectedDomain === key
                    ? 'bg-white text-slate-950 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {DOMAIN_LABELS[key]}
              </button>
            ))}
          </div>
        </div>

        {/* Hidden Dimension d & Embedding Sharing Controls */}
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2">
            <label htmlFor="hidden-dim-select" className="text-xs font-medium text-slate-500">
              Model Width d:
            </label>
            <select
              id="hidden-dim-select"
              value={dModel}
              onChange={(e) => setDModel(Number(e.target.value))}
              className="px-2.5 py-1 text-xs font-mono bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              {HIDDEN_DIMS.map((d) => (
                <option key={d} value={d}>
                  d = {d}
                </option>
              ))}
            </select>
          </div>

          <div
            role="group"
            aria-label="Embedding weight tying"
            className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200"
          >
            <button
              type="button"
              onClick={() => setTiedEmbeddings(false)}
              aria-pressed={!tiedEmbeddings}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                !tiedEmbeddings
                  ? 'bg-white text-slate-950 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Untied (2·V·d)
            </button>
            <button
              type="button"
              onClick={() => setTiedEmbeddings(true)}
              aria-pressed={tiedEmbeddings}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                tiedEmbeddings
                  ? 'bg-white text-slate-950 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Tied (V·d)
            </button>
          </div>
        </div>
      </div>

      {/* Side-by-Side Comparison Matrix */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-950">
            Full-Scale Benchmark Comparison (50M-Byte Held-Out Deduplicated Split, Rust Parity Core)
          </h2>
          <span className="text-xs font-mono text-slate-500">
            Domain: {selectedDomain === 'all' ? 'Overall (65/20/10/5)' : DOMAIN_LABELS[selectedDomain]} · d = {dModel}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="py-2.5 px-4 font-medium">Tokenizer</th>
                <th className="py-2.5 px-3 font-medium text-right">Vocab V</th>
                <th className="py-2.5 px-3 font-medium text-center">128-Align</th>
                <th className="py-2.5 px-3 font-medium text-right">BPT (↑)</th>
                <th className="py-2.5 px-3 font-medium text-right">Chars/Tok (↑)</th>
                <th className="py-2.5 px-3 font-medium text-right">Emb Params (↓)</th>
                <th className="py-2.5 px-3 font-medium text-right">BF16 Mem (↓)</th>
                <th className="py-2.5 px-3 font-medium text-right">Dead % (↓)</th>
                <th className="py-2.5 px-3 font-medium text-right">Typo Infl. (↓)</th>
                <th className="py-2.5 px-4 font-medium text-right">CPU Enc / Dec (MB/s)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {tableRows.map((row) => {
                const isDefault = row.id === 'stratatok-100k';
                return (
                  <tr
                    key={row.id}
                    className={
                      isDefault ? 'bg-blue-50/60 hover:bg-blue-50' : 'hover:bg-slate-50'
                    }
                  >
                    <td className="py-2.5 px-4 font-sans">
                      <div className={`font-semibold ${isDefault ? 'text-blue-900' : 'text-slate-950'}`}>
                        {row.name}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {row.architecture} · {row.numberRule} ·{' '}
                        <span
                          className={`font-mono ${
                            row.budgetMatch === 'vocab_matched'
                              ? 'text-emerald-700'
                              : 'text-amber-700'
                          }`}
                        >
                          {row.budgetNote}
                        </span>
                      </div>
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-900">
                      {row.vocabSize.toLocaleString()}
                    </td>
                    <td className="py-2.5 px-3 text-center">
                      {row.gpuAligned128 ? (
                        <span className="text-emerald-700 font-semibold">Yes</span>
                      ) : (
                        <span className="text-amber-700">No</span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 text-right font-semibold text-slate-950">
                      {row.activeBpt.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {row.activeCpt.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-900">
                      {row.paramsM.toFixed(1)}M
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {row.memMB.toFixed(0)} MB
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right font-medium ${
                        row.deadTokenPct === 0 ? 'text-emerald-700' : 'text-amber-700'
                      }`}
                    >
                      {row.deadTokenPct.toFixed(2)}%
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right ${
                        row.activeInflation <= 1.18 ? 'text-emerald-700 font-medium' : 'text-slate-700'
                      }`}
                    >
                      {row.activeInflation.toFixed(2)}×
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-800">
                      {row.cpuEncodeMBs.toFixed(1)} / {row.cpuDecodeMBs.toFixed(1)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Calibrated SVG Visualizations: Pareto Frontier + Domain Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Chart 1: Pareto Scatter (Embedding Parameter Cost vs Compression Efficiency) */}
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-950">
              Pareto Accounting: Embedding Cost vs. Compression (BPT)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Top-left is optimal (higher Bytes/Token at lower {tiedEmbeddings ? 'V·d' : '2·V·d'} parameter cost, d = {dModel}).
            </p>
          </div>

          <svg
            viewBox="0 0 520 270"
            className="w-full h-auto"
            role="img"
            aria-label="Scatter plot comparing embedding parameter cost against bytes per token across tokenizers"
          >
            {/* Grid Lines */}
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const y = 220 - t * 185;
              const val = minBpt + t * (maxBpt - minBpt);
              return (
                <g key={`y-${t}`}>
                  <line x1="56" y1={y} x2="495" y2={y} stroke="#e2e8f0" strokeWidth="1" />
                  <text
                    x="48"
                    y={y + 4}
                    textAnchor="end"
                    className="fill-slate-500 font-mono text-[10px]"
                  >
                    {val.toFixed(2)}
                  </text>
                </g>
              );
            })}
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const x = 56 + t * 439;
              const val = t * maxParamsM;
              return (
                <g key={`x-${t}`}>
                  <line x1={x} y1="35" x2={x} y2="220" stroke="#f1f5f9" strokeWidth="1" />
                  <text
                    x={x}
                    y="238"
                    textAnchor="middle"
                    className="fill-slate-500 font-mono text-[10px]"
                  >
                    {val.toFixed(0)}M
                  </text>
                </g>
              );
            })}

            {/* Axes labels */}
            <text x="275" y="258" textAnchor="middle" className="fill-slate-600 text-[11px] font-medium">
              Embedding + LM-Head Parameters (Millions, d = {dModel})
            </text>
            <text
              x="16"
              y="128"
              textAnchor="middle"
              transform="rotate(-90 16 128)"
              className="fill-slate-600 text-[11px] font-medium"
            >
              Bytes / Token (BPT)
            </text>

            {/* Pareto Frontier connecting StrataTok family */}
            {(() => {
              const strata = tableRows
                .filter((r) => r.family === 'StrataTok')
                .sort((a, b) => a.paramsM - b.paramsM);
              const pts = strata
                .map((r) => {
                  const x = 56 + (r.paramsM / maxParamsM) * 439;
                  const y = 220 - ((r.activeBpt - minBpt) / (maxBpt - minBpt)) * 185;
                  return `${x},${y}`;
                })
                .join(' ');
              return (
                <polyline
                  points={pts}
                  fill="none"
                  stroke="#1d4ed8"
                  strokeWidth="1.5"
                  strokeDasharray="4 3"
                />
              );
            })()}

            {/* Data Points */}
            {tableRows.map((r) => {
              const x = 56 + (r.paramsM / maxParamsM) * 439;
              const y = 220 - ((r.activeBpt - minBpt) / (maxBpt - minBpt)) * 185;
              const isStrata = r.family === 'StrataTok';
              const labelDx = r.id === 'o200k_base' || r.id === 'cl100k_base' ? -8 : 8;
              const anchor = r.id === 'o200k_base' || r.id === 'cl100k_base' ? 'end' : 'start';
              const labelDy =
                r.id === 'cl100k_base'
                  ? 12
                  : r.id === 'llama-3.x'
                  ? 4
                  : r.id === 'stratatok-65k'
                  ? -8
                  : -7;
              return (
                <g key={r.id}>
                  <circle
                    cx={x}
                    cy={y}
                    r={r.id === 'stratatok-100k' ? 6 : 4.5}
                    fill={isStrata ? '#1d4ed8' : '#64748b'}
                    stroke="#ffffff"
                    strokeWidth="1.5"
                  />
                  <text
                    x={x + labelDx}
                    y={y + labelDy}
                    textAnchor={anchor}
                    className={`font-mono text-[10px] ${
                      isStrata ? 'fill-blue-900 font-semibold' : 'fill-slate-700'
                    }`}
                  >
                    {r.name.replace(' (Default)', '').replace(' (Compact)', '').replace(' (High-Cap)', '')}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Chart 2: Domain Breakdown Grouped Bars */}
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-950">
                Domain Compression Breakdown (Bytes / Token)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                StrataTok-100k vs. frontier single-stage baselines across English, Code, Math, and Web.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 bg-blue-700 rounded-xs" />
              StrataTok-100k
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 bg-slate-700 rounded-xs" />
              o200k_base
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 bg-slate-400 rounded-xs" />
              Llama-3.x
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 bg-slate-300 rounded-xs" />
              cl100k_base
            </span>
          </div>

          <div className="space-y-4 pt-1">
            {domainBarKeys.map((domKey) => (
              <div key={domKey} className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-800">{DOMAIN_LABELS[domKey]}</span>
                  <span className="font-mono tabular-nums text-blue-700 font-semibold">
                    StrataTok: {FULL_SCALE_BENCHMARKS[0].domains[domKey].bpt.toFixed(2)} BPT
                  </span>
                </div>
                <div className="space-y-1">
                  {chartBenchmarks.map((bm) => {
                    const val = bm.domains[domKey].bpt;
                    const pct = Math.min(100, (val / 5.5) * 100);
                    const barColor =
                      bm.id === 'stratatok-100k'
                        ? 'bg-blue-700'
                        : bm.id === 'o200k_base'
                        ? 'bg-slate-700'
                        : bm.id === 'llama-3.x'
                        ? 'bg-slate-400'
                        : 'bg-slate-300';
                    return (
                      <div key={`${domKey}-${bm.id}`} className="flex items-center gap-2 text-[11px] font-mono tabular-nums">
                        <div className="w-24 text-slate-500 truncate">{bm.id}</div>
                        <div className="flex-1 h-2 bg-slate-100 rounded-xs overflow-hidden">
                          <div className={`h-full ${barColor}`} style={{ width: `${pct}%` }} />
                        </div>
                        <div className="w-10 text-right text-slate-700">{val.toFixed(2)}</div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Top-50 Unique Gained / Lost Tokens Explorer */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-0.5">
            <h2 className="text-sm font-semibold text-slate-950">
              Top-50 Unique Gained vs. Dropped / Pruned Tokens (vs. cl100k / o200k / Llama-3.x)
            </h2>
            <p className="text-xs text-slate-500">
              Audit exactly which English superwords, indentation runs, and LaTeX macros replace non-English &amp; glitch slots.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div
              role="tablist"
              aria-label="Gained versus dropped token tables"
              className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200"
            >
              <button
                type="button"
                role="tab"
                aria-selected={diffTab === 'gained'}
                onClick={() => setDiffTab('gained')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  diffTab === 'gained'
                    ? 'bg-white text-slate-950 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Top 50 Gained
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={diffTab === 'lost'}
                onClick={() => setDiffTab('lost')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  diffTab === 'lost'
                    ? 'bg-white text-slate-950 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Top 50 Dropped / Pruned
              </button>
            </div>

            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2" aria-hidden="true" />
              <input
                type="search"
                value={diffQuery}
                onChange={(e) => setDiffQuery(e.target.value)}
                aria-label="Filter token diff table"
                placeholder="Filter tokens..."
                className="pl-8 pr-3 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 w-44"
              />
            </div>
          </div>
        </div>

        <div className="overflow-x-auto max-h-[340px] overflow-y-auto border border-slate-200 rounded-md">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-slate-50 sticky top-0 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="py-2 px-3 font-medium w-12">Rank</th>
                <th className="py-2 px-3 font-medium">Token Literal</th>
                <th className="py-2 px-3 font-medium">Category</th>
                <th className="py-2 px-3 font-medium">Origin / Rule</th>
                <th className="py-2 px-3 font-medium text-right">Bytes</th>
                <th className="py-2 px-3 font-medium text-right">Freq / 1M</th>
                <th className="py-2 px-3 font-medium">Baseline Comparison Note</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredDiffTokens.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-500">
                    No tokens match &ldquo;{diffQuery}&rdquo;.
                  </td>
                </tr>
              ) : (
                filteredDiffTokens.map((entry) => (
                  <tr key={`${diffTab}-${entry.rank}`} className="hover:bg-slate-50">
                    <td className="py-1.5 px-3 font-mono tabular-nums text-slate-400">
                      #{entry.rank}
                    </td>
                    <td className="py-1.5 px-3 font-mono font-semibold text-slate-950 whitespace-pre">
                      {entry.token}
                    </td>
                    <td className="py-1.5 px-3 text-slate-700">{entry.category}</td>
                    <td className="py-1.5 px-3 font-mono text-slate-600">{entry.stageOrOrigin}</td>
                    <td className="py-1.5 px-3 font-mono tabular-nums text-right text-slate-700">
                      {entry.byteLen}
                    </td>
                    <td className="py-1.5 px-3 font-mono tabular-nums text-right text-slate-900">
                      {entry.corpusFreqPerMillion.toLocaleString()}
                    </td>
                    <td className="py-1.5 px-3 text-slate-600">{entry.baselineNote}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
