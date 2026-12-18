import React, { useMemo, useState } from 'react';
import { Header, type ActiveTab } from './components/Header';
import { TokenizerLab } from './components/TokenizerLab';
import { TrainerView } from './components/TrainerView';
import { BenchmarksView } from './components/BenchmarksView';
import { SpecAndIsoFlopView } from './components/SpecAndIsoFlopView';
import {
  DEFAULT_TOKENIZER_CONFIG,
  trainTwoStageTokenizer,
  trainVanillaBpeBaseline,
} from './tokenizer/trainer';
import { StrataTokCodec } from './tokenizer/codec';
import type { NumberMode, TokenizerConfig, TrainedTokenizerArtifact } from './tokenizer/types';

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('lab');
  const [artifact, setArtifact] = useState<TrainedTokenizerArtifact>(() =>
    trainTwoStageTokenizer(DEFAULT_TOKENIZER_CONFIG)
  );
  const [exportMessage, setExportMessage] = useState<string | null>(null);

  const codec = useMemo(() => new StrataTokCodec(artifact), [artifact]);
  const matchedVanillaCodec = useMemo(
    () =>
      new StrataTokCodec(
        trainVanillaBpeBaseline({
          liveMergeBudget: artifact.config.liveMergeBudget,
          targetVocabSize: artifact.config.targetVocabSize,
          seed: artifact.config.seed,
        })
      ),
    [artifact.config.liveMergeBudget, artifact.config.targetVocabSize, artifact.config.seed]
  );

  const handleRetrain = (nextConfig: Partial<TokenizerConfig>) => {
    const trained = trainTwoStageTokenizer({
      ...artifact.config,
      ...nextConfig,
    });
    setArtifact(trained);
  };

  const handleChangeNumberMode = (mode: NumberMode) => {
    if (mode === artifact.config.numberMode) return;
    handleRetrain({ numberMode: mode });
  };

  const handleExportArtifact = () => {
    const payload = JSON.stringify(
      {
        reproducibility_manifest: artifact.manifest,
        hf_tokenizer: artifact.hfJson,
      },
      null,
      2
    );
    const blob = new Blob([payload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${artifact.config.name.toLowerCase()}-${artifact.manifest.tokenizerSha256.slice(0, 8)}.tokenizer.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);

    setExportMessage(
      `Exported ${artifact.config.name} HF tokenizer.json (SHA-256: ${artifact.manifest.tokenizerSha256.slice(0, 12)}…)`
    );
    setTimeout(() => setExportMessage(null), 3500);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onExportArtifact={handleExportArtifact}
      />

      {exportMessage && (
        <div
          role="status"
          aria-live="polite"
          className="bg-blue-50 border-b border-blue-200 px-4 sm:px-6 py-2 text-xs font-mono text-blue-900 text-center"
        >
          {exportMessage}
        </div>
      )}

      <main className="flex-1 max-w-[1400px] w-full mx-auto px-4 sm:px-6 py-6">
        {activeTab === 'lab' && (
          <TokenizerLab
            codec={codec}
            matchedVanillaCodec={matchedVanillaCodec}
            numberMode={artifact.config.numberMode}
            onChangeNumberMode={handleChangeNumberMode}
          />
        )}
        {activeTab === 'trainer' && (
          <TrainerView
            artifact={artifact}
            onRetrain={handleRetrain}
            onExportArtifact={handleExportArtifact}
          />
        )}
        {activeTab === 'benchmarks' && <BenchmarksView codec={codec} />}
        {activeTab === 'spec' && <SpecAndIsoFlopView />}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-[1400px] mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>StrataTok · Two-Stage English Tokenizer Research Workbench</span>
          <span className="font-mono tabular-nums">
            Lossless UTF-8 · Zero &lt;unk&gt; · 128-Aligned Vocabulary
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
