'use client';

import React, { useEffect, useRef, useState } from 'react';
import { X, ArrowLeftRight } from 'lucide-react';
import { LAB_STAGES, renderLabStageCanvas } from '@/lib/engine/browser-canvas';
import type { LabStageId } from '@/lib/engine/browser-canvas';
import type { AlgorithmMode, PipelineResult, RenderConfig } from '@/lib/engine/types';

type ResearchLabViewProps = {
  result: PipelineResult | null;
  config: RenderConfig;
  isRendering: boolean;
  onSelectAlgorithmMode: (mode: AlgorithmMode) => void;
};

const BASELINE_MODES: Array<{
  id: AlgorithmMode;
  label: string;
  desc: string;
}> = [
  {
    id: 'complete',
    label: 'Complete Portrait Engine',
    desc: 'All 12 region-aware layers + 3D surface flow + tonal feedback cross-hatching.',
  },
  {
    id: 'tensor-hatching',
    label: 'Structure-Tensor Baseline',
    desc: 'Uniform ETF streamlines + global XDoG contours without facial surface curvature.',
  },
  {
    id: 'fixed-hatching',
    label: 'Fixed-Angle Hatching',
    desc: 'Flat diagonal mechanical lines ignoring facial 3D form and feature regions.',
  },
  {
    id: 'xdog-only',
    label: 'XDoG Contours Only',
    desc: 'Artistic ridge contours only without directional shading or tonal feedback.',
  },
];

function StageThumbnail({
  stageId,
  result,
  config,
  width = 360,
}: {
  stageId: LabStageId;
  result: PipelineResult;
  config: RenderConfig;
  width?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const aspect = result.height / Math.max(1, result.width);
    canvas.width = width;
    canvas.height = Math.round(width * aspect);
    renderLabStageCanvas(canvas, result, config, stageId);
  }, [result, config, stageId, width]);

  return (
    <canvas
      ref={canvasRef}
      className="w-full h-auto block bg-white"
    />
  );
}

export default function ResearchLabView({
  result,
  config,
  isRendering,
  onSelectAlgorithmMode,
}: ResearchLabViewProps) {
  const [selectedStage, setSelectedStage] = useState<LabStageId | null>(null);

  const inspectedStageMeta = selectedStage
    ? LAB_STAGES.find((s) => s.id === selectedStage) ?? null
    : null;

  return (
    <div className="flex-1 overflow-y-auto bg-[#F4F4F2]">
      <div className="max-w-[1360px] mx-auto px-6 py-6 space-y-6">
        {/* Header & Objective Baseline Mode Selector */}
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-5 border-b border-neutral-200">
          <div className="space-y-1 max-w-2xl">
            <h1 className="font-display text-2xl font-semibold tracking-tight text-neutral-950">
              Portrait Rendering Research Laboratory
            </h1>
            <p className="text-sm text-neutral-600">
              Inspect every intermediate computational stage from bilateral normalization and
              facial orientation fields through closed-loop tonal feedback and Schneider cubic Bézier fitting.
            </p>
          </div>

          {result && (
            <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-neutral-600 shrink-0">
              <span>RMSE Before {result.quality.tonalRmseBefore.toFixed(3)}</span>
              <span aria-hidden="true" className="text-neutral-300">→</span>
              <span className="font-semibold text-neutral-950">
                After {result.quality.tonalRmseAfter.toFixed(3)}
              </span>
              <span aria-hidden="true" className="text-neutral-300">·</span>
              <span>{result.quality.anchorCount.toLocaleString()} anchors</span>
            </div>
          )}
        </div>

        {/* Baseline Comparison Bar (Section 10) */}
        <section aria-label="Algorithm baseline comparison" className="space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-neutral-800">
            <ArrowLeftRight className="w-3.5 h-3.5 text-neutral-500" />
            <span>Algorithm Baseline Comparison</span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {BASELINE_MODES.map((mode) => {
              const active = config.algorithmMode === mode.id;
              return (
                <button
                  key={mode.id}
                  type="button"
                  disabled={isRendering}
                  onClick={() => onSelectAlgorithmMode(mode.id)}
                  aria-pressed={active}
                  className={`p-3.5 rounded-lg border text-left transition-all cursor-pointer ${
                    active
                      ? 'bg-white border-[#2563EB] ring-2 ring-[#2563EB]/15'
                      : 'bg-white/80 border-neutral-200 hover:border-neutral-400 hover:bg-white'
                  }`}
                >
                  <div className="text-xs font-semibold text-neutral-950">{mode.label}</div>
                  <p className="mt-1 text-[11px] leading-relaxed text-neutral-600">{mode.desc}</p>
                </button>
              );
            })}
          </div>
        </section>

        {/* 10 Intermediate Pipeline Inspection Stages (Section 16) */}
        <section aria-label="Ten pipeline inspection stages" className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold text-neutral-800">
              Intermediate Pipeline Stages (Click any stage to inspect at full resolution)
            </h2>
            {isRendering && (
              <span className="text-xs text-neutral-500 font-mono">Recomputing stages...</span>
            )}
          </div>

          {result ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-4">
              {LAB_STAGES.map((stage) => (
                <button
                  key={stage.id}
                  type="button"
                  onClick={() => setSelectedStage(stage.id)}
                  className="group bg-white border border-neutral-200 hover:border-neutral-900 rounded-lg overflow-hidden text-left transition-colors cursor-pointer flex flex-col"
                >
                  <div className="border-b border-neutral-100 overflow-hidden bg-white">
                    <StageThumbnail stageId={stage.id} result={result} config={config} width={320} />
                  </div>
                  <div className="p-3 space-y-1 flex-1 flex flex-col">
                    <div className="text-xs font-semibold text-neutral-900 leading-snug">
                      {stage.number}. {stage.title}
                    </div>
                    <p className="text-[11px] text-neutral-500 leading-relaxed line-clamp-2 flex-1">
                      {stage.summary}
                    </p>
                    <div className="pt-1.5 text-[10px] font-mono text-neutral-400">
                      {stage.paperRef}
                    </div>
                  </div>
                </button>
              ))}
            </div>
          ) : (
            <div className="bg-white border border-neutral-200 rounded-lg p-12 text-center text-sm text-neutral-500">
              Load or select a portrait to inspect all 10 mathematical pipeline stages.
            </div>
          )}
        </section>
      </div>

      {/* Full-Resolution Stage Lightbox */}
      {selectedStage && inspectedStageMeta && result && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={inspectedStageMeta.title}
          className="fixed inset-0 z-50 bg-neutral-950/70 backdrop-blur-[2px] flex items-center justify-center p-4 sm:p-8"
          onClick={() => setSelectedStage(null)}
        >
          <div
            className="bg-white rounded-xl max-w-4xl w-full max-h-[90vh] overflow-hidden border border-neutral-200 shadow-2xl flex flex-col md:flex-row"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex-1 bg-[#F4F4F2] p-6 flex items-center justify-center overflow-auto">
              <div className="max-w-[440px] w-full shadow-md border border-neutral-200 bg-white">
                <StageThumbnail
                  stageId={selectedStage}
                  result={result}
                  config={config}
                  width={760}
                />
              </div>
            </div>
            <div className="w-full md:w-80 p-6 flex flex-col justify-between border-t md:border-t-0 md:border-l border-neutral-200">
              <div className="space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="text-xs font-mono text-[#2563EB] font-medium">
                      Stage {inspectedStageMeta.number} of 10
                    </div>
                    <h3 className="mt-1 font-display text-lg font-semibold text-neutral-950 leading-snug">
                      {inspectedStageMeta.title}
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedStage(null)}
                    aria-label="Close stage inspector"
                    className="p-1.5 rounded-md text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900 cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>

                <p className="text-xs leading-relaxed text-neutral-600">
                  {inspectedStageMeta.summary}
                </p>

                <div className="pt-3 border-t border-neutral-100 space-y-2 text-xs">
                  <div className="flex justify-between">
                    <span className="text-neutral-500">Reference</span>
                    <span className="font-medium text-neutral-800 text-right">
                      {inspectedStageMeta.paperRef}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-neutral-500">Analysis Grid</span>
                    <span className="font-mono tabular-nums text-neutral-800">
                      {result.width} × {result.height} px
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-neutral-500">Vector Output</span>
                    <span className="font-mono tabular-nums text-neutral-800">
                      {result.viewBoxWidth} × {result.viewBoxHeight}
                    </span>
                  </div>
                </div>
              </div>

              <div className="pt-6 flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => {
                    const idx = LAB_STAGES.findIndex((s) => s.id === selectedStage);
                    const prev = LAB_STAGES[(idx - 1 + LAB_STAGES.length) % LAB_STAGES.length];
                    setSelectedStage(prev.id);
                  }}
                  className="px-3 py-1.5 text-xs font-medium border border-neutral-200 rounded-md hover:bg-neutral-100 cursor-pointer"
                >
                  Previous
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const idx = LAB_STAGES.findIndex((s) => s.id === selectedStage);
                    const next = LAB_STAGES[(idx + 1) % LAB_STAGES.length];
                    setSelectedStage(next.id);
                  }}
                  className="px-3 py-1.5 text-xs font-medium bg-neutral-900 text-white rounded-md hover:bg-neutral-800 cursor-pointer"
                >
                  Next Stage
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
