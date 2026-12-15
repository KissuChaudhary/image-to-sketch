'use client';

import React from 'react';
import { Trash2, RotateCcw, Download } from 'lucide-react';
import type { RenderConfig } from '@/lib/engine/types';

export type SavedRunSnapshot = {
  id: string;
  timestamp: string;
  portraitName: string;
  config: RenderConfig;
  svgString: string;
  thumbnailDataUrl: string;
  anchorCount: number;
  pathCount: number;
  strokeCount: number;
  tonalRmseAfter: number;
  svgBytes: number;
};

type RunGalleryViewProps = {
  runs: SavedRunSnapshot[];
  onRestoreConfig: (config: RenderConfig) => void;
  onDeleteRun: (id: string) => void;
  onDownloadRunSvg: (run: SavedRunSnapshot) => void;
  onCaptureCurrent: () => void;
  canCapture: boolean;
};

export default function RunGalleryView({
  runs,
  onRestoreConfig,
  onDeleteRun,
  onDownloadRunSvg,
  onCaptureCurrent,
  canCapture,
}: RunGalleryViewProps) {
  return (
    <div className="flex-1 overflow-y-auto bg-[#F4F4F2]">
      <div className="max-w-[1320px] mx-auto px-6 py-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-5 border-b border-neutral-200">
          <div className="space-y-1">
            <h1 className="font-display text-2xl font-semibold tracking-tight text-neutral-950">
              Versioned Run Gallery
            </h1>
            <p className="text-sm text-neutral-600">
              Compare parameter revisions, baseline experiments, tonal RMSE, and anchor budgets side by side.
            </p>
          </div>

          <button
            type="button"
            disabled={!canCapture}
            onClick={onCaptureCurrent}
            className="px-4 py-2 text-xs font-medium rounded-md bg-neutral-900 text-white hover:bg-neutral-800 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Snapshot Current Portrait
          </button>
        </div>

        {runs.length === 0 ? (
          <div className="bg-white border border-neutral-200 rounded-lg p-12 text-center space-y-3">
            <h2 className="text-sm font-semibold text-neutral-900">No saved revisions yet</h2>
            <p className="text-xs text-neutral-500 max-w-md mx-auto">
              Save a snapshot after tweaking pen thickness, shadow density, or baseline modes to
              track objective improvements without losing previous settings.
            </p>
            <button
              type="button"
              disabled={!canCapture}
              onClick={onCaptureCurrent}
              className="inline-flex items-center px-4 py-2 text-xs font-medium rounded-md bg-neutral-900 text-white hover:bg-neutral-800 cursor-pointer"
            >
              Save First Revision
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {runs.map((run, index) => (
              <article
                key={run.id}
                className="bg-white border border-neutral-200 rounded-lg overflow-hidden flex flex-col"
              >
                <div className="aspect-[3/4] bg-white border-b border-neutral-100 flex items-center justify-center p-4 overflow-hidden">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={run.thumbnailDataUrl}
                    alt={`${run.portraitName} revision ${runs.length - index}`}
                    referrerPolicy="no-referrer"
                    className="max-h-full max-w-full object-contain"
                  />
                </div>
                <div className="p-4 space-y-3 flex-1 flex flex-col">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold text-neutral-950 truncate">
                        Rev {runs.length - index} · {run.portraitName}
                      </h3>
                      <span className="text-[11px] font-mono text-neutral-400 shrink-0">
                        {run.timestamp}
                      </span>
                    </div>
                    <div className="mt-1 text-xs font-mono tabular-nums text-neutral-500">
                      {run.anchorCount.toLocaleString()} anchors · {run.pathCount} paths · RMSE{' '}
                      {run.tonalRmseAfter.toFixed(3)}
                    </div>
                  </div>

                  <div className="text-[11px] text-neutral-600 space-y-0.5 flex-1">
                    <div>
                      Mode: <span className="font-medium text-neutral-900">{run.config.algorithmMode}</span>{' '}
                      · Quality: <span className="font-medium text-neutral-900">{run.config.quality}</span>
                    </div>
                    <div>
                      Pen {Math.round(run.config.penThickness * 100)}% · Shadow{' '}
                      {Math.round(run.config.shadowDensity * 100)}% · Seed #{run.config.seed}
                    </div>
                  </div>

                  <div className="pt-3 border-t border-neutral-100 flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => onRestoreConfig(run.config)}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded border border-neutral-200 text-neutral-800 hover:bg-neutral-100 cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>Restore</span>
                    </button>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onDownloadRunSvg(run)}
                        aria-label={`Download SVG for Rev ${runs.length - index}`}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded bg-neutral-900 text-white hover:bg-neutral-800 cursor-pointer"
                      >
                        <Download className="w-3 h-3" />
                        <span>SVG</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteRun(run.id)}
                        aria-label={`Delete Rev ${runs.length - index}`}
                        className="p-1.5 rounded border border-neutral-200 text-neutral-500 hover:text-red-600 hover:border-red-200 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
