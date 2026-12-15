'use client';

import React, { useState } from 'react';
import { X, Download, Copy, Check, Image as ImageIcon, FileCode2 } from 'lucide-react';
import { renderPortraitArtboard } from '@/lib/engine/browser-canvas';
import { serializePortraitSvg } from '@/lib/engine/svg-export';
import type { LayerId, PipelineResult, RenderConfig } from '@/lib/engine/types';

type ExportModalProps = {
  open: boolean;
  onClose: () => void;
  result: PipelineResult | null;
  config: RenderConfig;
  visibleLayers: Set<LayerId>;
  portraitName: string;
};

export default function ExportModal({
  open,
  onClose,
  result,
  config,
  visibleLayers,
  portraitName,
}: ExportModalProps) {
  const [copied, setCopied] = useState(false);
  const [includeArtboardFrame, setIncludeArtboardFrame] = useState(true);

  if (!open || !result) return null;

  const filteredExport = serializePortraitSvg(
    result.pathGroups,
    result.width,
    result.height,
    result.viewBoxWidth,
    result.viewBoxHeight,
    config,
    visibleLayers
  );

  const safeSlug = portraitName.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'portrait';

  const handleDownloadSvg = () => {
    const blob = new Blob([filteredExport.svgString], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `plume-${safeSlug}.svg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };

  const handleCopySvg = async () => {
    try {
      await navigator.clipboard.writeText(filteredExport.svgString);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard fallback not needed if denied
    }
  };

  const handleDownloadPng = () => {
    const canvas = document.createElement('canvas');
    const targetW = 2400;
    const aspect = result.height / Math.max(1, result.width);
    canvas.width = targetW;
    canvas.height = Math.round(targetW * aspect);
    renderPortraitArtboard(canvas, {
      result,
      config,
      visibleLayers,
      progress: 1,
      showAnchors: false,
      showArtboardChrome: includeArtboardFrame,
      title: 'pen portrait',
    });
    const url = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = `plume-${safeSlug}-${targetW}px.png`;
    a.click();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="export-dialog-title"
      className="fixed inset-0 z-50 bg-neutral-950/60 backdrop-blur-[2px] flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg bg-white border border-neutral-200 rounded-xl shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-5 py-4 border-b border-neutral-200">
          <div>
            <h2 id="export-dialog-title" className="font-display text-lg font-semibold text-neutral-950">
              Export Vector Portrait
            </h2>
            <p className="text-xs font-mono tabular-nums text-neutral-500 mt-0.5">
              {filteredExport.anchorCount.toLocaleString()} anchors · {filteredExport.pathCount} paths ·{' '}
              {(filteredExport.svgBytes / 1024).toFixed(1)} KB
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close export dialog"
            className="p-1.5 rounded-md text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-5">
          {/* Genuine Editable SVG Export */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <FileCode2 className="w-4 h-4 text-neutral-700" />
                <span className="text-sm font-semibold text-neutral-950">
                  Editable Layered SVG
                </span>
              </div>
              <span className="text-xs text-neutral-500">
                Illustrator · Figma · Inkscape · Pen Plotters
              </span>
            </div>
            <p className="text-xs text-neutral-600 leading-relaxed">
              Exports pure cubic Bézier paths organized into semantic layer groups (
              <span className="font-mono text-[11px]">#clothing</span>,{' '}
              <span className="font-mono text-[11px]">#hair</span>,{' '}
              <span className="font-mono text-[11px]">#primary-hatching</span>,{' '}
              <span className="font-mono text-[11px]">#eyes</span>) with zero embedded raster data.
            </p>
            <div className="flex items-center gap-2 pt-1">
              <button
                type="button"
                onClick={handleDownloadSvg}
                className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium rounded-md bg-neutral-900 text-white hover:bg-neutral-800 transition-colors cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download .svg ({(filteredExport.svgBytes / 1024).toFixed(0)} KB)</span>
              </button>
              <button
                type="button"
                onClick={handleCopySvg}
                className="inline-flex items-center gap-1.5 px-3.5 py-2.5 text-xs font-medium rounded-md border border-neutral-200 text-neutral-800 hover:bg-neutral-100 transition-colors cursor-pointer whitespace-nowrap"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? 'Copied' : 'Copy SVG'}</span>
              </button>
            </div>
          </div>

          <hr className="border-neutral-200" />

          {/* High-Resolution Print PNG */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-neutral-700" />
                <span className="text-sm font-semibold text-neutral-950">
                  High-Resolution Raster PNG
                </span>
              </div>
              <span className="text-xs font-mono tabular-nums text-neutral-500">
                2400 px wide
              </span>
            </div>

            <label className="flex items-center justify-between text-xs text-neutral-700 cursor-pointer py-1">
              <span>Include gallery title &amp; anchor count frame</span>
              <input
                type="checkbox"
                checked={includeArtboardFrame}
                onChange={(e) => setIncludeArtboardFrame(e.target.checked)}
                className="w-4 h-4 accent-[#111111] cursor-pointer"
              />
            </label>

            <button
              type="button"
              onClick={handleDownloadPng}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium rounded-md border border-neutral-300 text-neutral-900 hover:bg-neutral-100 transition-colors cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download High-Res .png</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
