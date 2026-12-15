'use client';

import React, { useRef } from 'react';
import { Upload, Shuffle, BookmarkPlus, RotateCcw, AlertTriangle } from 'lucide-react';
import { PORTRAIT_SAMPLES } from '@/lib/engine/samples';
import type {
  BackgroundStyle,
  PenStyle,
  PipelineResult,
  QualityPreset,
  RenderConfig,
} from '@/lib/engine/types';

type StudioControlsProps = {
  config: RenderConfig;
  activeSampleId: string | null;
  uploadedFileName: string | null;
  result: PipelineResult | null;
  isRendering: boolean;
  onConfigChange: (patch: Partial<RenderConfig>) => void;
  onResetConfig: () => void;
  onSelectSample: (sampleId: string) => void;
  onUploadFile: (file: File) => void;
  onSaveSnapshot: () => void;
};

type SliderRowProps = {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  displayValue: string;
  onChange: (value: number) => void;
};

function SliderRow({
  id,
  label,
  value,
  min,
  max,
  step,
  displayValue,
  onChange,
}: SliderRowProps) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <label htmlFor={id} className="text-xs font-medium text-neutral-700">
          {label}
        </label>
        <span className="text-xs font-mono tabular-nums text-neutral-500">{displayValue}</span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="studio-slider w-full"
      />
    </div>
  );
}

export default function StudioControls({
  config,
  activeSampleId,
  uploadedFileName,
  result,
  isRendering,
  onConfigChange,
  onResetConfig,
  onSelectSample,
  onUploadFile,
  onSaveSnapshot,
}: StudioControlsProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      onUploadFile(file);
    }
  };

  return (
    <aside
      aria-label="Portrait rendering controls"
      className="w-full lg:w-[336px] shrink-0 bg-white border-t lg:border-t-0 lg:border-r border-neutral-200 flex flex-col overflow-y-auto"
    >
      {/* 1. Source Photograph & Curated Samples */}
      <section className="p-4 border-b border-neutral-200 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold text-neutral-900">Source Photograph</h2>
          <span className="text-[11px] text-neutral-500">100% in-browser · Zero API cost</span>
        </div>

        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={handleDrop}
          className="border border-dashed border-neutral-300 hover:border-neutral-500 rounded-lg p-3 text-center transition-colors bg-neutral-50/70"
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onUploadFile(file);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="w-full flex flex-col items-center gap-1.5 py-1 text-neutral-700 hover:text-neutral-950 cursor-pointer"
          >
            <Upload className="w-4 h-4 text-neutral-500" />
            <span className="text-xs font-medium">
              {uploadedFileName ? uploadedFileName : 'Drop JPG, PNG or WebP portrait'}
            </span>
            <span className="text-[11px] text-neutral-500">
              Processed privately in your browser
            </span>
          </button>
        </div>

        {/* Built-in Studio Samples */}
        <div className="grid grid-cols-3 gap-2">
          {PORTRAIT_SAMPLES.map((sample) => {
            const selected = activeSampleId === sample.id;
            return (
              <button
                key={sample.id}
                type="button"
                onClick={() => onSelectSample(sample.id)}
                aria-pressed={selected}
                className={`group relative rounded-md overflow-hidden border text-left transition-all cursor-pointer ${
                  selected
                    ? 'border-[#2563EB] ring-2 ring-[#2563EB]/20'
                    : 'border-neutral-200 hover:border-neutral-400'
                }`}
              >
                <div className="aspect-[3/4] w-full bg-neutral-100 overflow-hidden">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={sample.src}
                    alt={sample.name}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover object-top group-hover:scale-[1.03] transition-transform duration-200"
                  />
                </div>
                <div className="px-1.5 py-1 bg-white">
                  <div className="text-[11px] font-medium text-neutral-900 truncate">
                    {sample.name}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* 2. Engine Quality, Nib Geometry & Paper */}
      <section className="p-4 border-b border-neutral-200 space-y-4">
        <div className="space-y-1.5">
          <span className="block text-xs font-medium text-neutral-700">Rendering Quality</span>
          <div className="grid grid-cols-3 gap-1 p-1 bg-neutral-100 rounded-md">
            {(
              [
                { id: 'draft', label: 'Draft' },
                { id: 'standard', label: 'Standard' },
                { id: 'high', label: 'High' },
              ] as Array<{ id: QualityPreset; label: string }>
            ).map((q) => (
              <button
                key={q.id}
                type="button"
                onClick={() => onConfigChange({ quality: q.id })}
                aria-pressed={config.quality === q.id}
                className={`py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                  config.quality === q.id
                    ? 'bg-white text-neutral-950 shadow-xs'
                    : 'text-neutral-600 hover:text-neutral-900'
                }`}
              >
                {q.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="space-y-1.5">
            <span className="block text-xs font-medium text-neutral-700">Pen Geometry</span>
            <div className="grid grid-cols-2 gap-1 p-1 bg-neutral-100 rounded-md">
              {(
                [
                  { id: 'centerline', label: 'Plotter' },
                  { id: 'tapered', label: 'Tapered' },
                ] as Array<{ id: PenStyle; label: string }>
              ).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => onConfigChange({ penStyle: p.id })}
                  aria-pressed={config.penStyle === p.id}
                  className={`py-1 text-[11px] font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    config.penStyle === p.id
                      ? 'bg-white text-neutral-950 shadow-xs'
                      : 'text-neutral-600 hover:text-neutral-900'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <span className="block text-xs font-medium text-neutral-700">Background</span>
            <div className="grid grid-cols-3 gap-1 p-1 bg-neutral-100 rounded-md">
              {(
                [
                  { id: 'white', label: 'White' },
                  { id: 'paper', label: 'Paper' },
                  { id: 'transparent', label: 'None' },
                ] as Array<{ id: BackgroundStyle; label: string }>
              ).map((bg) => (
                <button
                  key={bg.id}
                  type="button"
                  onClick={() => onConfigChange({ background: bg.id })}
                  aria-pressed={config.background === bg.id}
                  className={`py-1 text-[11px] font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    config.background === bg.id
                      ? 'bg-white text-neutral-950 shadow-xs'
                      : 'text-neutral-600 hover:text-neutral-900'
                  }`}
                >
                  {bg.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* 3. Artistic Stroke Parameters */}
      <section className="p-4 border-b border-neutral-200 space-y-3.5">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold text-neutral-900">Stroke Parameters</h2>
          <button
            type="button"
            onClick={onResetConfig}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-neutral-500 hover:text-neutral-900 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Reset</span>
          </button>
        </div>

        <SliderRow
          id="pen-thickness"
          label="Pen Thickness"
          value={config.penThickness}
          min={0.55}
          max={1.7}
          step={0.05}
          displayValue={`${Math.round(config.penThickness * 100)}%`}
          onChange={(penThickness) => onConfigChange({ penThickness })}
        />

        <SliderRow
          id="shadow-density"
          label="Shadow Density"
          value={config.shadowDensity}
          min={0.5}
          max={1.55}
          step={0.05}
          displayValue={`${Math.round(config.shadowDensity * 100)}%`}
          onChange={(shadowDensity) => onConfigChange({ shadowDensity })}
        />

        <SliderRow
          id="contour-weight"
          label="XDoG Contours"
          value={config.contourWeight}
          min={0.35}
          max={1.55}
          step={0.05}
          displayValue={`${Math.round(config.contourWeight * 100)}%`}
          onChange={(contourWeight) => onConfigChange({ contourWeight })}
        />

        <SliderRow
          id="hair-detail"
          label="Hair Strand Detail"
          value={config.hairDetail}
          min={0.5}
          max={1.6}
          step={0.05}
          displayValue={`${Math.round(config.hairDetail * 100)}%`}
          onChange={(hairDetail) => onConfigChange({ hairDetail })}
        />

        {config.crossHatching && (
          <SliderRow
            id="cross-hatch-angle"
            label="Cross-Hatch Offset"
            value={config.crossHatchAngle}
            min={25}
            max={75}
            step={1}
            displayValue={`${config.crossHatchAngle}°`}
            onChange={(crossHatchAngle) => onConfigChange({ crossHatchAngle })}
          />
        )}

        {/* Feature Toggles */}
        <div className="pt-1 space-y-2">
          <label className="flex items-center justify-between cursor-pointer py-0.5">
            <span className="text-xs text-neutral-700">Residual cross-hatching</span>
            <input
              type="checkbox"
              checked={config.crossHatching}
              onChange={(e) => onConfigChange({ crossHatching: e.target.checked })}
              className="w-4 h-4 accent-[#111111] rounded cursor-pointer"
            />
          </label>

          <label className="flex items-center justify-between cursor-pointer py-0.5">
            <span className="text-xs text-neutral-700">Directional skin stippling</span>
            <input
              type="checkbox"
              checked={config.stippling}
              onChange={(e) => onConfigChange({ stippling: e.target.checked })}
              className="w-4 h-4 accent-[#111111] rounded cursor-pointer"
            />
          </label>

          <label className="flex items-center justify-between cursor-pointer py-0.5">
            <span className="text-xs text-neutral-700">Auto foreground matting</span>
            <input
              type="checkbox"
              checked={config.backgroundRemoval}
              onChange={(e) => onConfigChange({ backgroundRemoval: e.target.checked })}
              className="w-4 h-4 accent-[#111111] rounded cursor-pointer"
            />
          </label>
        </div>

        {/* Deterministic Seed */}
        <div className="flex items-center justify-between pt-1">
          <label htmlFor="render-seed" className="text-xs text-neutral-700">
            Deterministic Seed
          </label>
          <div className="flex items-center gap-1.5">
            <input
              id="render-seed"
              type="number"
              min={1}
              max={99999}
              value={config.seed}
              onChange={(e) => onConfigChange({ seed: Math.max(1, Number(e.target.value) || 1) })}
              className="w-20 px-2 py-1 text-xs font-mono tabular-nums text-right border border-neutral-200 rounded bg-white"
            />
            <button
              type="button"
              onClick={() => onConfigChange({ seed: Math.floor(Math.random() * 9999) + 1 })}
              aria-label="Randomize deterministic seed"
              title="New random seed"
              className="p-1.5 border border-neutral-200 rounded hover:bg-neutral-100 text-neutral-600 cursor-pointer"
            >
              <Shuffle className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </section>

      {/* 4. Automated Quality Control Metrics & Gallery Snapshot */}
      <section className="p-4 space-y-3 mt-auto">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold text-neutral-900">Vector Quality Audit</h2>
          {result && (
            <span className="text-[11px] font-mono tabular-nums text-neutral-500">
              {result.quality.renderTimeMs} ms
            </span>
          )}
        </div>

        {result ? (
          <div className="space-y-2 text-xs">
            <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 py-2 border-y border-neutral-100">
              <div className="flex justify-between">
                <span className="text-neutral-500">Tonal RMSE</span>
                <span className="font-mono tabular-nums text-neutral-900">
                  {result.quality.tonalRmseAfter.toFixed(3)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-neutral-500">Ink Area</span>
                <span className="font-mono tabular-nums text-neutral-900">
                  {result.quality.inkCoveragePercent}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-neutral-500">Embedded Raster</span>
                <span className="font-mono tabular-nums text-neutral-900">
                  {result.quality.zeroRasterEmbedded ? '0%' : 'Error'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-neutral-500">SVG Size</span>
                <span className="font-mono tabular-nums text-neutral-900">
                  {(result.quality.svgBytes / 1024).toFixed(0)} KB
                </span>
              </div>
            </div>

            {result.quality.warnings.length > 0 && (
              <div className="flex items-start gap-2 text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded-md p-2">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                <span>{result.quality.warnings[0]}</span>
              </div>
            )}
          </div>
        ) : (
          <p className="text-xs text-neutral-500">Waiting for portrait render...</p>
        )}

        <button
          type="button"
          onClick={onSaveSnapshot}
          disabled={!result || isRendering}
          className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium rounded-md border border-neutral-300 text-neutral-800 hover:bg-neutral-100 disabled:opacity-40 transition-colors cursor-pointer"
        >
          <BookmarkPlus className="w-3.5 h-3.5" />
          <span>Save Revision to Run Gallery</span>
        </button>
      </section>
    </aside>
  );
}
