'use client';

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import {
  extractCroppedRgba,
  getAnalysisWidth,
  loadImageElement,
  renderPortraitArtboard,
} from '@/lib/engine/browser-canvas';
import type { BuildStreamSnapshot } from '@/lib/engine/pipeline';
import { runBrowserNeuralPerception } from '@/lib/engine/neural-perception';
import { synthesizePortraitWithWorker } from '@/lib/engine/worker-client';
import { PORTRAIT_SAMPLES } from '@/lib/engine/samples';
import { DEFAULT_RENDER_CONFIG, LAYER_ORDER } from '@/lib/engine/types';
import type {
  AlgorithmMode,
  CropRegion,
  FaceLandmarks,
  LayerId,
  PipelineResult,
  RenderConfig,
} from '@/lib/engine/types';
import PortraitCanvas from './PortraitCanvas';
import StudioControls from './StudioControls';
import ResearchLabView from './ResearchLabView';
import CropLandmarksView from './CropLandmarksView';
import RunGalleryView from './RunGalleryView';
import type { SavedRunSnapshot } from './RunGalleryView';
import ExportModal from './ExportModal';

type ActiveTab = 'studio' | 'lab' | 'crop' | 'gallery';

const DEFAULT_CROP: CropRegion = { x: 0, y: 0, width: 1, height: 1 };

export default function PortraitStudioApp() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('studio');
  const [config, setConfig] = useState<RenderConfig>(DEFAULT_RENDER_CONFIG);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(PORTRAIT_SAMPLES[0].id);
  const [imageSrc, setImageSrc] = useState<string>(PORTRAIT_SAMPLES[0].src);
  const [portraitName, setPortraitName] = useState<string>(PORTRAIT_SAMPLES[0].name);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [crop, setCrop] = useState<CropRegion>(DEFAULT_CROP);
  const [landmarkOverride, setLandmarkOverride] = useState<Partial<FaceLandmarks> | null>(null);

  const [result, setResult] = useState<PipelineResult | null>(null);
  const [streamSnapshot, setStreamSnapshot] = useState<BuildStreamSnapshot | null>(null);
  const [buildRunKey, setBuildRunKey] = useState<number>(0);
  const [sourcePreviewUrl, setSourcePreviewUrl] = useState<string | null>(null);
  const [isRendering, setIsRendering] = useState<boolean>(false);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [visibleLayers, setVisibleLayers] = useState<Set<LayerId>>(() => new Set(LAYER_ORDER));
  const [runs, setRuns] = useState<SavedRunSnapshot[]>([]);
  const [exportOpen, setExportOpen] = useState<boolean>(false);

  const objectUrlRef = useRef<string | null>(null);
  const renderCounterRef = useRef<number>(0);

  // Cleanup uploaded Object URL on unmount
  useEffect(() => {
    return () => {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  // Run the pure mathematical NPR portrait engine locally and stream live vector batches
  useEffect(() => {
    const runId = ++renderCounterRef.current;

    const timer = window.setTimeout(async () => {
      if (runId !== renderCounterRef.current) return;
      setIsRendering(true);
      setStreamSnapshot(null);
      setBuildRunKey((k) => k + 1);
      setRenderError(null);
      try {
        const img = await loadImageElement(imageSrc);
        if (runId !== renderCounterRef.current) return;

        const targetW = getAnalysisWidth(config.quality);
        const { buffer, previewDataUrl, croppedCanvas } = extractCroppedRgba(img, crop, targetW);
        if (runId !== renderCounterRef.current) return;

        setSourcePreviewUrl(previewDataUrl);

        // Cached 100% browser-local MediaPipe WASM 478-pt 3D Face Mesh + 6-Class Portrait Segmentation
        const cacheKey = `${imageSrc}::${crop.x.toFixed(3)},${crop.y.toFixed(3)},${crop.width.toFixed(3)},${crop.height.toFixed(3)}`;
        const perception = await runBrowserNeuralPerception(croppedCanvas, cacheKey);
        if (runId !== renderCounterRef.current) return;

        const computed = await synthesizePortraitWithWorker(buffer, config, {
          landmarkOverride: landmarkOverride ?? undefined,
          perception: perception ?? undefined,
          shouldCancel: () => runId !== renderCounterRef.current,
          onStream: (snap) => {
            if (runId === renderCounterRef.current) {
              setStreamSnapshot(snap);
            }
          },
        });
        if (!computed || runId !== renderCounterRef.current) return;

        setResult(computed);
        setStreamSnapshot(null);
      } catch (err) {
        if (runId !== renderCounterRef.current) return;
        setRenderError(err instanceof Error ? err.message : 'Unable to process portrait image.');
      } finally {
        if (runId === renderCounterRef.current) {
          setIsRendering(false);
        }
      }
    }, 90);

    return () => window.clearTimeout(timer);
  }, [imageSrc, config, crop, landmarkOverride]);

  const handleConfigChange = useCallback((patch: Partial<RenderConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleResetConfig = useCallback(() => {
    setConfig(DEFAULT_RENDER_CONFIG);
  }, []);

  const handleSelectSample = useCallback((sampleId: string) => {
    const sample = PORTRAIT_SAMPLES.find((s) => s.id === sampleId);
    if (!sample) return;
    setActiveSampleId(sample.id);
    setUploadedFileName(null);
    setPortraitName(sample.name);
    setImageSrc(sample.src);
    setCrop(DEFAULT_CROP);
    setLandmarkOverride(null);
  }, []);

  const handleUploadFile = useCallback((file: File) => {
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const nextUrl = URL.createObjectURL(file);
    objectUrlRef.current = nextUrl;
    setActiveSampleId(null);
    setUploadedFileName(file.name);
    setPortraitName(file.name.replace(/\.[^.]+$/, ''));
    setImageSrc(nextUrl);
    setCrop(DEFAULT_CROP);
    setLandmarkOverride(null);
  }, []);

  const handleToggleLayer = useCallback((layer: LayerId) => {
    setVisibleLayers((prev) => {
      const next = new Set(prev);
      if (next.has(layer)) {
        if (next.size > 1) next.delete(layer);
      } else {
        next.add(layer);
      }
      return next;
    });
  }, []);

  const handleShowAllLayers = useCallback(() => {
    setVisibleLayers(new Set(LAYER_ORDER));
  }, []);

  const handleSaveSnapshot = useCallback(() => {
    if (!result) return;
    const thumbCanvas = document.createElement('canvas');
    thumbCanvas.width = 480;
    thumbCanvas.height = Math.round(480 * (result.height / Math.max(1, result.width)));
    renderPortraitArtboard(thumbCanvas, {
      result,
      config,
      visibleLayers,
      progress: 1,
      showAnchors: false,
      showArtboardChrome: false,
    });
    const thumbnailDataUrl = thumbCanvas.toDataURL('image/png');
    const now = new Date();
    const timestamp = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const snapshot: SavedRunSnapshot = {
      id: `run-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      timestamp,
      portraitName,
      config: { ...config },
      svgString: result.svgString,
      thumbnailDataUrl,
      anchorCount: result.quality.anchorCount,
      pathCount: result.quality.pathCount,
      strokeCount: result.quality.strokeCount,
      tonalRmseAfter: result.quality.tonalRmseAfter,
      svgBytes: result.quality.svgBytes,
    };
    setRuns((prev) => [snapshot, ...prev]);
  }, [result, config, visibleLayers, portraitName]);

  const handleDownloadRunSvg = useCallback((run: SavedRunSnapshot) => {
    const blob = new Blob([run.svgString], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `plume-${run.portraitName.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.svg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }, []);

  const handleSelectAlgorithmMode = useCallback((mode: AlgorithmMode) => {
    setConfig((prev) => ({ ...prev, algorithmMode: mode }));
  }, []);

  const navItems: Array<{ id: ActiveTab; label: string; shortLabel: string }> = [
    { id: 'studio', label: 'Studio', shortLabel: 'Studio' },
    { id: 'lab', label: 'Research Lab', shortLabel: 'Lab' },
    { id: 'crop', label: 'Crop & Landmarks', shortLabel: 'Crop' },
    {
      id: 'gallery',
      label: runs.length > 0 ? `Run Gallery (${runs.length})` : 'Run Gallery',
      shortLabel: runs.length > 0 ? `Runs (${runs.length})` : 'Runs',
    },
  ];

  return (
    <div className="min-h-screen lg:h-screen flex flex-col bg-[#F4F4F2] text-[#111111]">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="h-14 px-3 sm:px-5 bg-white border-b border-neutral-200 flex items-center justify-between gap-3 sm:gap-8 shrink-0">
        {/* Zone 1: Single-line Brand Wordmark */}
        <button
          type="button"
          onClick={() => setActiveTab('studio')}
          className="font-display text-lg font-bold tracking-tight text-neutral-950 whitespace-nowrap shrink-0 cursor-pointer"
        >
          Plume
        </button>

        {/* Zone 2: 4 Clean Single-Line Nav Tabs */}
        <nav
          aria-label="Primary studio workspace views"
          className="flex items-center gap-3.5 sm:gap-7"
        >
          {navItems.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`relative py-4 text-xs sm:text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  active ? 'text-neutral-950' : 'text-neutral-500 hover:text-neutral-900'
                }`}
              >
                <span className="sm:hidden">{item.shortLabel}</span>
                <span className="hidden sm:inline">{item.label}</span>
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 bottom-0 h-[2px] bg-[#2563EB]"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single Primary Action */}
        <div className="shrink-0">
          <button
            type="button"
            disabled={!result}
            onClick={() => setExportOpen(true)}
            className="inline-flex items-center gap-1.5 sm:gap-2 px-3 sm:px-4 py-2 text-xs font-medium rounded-md bg-neutral-950 text-white hover:bg-neutral-800 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="sm:hidden">SVG</span>
            <span className="hidden sm:inline">Export SVG</span>
          </button>
        </div>
      </header>

      {/* Error Banner if Image Load Fails */}
      {renderError && (
        <div
          role="alert"
          className="px-5 py-2.5 bg-red-50 border-b border-red-200 text-xs text-red-800 flex items-center justify-between"
        >
          <span>{renderError}</span>
          <button
            type="button"
            onClick={() => setRenderError(null)}
            className="font-medium underline cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Active Workspace View */}
      <main className="flex-1 flex flex-col lg:flex-row min-h-0 lg:overflow-hidden">
        {activeTab === 'studio' && (
          <div className="flex-1 flex flex-col-reverse lg:flex-row min-h-0 min-w-0">
            <StudioControls
              config={config}
              activeSampleId={activeSampleId}
              uploadedFileName={uploadedFileName}
              result={result}
              isRendering={isRendering}
              onConfigChange={handleConfigChange}
              onResetConfig={handleResetConfig}
              onSelectSample={handleSelectSample}
              onUploadFile={handleUploadFile}
              onSaveSnapshot={handleSaveSnapshot}
            />
            <div className="flex-1 min-w-0 min-h-0 flex flex-col">
              <PortraitCanvas
                result={result}
                streamSnapshot={streamSnapshot}
                buildRunKey={buildRunKey}
                config={config}
                sourcePreviewUrl={sourcePreviewUrl}
                isRendering={isRendering}
                visibleLayers={visibleLayers}
                onToggleLayer={handleToggleLayer}
                onShowAllLayers={handleShowAllLayers}
                portraitTitle="pen portrait"
              />
            </div>
          </div>
        )}

        {activeTab === 'lab' && (
          <ResearchLabView
            result={result}
            config={config}
            isRendering={isRendering}
            onSelectAlgorithmMode={handleSelectAlgorithmMode}
          />
        )}

        {activeTab === 'crop' && (
          <CropLandmarksView
            imageSrc={imageSrc}
            crop={crop}
            landmarks={result?.landmarks ?? null}
            onApply={(nextCrop, nextLandmarks) => {
              setCrop(nextCrop);
              setLandmarkOverride(nextLandmarks);
              setActiveTab('studio');
            }}
          />
        )}

        {activeTab === 'gallery' && (
          <RunGalleryView
            runs={runs}
            onRestoreConfig={(savedCfg) => {
              setConfig(savedCfg);
              setActiveTab('studio');
            }}
            onDeleteRun={(id) => setRuns((prev) => prev.filter((r) => r.id !== id))}
            onDownloadRunSvg={handleDownloadRunSvg}
            onCaptureCurrent={handleSaveSnapshot}
            canCapture={Boolean(result) && !isRendering}
          />
        )}
      </main>

      <ExportModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        result={result}
        config={config}
        visibleLayers={visibleLayers}
        portraitName={portraitName}
      />
    </div>
  );
}
