'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  ZoomIn,
  ZoomOut,
  Maximize2,
  Columns2,
  MousePointer2,
  Layers,
  Video,
  Check,
} from 'lucide-react';
import {
  renderPortraitArtboard,
  renderVectorPrepArtboard,
} from '@/lib/engine/browser-canvas';
import type { BuildStreamSnapshot } from '@/lib/engine/pipeline';
import { countStrokeAnchors } from '@/lib/engine/svg-export';
import { LAYER_LABELS, LAYER_ORDER } from '@/lib/engine/types';
import type { LayerId, PipelineResult, RenderConfig } from '@/lib/engine/types';

type PortraitCanvasProps = {
  result: PipelineResult | null;
  streamSnapshot: BuildStreamSnapshot | null;
  buildRunKey: number;
  config: RenderConfig;
  sourcePreviewUrl: string | null;
  isRendering: boolean;
  visibleLayers: Set<LayerId>;
  onToggleLayer: (layer: LayerId) => void;
  onShowAllLayers: () => void;
  portraitTitle: string;
  onExportVideoReady?: (blobUrl: string) => void;
};

export default function PortraitCanvas({
  result,
  streamSnapshot,
  buildRunKey,
  config,
  sourcePreviewUrl,
  isRendering,
  visibleLayers,
  onToggleLayer,
  onShowAllLayers,
  portraitTitle,
}: PortraitCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastTimeRef = useRef<number>(0);
  const progressRef = useRef<number>(0.002);
  const prepPhaseRef = useRef<number>(0);
  const lastUiSyncRef = useRef<number>(0);

  const [isPlaying, setIsPlaying] = useState(true);
  const [progress, setProgress] = useState(0.002);
  const [replaySpeed, setReplaySpeed] = useState<1 | 2 | 4>(2);
  const [showAnchors, setShowAnchors] = useState(true);
  const [compareMode, setCompareMode] = useState(false);
  const [compareSplit, setCompareSplit] = useState(50);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const panStartRef = useRef({ x: 0, y: 0, ox: 0, oy: 0 });
  const [showLayerDrawer, setShowLayerDrawer] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordNotice, setRecordNotice] = useState<string | null>(null);

  // Latest values stored in refs so the 60fps rAF loop stays continuous across streaming batches
  const liveRef = useRef({
    result,
    streamSnapshot,
    isRendering,
    config,
    visibleLayers,
    showAnchors,
    compareMode,
    portraitTitle,
    replaySpeed,
  });

  useEffect(() => {
    liveRef.current = {
      result,
      streamSnapshot,
      isRendering,
      config,
      visibleLayers,
      showAnchors,
      compareMode,
      portraitTitle,
      replaySpeed,
    };
  }, [
    result,
    streamSnapshot,
    isRendering,
    config,
    visibleLayers,
    showAnchors,
    compareMode,
    portraitTitle,
    replaySpeed,
  ]);

  // Whenever a new portrait build starts, seamlessly reset to live Arrow-cursor drawing mode
  const [prevBuildRunKey, setPrevBuildRunKey] = useState<number>(buildRunKey);
  if (buildRunKey !== prevBuildRunKey) {
    setPrevBuildRunKey(buildRunKey);
    setCompareMode(false);
    setShowAnchors(true);
    setProgress(0.002);
    setIsPlaying(true);
  }

  useEffect(() => {
    progressRef.current = 0.002;
    prepPhaseRef.current = 0;
  }, [buildRunKey]);

  // Derive anchor & path counts cleanly from active streaming snapshot or final result
  const liveStats = useMemo(() => {
    const usingStream = Boolean(
      isRendering && streamSnapshot && streamSnapshot.pathGroups.length > 0
    );
    const source = usingStream ? streamSnapshot : result;
    if (!source || (isRendering && !usingStream)) return { anchors: 0, paths: 0 };

    const activeGroups = source.pathGroups.filter((g) => visibleLayers.has(g.layer));
    const totalGroups = activeGroups.length;
    const effectiveProgress =
      usingStream && streamSnapshot
        ? Math.min(0.96, Math.max(0.04, progress / Math.max(0.25, streamSnapshot.stageFraction)))
        : progress;
    const exactPos = Math.max(0, Math.min(1, effectiveProgress)) * totalGroups;
    const completed = Math.floor(exactPos);
    const activeIdx = effectiveProgress < 1 && completed < totalGroups ? completed : -1;
    const frac = exactPos - completed;

    let anchors = 0;
    for (let i = 0; i < completed; i++) {
      anchors += activeGroups[i].anchorCount;
    }
    let paths = completed;
    if (activeIdx >= 0) {
      const grp = activeGroups[activeIdx];
      if (grp.strokes.length > 0 && grp.strokes[0].kind === 'fill') {
        anchors += Math.round(grp.anchorCount * frac);
      } else {
        const count = Math.max(1, Math.ceil(frac * grp.strokes.length));
        for (let i = 0; i < count; i++) {
          anchors += countStrokeAnchors(grp.strokes[i]);
        }
      }
      paths = completed + 1;
    }
    return { anchors, paths };
  }, [isRendering, streamSnapshot, result, visibleLayers, progress]);

  // Draw artboard canvas imperatively without calling setState inside useEffect
  const drawFrame = useCallback(
    (prog: number) => {
      const canvas = canvasRef.current;
      if (!canvas || !result) return;

      const targetW = 1080;
      const aspect = result.height / Math.max(1, result.width);
      const targetH = Math.round(targetW * Math.min(1.42, Math.max(0.85, aspect)));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      renderPortraitArtboard(canvas, {
        result,
        config,
        visibleLayers,
        progress: prog,
        showAnchors,
        showArtboardChrome: !compareMode,
        title: portraitTitle,
      });
    },
    [result, config, visibleLayers, showAnchors, compareMode, portraitTitle]
  );

  // Sync static canvas rendering whenever paused/complete and result, config, layers, or scrubbed progress changes
  useEffect(() => {
    if (isPlaying || isRendering) return;
    progressRef.current = progress;
    drawFrame(progress);
  }, [drawFrame, progress, isPlaying, isRendering]);

  // Continuous ref-driven 60fps rAF loop:
  // 1) During image-to-SVG build: draws prep Bezier cursor -> real streaming vector PathGroups live
  // 2) Once conversion finishes: seamlessly continues drawing remaining paths to 100% with Arrow cursor
  useEffect(() => {
    if (!isPlaying && !isRendering) return;
    lastTimeRef.current = performance.now();
    lastUiSyncRef.current = 0;

    const tick = (now: number) => {
      const dt = Math.min(0.08, Math.max(0.001, (now - lastTimeRef.current) / 1000));
      lastTimeRef.current = now;

      const cur = liveRef.current;
      const canvas = canvasRef.current;

      if (canvas) {
        if (cur.isRendering) {
          const snap = cur.streamSnapshot;
          const targetW = 1080;
          const aspect = snap
            ? snap.height / Math.max(1, snap.width)
            : cur.result
              ? cur.result.height / Math.max(1, cur.result.width)
              : 1.25;
          const targetH = Math.round(targetW * Math.min(1.42, Math.max(0.85, aspect)));
          if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
          }

          if (!snap || snap.pathGroups.length === 0) {
            prepPhaseRef.current += dt * 1.15;
            const prepCap = snap ? Math.min(0.1, snap.stageFraction * 0.55) : 0.06;
            progressRef.current = Math.min(prepCap, progressRef.current + dt * 0.08);
            renderVectorPrepArtboard(canvas, {
              config: cur.config,
              phase: prepPhaseRef.current,
              showArtboardChrome: !cur.compareMode,
              title: cur.portraitTitle,
            });
          } else {
            const targetOverall = Math.min(0.86, Math.max(0.14, snap.stageFraction));
            const drawRate = Math.max(0.22, cur.replaySpeed * 0.135);
            progressRef.current = Math.min(targetOverall, progressRef.current + dt * drawRate);
            const snapDrawProg = Math.min(
              0.96,
              Math.max(0.04, progressRef.current / Math.max(0.25, snap.stageFraction))
            );
            renderPortraitArtboard(canvas, {
              result: snap,
              config: cur.config,
              visibleLayers: cur.visibleLayers,
              progress: snapDrawProg,
              showAnchors: true,
              showArtboardChrome: !cur.compareMode,
              title: cur.portraitTitle,
            });
          }

          if (now - lastUiSyncRef.current > 85) {
            lastUiSyncRef.current = now;
            setProgress(progressRef.current);
          }
          rafRef.current = requestAnimationFrame(tick);
          return;
        }

        if (cur.result) {
          const targetW = 1080;
          const aspect = cur.result.height / Math.max(1, cur.result.width);
          const targetH = Math.round(targetW * Math.min(1.42, Math.max(0.85, aspect)));
          if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
          }

          const rate = cur.replaySpeed * 0.135;
          const next = Math.min(1, progressRef.current + dt * rate);
          progressRef.current = next;

          renderPortraitArtboard(canvas, {
            result: cur.result,
            config: cur.config,
            visibleLayers: cur.visibleLayers,
            progress: next,
            showAnchors: cur.showAnchors,
            showArtboardChrome: !cur.compareMode,
            title: cur.portraitTitle,
          });

          if (next >= 1 || now - lastUiSyncRef.current > 85) {
            lastUiSyncRef.current = now;
            setProgress(next);
          }

          if (next >= 1) {
            setIsPlaying(false);
            return;
          }
          rafRef.current = requestAnimationFrame(tick);
          return;
        }

        // Brief pre-first-render frame before timer fires: show animated vector prep cursor
        if (canvas.width !== 1080 || canvas.height !== 1350) {
          canvas.width = 1080;
          canvas.height = 1350;
        }
        prepPhaseRef.current += dt * 1.15;
        renderVectorPrepArtboard(canvas, {
          config: cur.config,
          phase: prepPhaseRef.current,
          showArtboardChrome: !cur.compareMode,
          title: cur.portraitTitle,
        });
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [isPlaying, isRendering]);

  const handleTogglePlay = () => {
    if (!result || isRendering) return;
    if (isPlaying) {
      setIsPlaying(false);
      setProgress(progressRef.current);
    } else {
      setCompareMode(false);
      if (progressRef.current >= 0.995) {
        progressRef.current = 0.005;
        setProgress(0.005);
      }
      setIsPlaying(true);
    }
  };

  const handleReplayFromStart = () => {
    if (!result || isRendering) return;
    setCompareMode(false);
    setShowAnchors(true);
    progressRef.current = 0.002;
    setProgress(0.002);
    setIsPlaying(true);
  };

  const handleRecordWebm = async () => {
    const canvas = canvasRef.current;
    if (!canvas || !result || isRecording) return;
    if (typeof MediaRecorder === 'undefined' || !canvas.captureStream) {
      setRecordNotice('Video recording is not supported in this browser.');
      setTimeout(() => setRecordNotice(null), 3500);
      return;
    }

    setCompareMode(false);
    setShowAnchors(true);
    setIsRecording(true);
    setRecordNotice('Recording animated vector replay...');

    const stream = canvas.captureStream(30);
    const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
      ? 'video/webm;codecs=vp9'
      : 'video/webm';
    const recorder = new MediaRecorder(stream, { mimeType });
    const chunks: Blob[] = [];

    recorder.ondataavailable = (ev) => {
      if (ev.data.size > 0) chunks.push(ev.data);
    };

    recorder.onstop = () => {
      const blob = new Blob(chunks, { type: 'video/webm' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `plume-portrait-replay.webm`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      setIsRecording(false);
      setRecordNotice('Saved WebM replay.');
      setTimeout(() => setRecordNotice(null), 2600);
    };

    recorder.start();
    // Drive deterministic smooth frame sweep for 4.5s recording
    const startTs = performance.now();
    const durationMs = 4500;
    const step = (now: number) => {
      const t = Math.min(1, (now - startTs) / durationMs);
      progressRef.current = t;
      drawFrame(t);
      if (t < 1) {
        requestAnimationFrame(step);
      } else {
        setProgress(1);
        setTimeout(() => recorder.stop(), 450);
      }
    };
    requestAnimationFrame(step);
  };

  const handlePointerDown = (e: React.PointerEvent) => {
    if (zoom <= 1 || compareMode) return;
    setIsPanning(true);
    panStartRef.current = { x: e.clientX, y: e.clientY, ox: pan.x, oy: pan.y };
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!isPanning) return;
    setPan({
      x: panStartRef.current.ox + (e.clientX - panStartRef.current.x),
      y: panStartRef.current.oy + (e.clientY - panStartRef.current.y),
    });
  };

  const handlePointerUp = () => setIsPanning(false);

  const resetZoom = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  return (
    <div className="flex flex-col h-full min-h-0">
      {/* Compact Workspace Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 bg-white border-b border-neutral-200">
        {/* Playback Controls */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={handleTogglePlay}
            disabled={!result || isRendering || isRecording}
            aria-label={
              isRendering || !result
                ? 'Drawing portrait sketch'
                : isPlaying
                  ? 'Pause drawing animation'
                  : 'Play drawing animation'
            }
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md bg-neutral-900 text-white hover:bg-neutral-800 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {isPlaying && !isRendering && result ? (
              <Pause className="w-3.5 h-3.5" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
            <span>
              {isRendering || (!result && isPlaying)
                ? 'Drawing...'
                : isPlaying
                  ? 'Pause'
                  : progress < 0.99
                    ? 'Resume'
                    : 'Replay Drawing'}
            </span>
          </button>

          <button
            type="button"
            onClick={handleReplayFromStart}
            disabled={!result || isRendering || isRecording}
            aria-label="Restart drawing from beginning"
            title="Restart replay"
            className="inline-flex items-center justify-center w-8 h-8 rounded-md border border-neutral-200 text-neutral-700 hover:bg-neutral-100 disabled:opacity-40 transition-colors cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          {/* Replay Speed Segmented Control */}
          <div className="hidden sm:flex items-center p-0.5 bg-neutral-100 rounded-md ml-1">
            {([1, 2, 4] as const).map((sp) => (
              <button
                key={sp}
                type="button"
                onClick={() => setReplaySpeed(sp)}
                aria-label={`Set replay speed ${sp}x`}
                className={`px-2 py-1 text-xs font-mono tabular-nums rounded transition-colors cursor-pointer whitespace-nowrap ${
                  replaySpeed === sp
                    ? 'bg-white text-neutral-900 shadow-xs font-medium'
                    : 'text-neutral-500 hover:text-neutral-900'
                }`}
              >
                {sp}x
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowAnchors((v) => !v)}
            aria-pressed={showAnchors}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              showAnchors
                ? 'border-[#2563EB]/30 bg-[#2563EB]/8 text-[#1D4ED8]'
                : 'border-neutral-200 text-neutral-600 hover:bg-neutral-100'
            }`}
          >
            <MousePointer2 className="w-3.5 h-3.5" />
            <span>Anchors</span>
          </button>
        </div>

        {/* Inspection & Compare Controls */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setCompareMode((v) => !v);
              setIsPlaying(false);
              setProgress(1);
              resetZoom();
            }}
            disabled={!result || !sourcePreviewUrl}
            aria-pressed={compareMode}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              compareMode
                ? 'border-neutral-900 bg-neutral-900 text-white'
                : 'border-neutral-200 text-neutral-700 hover:bg-neutral-100'
            }`}
          >
            <Columns2 className="w-3.5 h-3.5" />
            <span>Compare</span>
          </button>

          <button
            type="button"
            onClick={() => setShowLayerDrawer((v) => !v)}
            aria-expanded={showLayerDrawer}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              showLayerDrawer
                ? 'border-neutral-900 bg-neutral-900 text-white'
                : 'border-neutral-200 text-neutral-700 hover:bg-neutral-100'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Layers</span>
            <span className="font-mono text-[11px] opacity-75 tabular-nums">
              {visibleLayers.size}/{LAYER_ORDER.length}
            </span>
          </button>

          <button
            type="button"
            onClick={handleRecordWebm}
            disabled={!result || isRecording}
            title="Record animated drawing video (WebM)"
            className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md border border-neutral-200 text-neutral-700 hover:bg-neutral-100 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Video className="w-3.5 h-3.5" />
            <span>{isRecording ? 'Recording...' : 'Record WebM'}</span>
          </button>

          {/* Zoom controls */}
          <div className="flex items-center border border-neutral-200 rounded-md overflow-hidden ml-1">
            <button
              type="button"
              onClick={() => {
                const next = Math.max(1, Number((zoom - 0.5).toFixed(1)));
                setZoom(next);
                if (next === 1) setPan({ x: 0, y: 0 });
              }}
              aria-label="Zoom out"
              className="p-1.5 text-neutral-600 hover:bg-neutral-100 cursor-pointer"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="px-2 text-[11px] font-mono tabular-nums text-neutral-600 border-x border-neutral-200 select-none">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(5, Number((z + 0.5).toFixed(1))))}
              aria-label="Zoom in"
              className="p-1.5 text-neutral-600 hover:bg-neutral-100 cursor-pointer"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            {zoom > 1 && (
              <button
                type="button"
                onClick={resetZoom}
                aria-label="Reset zoom"
                className="p-1.5 text-neutral-600 hover:bg-neutral-100 border-l border-neutral-200 cursor-pointer"
              >
                <Maximize2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Main Drafting Artboard Area */}
      <div className="relative flex-1 min-h-[460px] flex items-center justify-center overflow-hidden bg-[#ECECE9] p-4 sm:p-6">
        {/* Layer Visibility Slide-Over */}
        {showLayerDrawer && (
          <aside
            aria-label="SVG Layer Visibility"
            className="absolute right-4 top-4 bottom-4 z-20 w-64 bg-white border border-neutral-200 rounded-lg shadow-lg flex flex-col overflow-hidden"
          >
            <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-neutral-200">
              <span className="text-xs font-semibold text-neutral-900">SVG Vector Layers</span>
              <button
                type="button"
                onClick={onShowAllLayers}
                className="text-[11px] font-medium text-[#2563EB] hover:underline cursor-pointer"
              >
                Show all
              </button>
            </div>
            <div className="flex-1 overflow-y-auto divide-y divide-neutral-100">
              {LAYER_ORDER.map((layerId) => {
                const count =
                  result?.strokes.filter((s) => s.layer === layerId).length ?? 0;
                const active = visibleLayers.has(layerId);
                return (
                  <button
                    key={layerId}
                    type="button"
                    onClick={() => onToggleLayer(layerId)}
                    className="w-full flex items-center justify-between px-3.5 py-2 text-left hover:bg-neutral-50 transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span
                        className={`w-4 h-4 rounded flex items-center justify-center border shrink-0 transition-colors ${
                          active
                            ? 'bg-neutral-900 border-neutral-900 text-white'
                            : 'border-neutral-300 bg-white'
                        }`}
                      >
                        {active && <Check className="w-2.5 h-2.5" />}
                      </span>
                      <span className="text-xs text-neutral-800 truncate">
                        {LAYER_LABELS[layerId]}
                      </span>
                    </div>
                    <span className="text-[11px] font-mono tabular-nums text-neutral-400 shrink-0 ml-2">
                      {count}
                    </span>
                  </button>
                );
              })}
            </div>
          </aside>
        )}

        {/* Artboard Container */}
        <div
          data-testid="portrait-artboard-stage"
          data-render-state={isRendering ? 'building' : isPlaying ? 'drawing' : 'complete'}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={handlePointerUp}
          className={`relative max-w-full max-h-full flex items-center justify-center select-none ${
            zoom > 1 && !compareMode ? 'cursor-grab active:cursor-grabbing' : ''
          }`}
          style={{
            transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
            transition: isPanning ? 'none' : 'transform 160ms cubic-bezier(0.16, 1, 0.3, 1)',
          }}
        >
          <div className="relative bg-white shadow-[0_12px_40px_rgba(17,17,17,0.10)] border border-neutral-200/90 rounded-sm overflow-hidden">
            <canvas
              ref={canvasRef}
              data-testid="portrait-vector-canvas"
              className="block max-h-[calc(100vh-235px)] max-w-full w-auto h-auto"
            />

            {/* Split Before/After Curtain Overlay */}
            {compareMode && sourcePreviewUrl && !isRendering && (
              <>
                <div
                  className="absolute inset-0 pointer-events-none overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={sourcePreviewUrl}
                    alt="Original source photograph"
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-contain bg-white p-[3%]"
                  />
                </div>
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-[#2563EB] pointer-events-none"
                  style={{ left: `${compareSplit}%` }}
                >
                  <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-7 h-7 rounded-full bg-white border-2 border-[#2563EB] shadow-md flex items-center justify-center">
                    <Columns2 className="w-3.5 h-3.5 text-[#2563EB]" />
                  </div>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={compareSplit}
                  onChange={(e) => setCompareSplit(Number(e.target.value))}
                  aria-label="Before and after split comparison position"
                  className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize"
                />
              </>
            )}
          </div>
        </div>

        {/* Subtle Recording Toast */}
        {recordNotice && (
          <div
            role="status"
            className="absolute bottom-4 left-1/2 -translate-x-1/2 px-3.5 py-2 rounded-md bg-neutral-900 text-white text-xs font-medium shadow-lg"
          >
            {recordNotice}
          </div>
        )}
      </div>

      {/* Bottom Interactive Timeline Scrubber + Unboxed Live Vector Readout */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 px-4 py-2.5 bg-white border-t border-neutral-200">
        <div className="flex items-center gap-3 flex-1 min-w-0">
          <label
            htmlFor="stroke-timeline"
            className="text-[11px] font-medium text-neutral-500 whitespace-nowrap shrink-0"
          >
            Stroke Timeline
          </label>
          <input
            id="stroke-timeline"
            type="range"
            min={0}
            max={1000}
            value={Math.round(progress * 1000)}
            onChange={(e) => {
              setIsPlaying(false);
              setProgress(Number(e.target.value) / 1000);
            }}
            disabled={!result || isRendering}
            className="studio-slider flex-1 min-w-[120px]"
          />
          <span className="text-[11px] font-mono tabular-nums text-neutral-500 w-9 text-right shrink-0">
            {Math.round(progress * 100)}%
          </span>
        </div>

        {/* Clean Unboxed Metadata (Zero-Pill Discipline) */}
        <div
          data-testid="live-vector-stats"
          className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] sm:text-xs font-mono tabular-nums text-neutral-600"
        >
          <span>{liveStats.anchors.toLocaleString()} anchors</span>
          <span aria-hidden="true" className="text-neutral-300">·</span>
          <span>{liveStats.paths} paths</span>
          {result && !isRendering && (
            <>
              <span aria-hidden="true" className="text-neutral-300">·</span>
              <span>{result.quality.strokeCount.toLocaleString()} strokes</span>
              <span aria-hidden="true" className="text-neutral-300">·</span>
              <span>{(result.quality.svgBytes / 1024).toFixed(0)} KB SVG</span>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
