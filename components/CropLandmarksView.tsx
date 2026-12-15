'use client';

import React, { useRef, useState } from 'react';
import { RotateCcw, Check } from 'lucide-react';
import { clamp } from '@/lib/engine/image-ops';
import type { CropRegion, FaceLandmarks } from '@/lib/engine/types';

type CropLandmarksViewProps = {
  imageSrc: string;
  crop: CropRegion;
  landmarks: FaceLandmarks | null;
  onApply: (nextCrop: CropRegion, nextLandmarks: Partial<FaceLandmarks> | null) => void;
};

type DragHandle =
  | 'headCenter'
  | 'leftEye'
  | 'rightEye'
  | 'noseTip'
  | 'mouthCenter'
  | 'chin'
  | null;

export default function CropLandmarksView({
  imageSrc,
  crop,
  landmarks,
  onApply,
}: CropLandmarksViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [localCrop, setLocalCrop] = useState<CropRegion>(crop);
  const [localLm, setLocalLm] = useState<FaceLandmarks | null>(landmarks);
  const [dragging, setDragging] = useState<DragHandle>(null);

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!dragging || !containerRef.current || !localLm) return;
    const rect = containerRef.current.getBoundingClientRect();
    const nx = clamp((e.clientX - rect.left) / rect.width, 0.08, 0.92);
    const ny = clamp((e.clientY - rect.top) / rect.height, 0.08, 0.92);

    setLocalLm({
      ...localLm,
      autoDetected: false,
      [dragging]: { x: nx, y: ny },
    });
  };

  const handleZoomChange = (scaleFrac: number) => {
    // Scale crop around center
    const w = clamp(1 / scaleFrac, 0.45, 1);
    const h = w;
    const cx = localCrop.x + localCrop.width * 0.5;
    const cy = localCrop.y + localCrop.height * 0.5;
    const x = clamp(cx - w * 0.5, 0, 1 - w);
    const y = clamp(cy - h * 0.5, 0, 1 - h);
    setLocalCrop({ x, y, width: w, height: h });
  };

  const zoomLevel = Number((1 / Math.max(0.45, localCrop.width)).toFixed(2));

  const landmarkPoints: Array<{ key: Exclude<DragHandle, null>; label: string; color: string }> = [
    { key: 'leftEye', label: 'Left Eye', color: '#2563EB' },
    { key: 'rightEye', label: 'Right Eye', color: '#2563EB' },
    { key: 'noseTip', label: 'Nose Tip', color: '#0F766E' },
    { key: 'mouthCenter', label: 'Mouth', color: '#D97706' },
    { key: 'chin', label: 'Chin', color: '#111111' },
  ];

  return (
    <div className="flex-1 overflow-y-auto bg-[#F4F4F2]">
      <div className="max-w-[1160px] mx-auto px-6 py-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Interactive Landmark & Framing Stage */}
        <div className="lg:col-span-7 bg-white border border-neutral-200 rounded-lg p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h1 className="font-display text-lg font-semibold text-neutral-950">
              Headshot Framing &amp; Facial Geometry Calibration
            </h1>
            <span className="text-xs text-neutral-500">
              Drag landmark pins to refine 3D surface flow
            </span>
          </div>

          <div
            ref={containerRef}
            onPointerMove={handlePointerMove}
            onPointerUp={() => setDragging(null)}
            onPointerLeave={() => setDragging(null)}
            className="relative mx-auto max-w-[460px] aspect-[3/4] rounded-md overflow-hidden border border-neutral-200 bg-neutral-100 select-none touch-none"
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={imageSrc}
              alt="Portrait calibration canvas"
              referrerPolicy="no-referrer"
              className="w-full h-full object-cover pointer-events-none"
              style={{
                transformOrigin: `${(localCrop.x + localCrop.width * 0.5) * 100}% ${(localCrop.y + localCrop.height * 0.5) * 100}%`,
                transform: `scale(${zoomLevel})`,
              }}
            />

            {/* Head Oval & Symmetry Guides SVG */}
            {localLm && (
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                <ellipse
                  cx={localLm.headCenter.x * 100}
                  cy={localLm.headCenter.y * 100}
                  rx={localLm.headRx * 100}
                  ry={localLm.headRy * 100}
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth="0.45"
                  strokeDasharray="1.8 1.2"
                />
                <line
                  x1={localLm.leftEye.x * 100}
                  y1={localLm.leftEye.y * 100}
                  x2={localLm.rightEye.x * 100}
                  y2={localLm.rightEye.y * 100}
                  stroke="#2563EB"
                  strokeWidth="0.35"
                  strokeOpacity="0.7"
                />
                <line
                  x1={localLm.headCenter.x * 100}
                  y1={(localLm.headCenter.y - localLm.headRy) * 100}
                  x2={localLm.chin.x * 100}
                  y2={localLm.chin.y * 100}
                  stroke="#2563EB"
                  strokeWidth="0.3"
                  strokeOpacity="0.55"
                />
              </svg>
            )}

            {/* Draggable Landmark Handles */}
            {localLm &&
              landmarkPoints.map((pt) => {
                const coord = localLm[pt.key];
                return (
                  <button
                    key={pt.key}
                    type="button"
                    aria-label={`Drag ${pt.label} landmark`}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      setDragging(pt.key);
                    }}
                    style={{
                      left: `${coord.x * 100}%`,
                      top: `${coord.y * 100}%`,
                      borderColor: pt.color,
                    }}
                    className="absolute -translate-x-1/2 -translate-y-1/2 w-5 h-5 rounded-full bg-white border-2 shadow-md cursor-move flex items-center justify-center hover:scale-110 transition-transform"
                  >
                    <span
                      className="w-1.5 h-1.5 rounded-full"
                      style={{ backgroundColor: pt.color }}
                    />
                  </button>
                );
              })}
          </div>
        </div>

        {/* Framing & Ellipsoid Sliders */}
        <div className="lg:col-span-5 bg-white border border-neutral-200 rounded-lg p-5 space-y-5">
          <div className="space-y-1">
            <h2 className="text-sm font-semibold text-neutral-950">Crop &amp; Head Ellipsoid</h2>
            <p className="text-xs text-neutral-500">
              Adjusting eye positions and head radii directly bends the 3D surface hatching
              streamlines and aligns specular eye catchlight shields.
            </p>
          </div>

          <div className="space-y-4">
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <label htmlFor="crop-zoom" className="font-medium text-neutral-700">
                  Headshot Zoom
                </label>
                <span className="font-mono tabular-nums text-neutral-500">{zoomLevel}×</span>
              </div>
              <input
                id="crop-zoom"
                type="range"
                min={1}
                max={2}
                step={0.05}
                value={zoomLevel}
                onChange={(e) => handleZoomChange(Number(e.target.value))}
                className="studio-slider w-full"
              />
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <label htmlFor="crop-pan-x" className="font-medium text-neutral-700">
                  Horizontal Framing
                </label>
                <span className="font-mono tabular-nums text-neutral-500">
                  {Math.round(localCrop.x * 100)}%
                </span>
              </div>
              <input
                id="crop-pan-x"
                type="range"
                min={0}
                max={Math.max(0.01, Number((1 - localCrop.width).toFixed(2)))}
                step={0.01}
                value={localCrop.x}
                disabled={localCrop.width >= 0.99}
                onChange={(e) => setLocalCrop({ ...localCrop, x: Number(e.target.value) })}
                className="studio-slider w-full"
              />
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <label htmlFor="crop-pan-y" className="font-medium text-neutral-700">
                  Vertical Framing
                </label>
                <span className="font-mono tabular-nums text-neutral-500">
                  {Math.round(localCrop.y * 100)}%
                </span>
              </div>
              <input
                id="crop-pan-y"
                type="range"
                min={0}
                max={Math.max(0.01, Number((1 - localCrop.height).toFixed(2)))}
                step={0.01}
                value={localCrop.y}
                disabled={localCrop.height >= 0.99}
                onChange={(e) => setLocalCrop({ ...localCrop, y: Number(e.target.value) })}
                className="studio-slider w-full"
              />
            </div>

            {localLm && (
              <>
                <div className="pt-3 border-t border-neutral-100 space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <label htmlFor="head-rx" className="font-medium text-neutral-700">
                      Head Oval Width
                    </label>
                    <span className="font-mono tabular-nums text-neutral-500">
                      {Math.round(localLm.headRx * 100)}%
                    </span>
                  </div>
                  <input
                    id="head-rx"
                    type="range"
                    min={0.14}
                    max={0.34}
                    step={0.01}
                    value={localLm.headRx}
                    onChange={(e) =>
                      setLocalLm({ ...localLm, autoDetected: false, headRx: Number(e.target.value) })
                    }
                    className="studio-slider w-full"
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <label htmlFor="head-ry" className="font-medium text-neutral-700">
                      Head Oval Height
                    </label>
                    <span className="font-mono tabular-nums text-neutral-500">
                      {Math.round(localLm.headRy * 100)}%
                    </span>
                  </div>
                  <input
                    id="head-ry"
                    type="range"
                    min={0.16}
                    max={0.38}
                    step={0.01}
                    value={localLm.headRy}
                    onChange={(e) =>
                      setLocalLm({ ...localLm, autoDetected: false, headRy: Number(e.target.value) })
                    }
                    className="studio-slider w-full"
                  />
                </div>
              </>
            )}
          </div>

          <div className="pt-4 border-t border-neutral-200 flex items-center justify-between gap-3">
            <button
              type="button"
              onClick={() => {
                const resetCrop = { x: 0, y: 0, width: 1, height: 1 };
                setLocalCrop(resetCrop);
                onApply(resetCrop, null);
              }}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-neutral-200 text-neutral-700 hover:bg-neutral-100 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Auto-Detect</span>
            </button>

            <button
              type="button"
              onClick={() => onApply(localCrop, localLm)}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium rounded-md bg-neutral-900 text-white hover:bg-neutral-800 cursor-pointer"
            >
              <Check className="w-3.5 h-3.5" />
              <span>Apply &amp; Re-Render</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
