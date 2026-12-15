import { clamp } from './image-ops';
import type {
  CropRegion,
  LayerId,
  OrientationField,
  PipelineResult,
  QualityPreset,
  RenderConfig,
  RgbaImageBuffer,
  VectorStroke,
} from './types';

import { countStrokeAnchors } from './svg-export';

export function getAnalysisWidth(quality: QualityPreset): number {
  if (quality === 'draft') return 640;
  if (quality === 'high') return 1080;
  return 880;
}

/**
 * Load an image URL or Object URL into an HTMLImageElement cleanly.
 */
export function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load portrait image.'));
    img.src = src;
  });
}

/**
 * Crop and resample an HTMLImageElement into an RgbaImageBuffer suitable for the
 * pure mathematical NPR engine, plus return a cropped preview DataURL for split compare.
 */
export function extractCroppedRgba(
  img: HTMLImageElement,
  crop: CropRegion,
  targetWidth: number
): { buffer: RgbaImageBuffer; previewDataUrl: string; croppedCanvas: HTMLCanvasElement } {
  const sx = Math.round(clamp(crop.x, 0, 0.9) * img.naturalWidth);
  const sy = Math.round(clamp(crop.y, 0, 0.9) * img.naturalHeight);
  const sw = Math.max(32, Math.round(clamp(crop.width, 0.1, 1 - crop.x) * img.naturalWidth));
  const sh = Math.max(32, Math.round(clamp(crop.height, 0.1, 1 - crop.y) * img.naturalHeight));

  const aspect = sh / sw;
  const width = targetWidth;
  const height = Math.max(64, Math.round(width * aspect));

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Unable to acquire 2D canvas context.');

  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, width, height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, width, height);

  const imgData = ctx.getImageData(0, 0, width, height);

  // Higher-res cropped preview for Split Compare curtain
  const prevW = 720;
  const prevH = Math.max(120, Math.round(prevW * aspect));
  const prevCanvas = document.createElement('canvas');
  prevCanvas.width = prevW;
  prevCanvas.height = prevH;
  const pCtx = prevCanvas.getContext('2d');
  let previewDataUrl = '';
  if (pCtx) {
    pCtx.fillStyle = '#FFFFFF';
    pCtx.fillRect(0, 0, prevW, prevH);
    pCtx.drawImage(img, sx, sy, sw, sh, 0, 0, prevW, prevH);
    previewDataUrl = prevCanvas.toDataURL('image/jpeg', 0.9);
  }

  return {
    buffer: { width, height, data: imgData.data },
    previewDataUrl,
    croppedCanvas: canvas,
  };
}

/**
 * Draw a single VectorStroke (either centerline Bezier or tapered fountain-nib ribbon)
 * onto a 2D canvas context with scale factor `scale`.
 */
function drawStrokeOnCanvas(
  ctx: CanvasRenderingContext2D,
  stroke: VectorStroke,
  scale: number,
  penStyle: RenderConfig['penStyle'],
  color: string,
  opacityOverride?: number,
  widthScale = 1
): void {
  const opacity = opacityOverride ?? stroke.opacity;

  // Closed compound cubic Bezier tonal shading stratum with even-odd highlight cutouts
  if (stroke.kind === 'fill') {
    const rings =
      stroke.compoundRings && stroke.compoundRings.length > 0
        ? stroke.compoundRings
        : [stroke.segments];
    ctx.beginPath();
    let hasAny = false;
    for (let r = 0; r < rings.length; r++) {
      const ring = rings[r];
      if (ring.length === 0) continue;
      hasAny = true;
      ctx.moveTo(ring[0].p0.x * scale, ring[0].p0.y * scale);
      for (let i = 0; i < ring.length; i++) {
        const seg = ring[i];
        ctx.bezierCurveTo(
          seg.c1.x * scale,
          seg.c1.y * scale,
          seg.c2.x * scale,
          seg.c2.y * scale,
          seg.p1.x * scale,
          seg.p1.y * scale
        );
      }
      ctx.closePath();
    }
    if (!hasAny) return;
    ctx.fillStyle = color;
    ctx.globalAlpha = opacity;
    ctx.fill('evenodd');
    return;
  }

  if (penStyle === 'tapered' && stroke.points.length >= 2) {
    const pts = stroke.points;
    const n = pts.length;
    const leftX = new Float32Array(n);
    const leftY = new Float32Array(n);
    const rightX = new Float32Array(n);
    const rightY = new Float32Array(n);

    for (let i = 0; i < n; i++) {
      const p0 = pts[Math.max(0, i - 1)];
      const p1 = pts[Math.min(n - 1, i + 1)];
      const dx = p1.x - p0.x;
      const dy = p1.y - p0.y;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;
      const t = i / (n - 1);
      const env = Math.sin(Math.PI * t);
      const tipPressure = (1 - stroke.taper) + stroke.taper * Math.pow(Math.max(0.008, env), 0.76);
      const localW =
        stroke.pointWidths && stroke.pointWidths.length === n ? stroke.pointWidths[i] : stroke.width;
      const hw = Math.max(0.03, localW * 0.46 * tipPressure * widthScale) * scale;
      leftX[i] = pts[i].x * scale + nx * hw;
      leftY[i] = pts[i].y * scale + ny * hw;
      rightX[i] = pts[i].x * scale - nx * hw;
      rightY[i] = pts[i].y * scale - ny * hw;
    }

    ctx.beginPath();
    ctx.moveTo(leftX[0], leftY[0]);
    if (n === 2) {
      ctx.lineTo(leftX[1], leftY[1]);
      ctx.lineTo(rightX[1], rightY[1]);
      ctx.lineTo(rightX[0], rightY[0]);
    } else {
      for (let i = 1; i < n - 1; i++) {
        ctx.quadraticCurveTo(
          leftX[i],
          leftY[i],
          (leftX[i] + leftX[i + 1]) * 0.5,
          (leftY[i] + leftY[i + 1]) * 0.5
        );
      }
      ctx.lineTo(leftX[n - 1], leftY[n - 1]);
      ctx.lineTo(rightX[n - 1], rightY[n - 1]);
      for (let i = n - 2; i >= 1; i--) {
        ctx.quadraticCurveTo(
          rightX[i],
          rightY[i],
          (rightX[i] + rightX[i - 1]) * 0.5,
          (rightY[i] + rightY[i - 1]) * 0.5
        );
      }
      ctx.lineTo(rightX[0], rightY[0]);
    }
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.globalAlpha = opacity;
    ctx.fill();
    return;
  }

  // Smooth cubic Bezier centerline stroke
  if (stroke.segments.length === 0) return;
  ctx.beginPath();
  const s0 = stroke.segments[0];
  ctx.moveTo(s0.p0.x * scale, s0.p0.y * scale);
  for (let i = 0; i < stroke.segments.length; i++) {
    const seg = stroke.segments[i];
    ctx.bezierCurveTo(
      seg.c1.x * scale,
      seg.c1.y * scale,
      seg.c2.x * scale,
      seg.c2.y * scale,
      seg.p1.x * scale,
      seg.p1.y * scale
    );
  }
  ctx.strokeStyle = color;
  ctx.globalAlpha = opacity;
  ctx.lineWidth = Math.max(0.26, stroke.width * scale * 0.72 * widthScale);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.stroke();
}

export type ArtboardRenderOptions = {
  result: Pick<PipelineResult, 'width' | 'height' | 'pathGroups'>;
  config: RenderConfig;
  visibleLayers: Set<LayerId>;
  /** 0..1 progressive reveal fraction (1 = complete portrait) */
  progress: number;
  /** Show cobalt-blue Bezier anchor nodes & Arrow cursor on active path */
  showAnchors: boolean;
  /** Show subtle gallery frame header/footer matching reference artboard */
  showArtboardChrome: boolean;
  /** Custom title top-left */
  title?: string;
};

/**
 * Render the crisp gallery artboard with an animated cobalt-blue cubic Bezier
 * construction path and live Arrow cursor during the brief initial edge-analysis
 * frames before the first real portrait strokes arrive — eliminating static spinners!
 */
export function renderVectorPrepArtboard(
  canvas: HTMLCanvasElement,
  opts: {
    config: RenderConfig;
    phase: number;
    showArtboardChrome: boolean;
    title?: string;
  }
): void {
  const { config, phase, showArtboardChrome } = opts;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const cw = canvas.width;
  const ch = canvas.height;
  ctx.save();
  ctx.clearRect(0, 0, cw, ch);

  if (config.background === 'white') {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, cw, ch);
  } else if (config.background === 'paper') {
    ctx.fillStyle = '#FBF9F4';
    ctx.fillRect(0, 0, cw, ch);
  } else {
    const tile = Math.max(10, Math.round(cw * 0.018));
    ctx.fillStyle = '#F8F8F7';
    ctx.fillRect(0, 0, cw, ch);
    ctx.fillStyle = '#ECECE9';
    for (let y = 0; y < ch; y += tile) {
      for (let x = ((y / tile) % 2 === 0 ? 0 : tile); x < cw; x += tile * 2) {
        ctx.fillRect(x, y, tile, tile);
      }
    }
  }

  // Animated cobalt-blue cubic Bezier sketch guide curve + live Arrow cursor
  const cx = cw * 0.5;
  const cy = ch * 0.48;
  const rx = cw * 0.16;
  const ry = ch * 0.18;
  const t = clamp((phase % 1.4) / 1.4, 0.04, 1);

  const p0 = { x: cx - rx * 0.65, y: cy + ry * 0.72 };
  const c1 = { x: cx - rx * 1.12, y: cy - ry * 0.65 };
  const c2 = { x: cx + rx * 1.05, y: cy - ry * 0.85 };
  const p1 = { x: cx + rx * 0.72, y: cy + ry * 0.58 };

  const evalPt = (u: number) => {
    const mu = 1 - u;
    return {
      x: mu * mu * mu * p0.x + 3 * mu * mu * u * c1.x + 3 * mu * u * u * c2.x + u * u * u * p1.x,
      y: mu * mu * mu * p0.y + 3 * mu * mu * u * c1.y + 3 * mu * u * u * c2.y + u * u * u * p1.y,
    };
  };

  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  const steps = 28;
  for (let i = 1; i <= steps; i++) {
    const pt = evalPt((i / steps) * t);
    ctx.lineTo(pt.x, pt.y);
  }
  ctx.strokeStyle = '#2563EB';
  ctx.globalAlpha = 0.75;
  ctx.lineWidth = Math.max(1.2, cw * 0.0018);
  ctx.lineCap = 'round';
  ctx.stroke();

  // Anchor squares & tangent handle
  const tip = evalPt(t);
  const nodeR = Math.max(2.6, cw * 0.0042);
  ctx.globalAlpha = 0.95;
  ctx.strokeStyle = '#2563EB';
  ctx.fillStyle = '#FFFFFF';
  ctx.lineWidth = Math.max(1, cw * 0.0014);
  for (const pt of [p0, tip]) {
    ctx.fillRect(pt.x - nodeR * 0.5, pt.y - nodeR * 0.5, nodeR, nodeR);
    ctx.strokeRect(pt.x - nodeR * 0.5, pt.y - nodeR * 0.5, nodeR, nodeR);
  }

  // Tangent handle line
  const handlePt = {
    x: tip.x + (c2.x - tip.x) * 0.24,
    y: tip.y + (c2.y - tip.y) * 0.24,
  };
  ctx.beginPath();
  ctx.moveTo(tip.x, tip.y);
  ctx.lineTo(handlePt.x, handlePt.y);
  ctx.strokeStyle = 'rgba(37, 99, 235, 0.7)';
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(handlePt.x, handlePt.y, nodeR * 0.45, 0, Math.PI * 2);
  ctx.fillStyle = '#2563EB';
  ctx.fill();

  ctx.globalAlpha = 1;
  drawVectorArrowCursor(ctx, tip.x, tip.y, cw);

  if (showArtboardChrome) {
    const marginX = cw * 0.045;
    const topY = ch * 0.052;
    const botY = ch * 0.955;
    const titleSize = Math.max(12, Math.round(cw * 0.023));
    const metaSize = Math.max(10, Math.round(cw * 0.017));

    ctx.fillStyle = '#141414';
    ctx.font = `600 ${titleSize}px "Bricolage Grotesque", system-ui, sans-serif`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(opts.title || 'pen portrait', marginX, topY);

    ctx.fillStyle = '#737373';
    ctx.font = `500 ${metaSize}px "JetBrains Mono", ui-monospace, monospace`;
    ctx.textAlign = 'right';
    ctx.fillText('ARROW', cw - marginX, topY);

    ctx.fillStyle = '#525252';
    ctx.font = `500 ${metaSize}px "JetBrains Mono", ui-monospace, monospace`;
    ctx.textAlign = 'left';
    ctx.fillText('0 ANCHORS  ·  0 PATHS', marginX, botY);

    ctx.fillStyle = '#141414';
    ctx.font = `600 ${Math.round(titleSize * 0.96)}px "Bricolage Grotesque", system-ui, sans-serif`;
    ctx.textAlign = 'right';
    ctx.fillText('Plume', cw - marginX, botY);
  }

  ctx.restore();
}

/**
 * Render the complete or progressively animating vector portrait onto a high-DPI canvas,
 * complete with cobalt-blue Bezier anchor handles, active path highlight, sleek Arrow
 * vector cursor, and live ANCHORS · PATHS readout matching the studio reference.
 */
export function renderPortraitArtboard(
  canvas: HTMLCanvasElement,
  opts: ArtboardRenderOptions
): { visibleAnchors: number; visiblePaths: number; activeLayerLabel: string } {
  const { result, config, visibleLayers, progress, showAnchors, showArtboardChrome } = opts;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return { visibleAnchors: 0, visiblePaths: 0, activeLayerLabel: '' };
  }

  const cw = canvas.width;
  const ch = canvas.height;
  ctx.save();
  ctx.clearRect(0, 0, cw, ch);

  // Paper background
  if (config.background === 'white') {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, cw, ch);
  } else if (config.background === 'paper') {
    ctx.fillStyle = '#FBF9F4';
    ctx.fillRect(0, 0, cw, ch);
  } else {
    // Subtle transparent checkerboard in UI canvas
    const tile = Math.max(10, Math.round(cw * 0.018));
    ctx.fillStyle = '#F8F8F7';
    ctx.fillRect(0, 0, cw, ch);
    ctx.fillStyle = '#ECECE9';
    for (let y = 0; y < ch; y += tile) {
      for (let x = ((y / tile) % 2 === 0 ? 0 : tile); x < cw; x += tile * 2) {
        ctx.fillRect(x, y, tile, tile);
      }
    }
  }

  // Portrait drawing bounds inside artboard (leave breathing margin when chrome is shown)
  const padX = showArtboardChrome ? cw * 0.09 : cw * 0.03;
  const padTop = showArtboardChrome ? ch * 0.095 : ch * 0.03;
  const padBot = showArtboardChrome ? ch * 0.095 : ch * 0.03;
  const availW = cw - padX * 2;
  const availH = ch - padTop - padBot;

  const scale = Math.min(availW / result.width, availH / result.height);
  const drawW = result.width * scale;
  const drawH = result.height * scale;
  const offsetX = (cw - drawW) * 0.5;
  const offsetY = padTop + (availH - drawH) * 0.5;

  // Filter visible path groups
  const activeGroups = result.pathGroups.filter((g) => visibleLayers.has(g.layer));
  const totalGroups = activeGroups.length;
  const exactGroupPos = clamp(progress, 0, 1) * totalGroups;
  const completedGroupCount = Math.floor(exactGroupPos);
  const activeGroupIndex = progress < 1 && completedGroupCount < totalGroups ? completedGroupCount : -1;
  const activeGroupFrac = exactGroupPos - completedGroupCount;

  let visibleAnchors = 0;
  let visiblePaths = completedGroupCount;
  let activeLayerLabel = progress >= 1 ? 'COMPLETE' : 'ARROW';
  let cursorTip: { x: number; y: number } | null = null;

  ctx.save();
  ctx.translate(offsetX, offsetY);

  // 1. Draw all completed path groups in crisp ink
  for (let gi = 0; gi < completedGroupCount; gi++) {
    const group = activeGroups[gi];
    visibleAnchors += group.anchorCount;
    for (let si = 0; si < group.strokes.length; si++) {
      drawStrokeOnCanvas(ctx, group.strokes[si], scale, config.penStyle, config.inkColor);
    }
  }

  // 2. Active replay draws cobalt-blue Bezier anchors & Arrow cursor; completed portrait stays crisp pure ink
  // unless user scrubs back into replay or inspects nodes.

  // 3. Draw currently animating active path group in Cobalt Vector Blue + Anchor Nodes + Cursor!
  if (activeGroupIndex >= 0) {
    const group = activeGroups[activeGroupIndex];
    activeLayerLabel = group.label.toUpperCase();
    const isFillGroup = group.strokes.length > 0 && group.strokes[0].kind === 'fill';

    if (isFillGroup) {
      const st = group.strokes[0];
      const rings =
        st.compoundRings && st.compoundRings.length > 0 ? st.compoundRings : [st.segments];
      const ringsToShow = Math.max(1, Math.ceil(activeGroupFrac * rings.length));
      const subsetStroke: VectorStroke = {
        ...st,
        compoundRings: rings.slice(0, ringsToShow),
      };
      visibleAnchors += Math.round(countStrokeAnchors(st) * activeGroupFrac);

      // Draw translucent ink glaze fill
      drawStrokeOnCanvas(
        ctx,
        subsetStroke,
        scale,
        config.penStyle,
        config.inkColor,
        st.opacity * (0.45 + 0.55 * activeGroupFrac)
      );

      // Highlight active contour outline & square cobalt-blue Bezier anchor nodes
      if (showAnchors) {
        const activeRing = rings[Math.min(rings.length - 1, ringsToShow - 1)];
        if (activeRing && activeRing.length > 0) {
          ctx.beginPath();
          ctx.moveTo(activeRing[0].p0.x * scale, activeRing[0].p0.y * scale);
          for (let k = 0; k < activeRing.length; k++) {
            const seg = activeRing[k];
            ctx.bezierCurveTo(
              seg.c1.x * scale,
              seg.c1.y * scale,
              seg.c2.x * scale,
              seg.c2.y * scale,
              seg.p1.x * scale,
              seg.p1.y * scale
            );
          }
          ctx.closePath();
          ctx.strokeStyle = '#2563EB';
          ctx.globalAlpha = 0.82;
          ctx.lineWidth = Math.max(1.1, cw * 0.0014);
          ctx.stroke();

          const nodeR = Math.max(2.4, cw * 0.0038);
          const stride = Math.max(1, Math.floor(activeRing.length / 22));
          ctx.globalAlpha = 0.95;
          ctx.strokeStyle = '#2563EB';
          ctx.fillStyle = '#FFFFFF';
          ctx.lineWidth = Math.max(1, cw * 0.0013);
          for (let k = 0; k < activeRing.length; k += stride) {
            const px = activeRing[k].p0.x * scale;
            const py = activeRing[k].p0.y * scale;
            ctx.fillRect(px - nodeR * 0.5, py - nodeR * 0.5, nodeR, nodeR);
            ctx.strokeRect(px - nodeR * 0.5, py - nodeR * 0.5, nodeR, nodeR);
          }

          const tipIdx = Math.min(
            activeRing.length - 1,
            Math.floor(((activeGroupFrac * rings.length) % 1) * activeRing.length)
          );
          const tipSeg = activeRing[tipIdx];
          const ex = tipSeg.p1.x * scale;
          const ey = tipSeg.p1.y * scale;
          ctx.beginPath();
          ctx.moveTo(tipSeg.c2.x * scale, tipSeg.c2.y * scale);
          ctx.lineTo(ex, ey);
          ctx.strokeStyle = 'rgba(37, 99, 235, 0.72)';
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(tipSeg.c2.x * scale, tipSeg.c2.y * scale, nodeR * 0.45, 0, Math.PI * 2);
          ctx.fillStyle = '#2563EB';
          ctx.fill();
          cursorTip = { x: offsetX + ex, y: offsetY + ey };
        }
      } else {
        const activeRing = rings[Math.min(rings.length - 1, ringsToShow - 1)];
        if (activeRing && activeRing.length > 0) {
          const tipSeg = activeRing[activeRing.length - 1];
          cursorTip = { x: offsetX + tipSeg.p1.x * scale, y: offsetY + tipSeg.p1.y * scale };
        }
      }
      visiblePaths = completedGroupCount + 1;
    } else {
      const strokesToShow = Math.max(1, Math.ceil(activeGroupFrac * group.strokes.length));
      const highlightColor = showAnchors ? '#2563EB' : config.inkColor;

      for (let si = 0; si < strokesToShow; si++) {
        const st = group.strokes[si];
        visibleAnchors += countStrokeAnchors(st);
        drawStrokeOnCanvas(
          ctx,
          st,
          scale,
          config.penStyle,
          highlightColor,
          showAnchors ? Math.min(0.88, st.opacity + 0.35) : st.opacity,
          showAnchors ? 1.08 : 1
        );

        // Draw crisp square blue Bezier anchor points on the active path strokes
        if (showAnchors && si >= Math.max(0, strokesToShow - 18)) {
          const nodeR = Math.max(2.4, cw * 0.0038);
          ctx.globalAlpha = 0.95;
          ctx.strokeStyle = '#2563EB';
          ctx.fillStyle = '#FFFFFF';
          ctx.lineWidth = Math.max(1, cw * 0.0014);
          for (let k = 0; k < st.segments.length; k++) {
            const seg = st.segments[k];
            const px = seg.p0.x * scale;
            const py = seg.p0.y * scale;
            ctx.fillRect(px - nodeR * 0.5, py - nodeR * 0.5, nodeR, nodeR);
            ctx.strokeRect(px - nodeR * 0.5, py - nodeR * 0.5, nodeR, nodeR);
          }
          const lastSeg = st.segments[st.segments.length - 1];
          const ex = lastSeg.p1.x * scale;
          const ey = lastSeg.p1.y * scale;
          ctx.fillRect(ex - nodeR * 0.5, ey - nodeR * 0.5, nodeR, nodeR);
          ctx.strokeRect(ex - nodeR * 0.5, ey - nodeR * 0.5, nodeR, nodeR);

          // Draw Bezier tangent handle on the very tip stroke
          if (si === strokesToShow - 1) {
            ctx.beginPath();
            ctx.moveTo(lastSeg.c2.x * scale, lastSeg.c2.y * scale);
            ctx.lineTo(ex, ey);
            ctx.strokeStyle = 'rgba(37, 99, 235, 0.7)';
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(lastSeg.c2.x * scale, lastSeg.c2.y * scale, nodeR * 0.45, 0, Math.PI * 2);
            ctx.fillStyle = '#2563EB';
            ctx.fill();
            cursorTip = { x: offsetX + ex, y: offsetY + ey };
          }
        } else if (si === strokesToShow - 1) {
          const lastSeg = st.segments[st.segments.length - 1];
          cursorTip = { x: offsetX + lastSeg.p1.x * scale, y: offsetY + lastSeg.p1.y * scale };
        }
      }
      visiblePaths = completedGroupCount + 1;
    }
  }

  ctx.restore();
  ctx.globalAlpha = 1;

  // 4. Draw sleek reference-style "Arrow" vector cursor tracking active drawing tip
  if (showAnchors && cursorTip && progress < 1) {
    drawVectorArrowCursor(ctx, cursorTip.x, cursorTip.y, cw);
  }

  // 5. Minimalist artboard typography chrome matching reference video framing
  if (showArtboardChrome) {
    const marginX = cw * 0.045;
    const topY = ch * 0.052;
    const botY = ch * 0.955;
    const titleSize = Math.max(12, Math.round(cw * 0.023));
    const metaSize = Math.max(10, Math.round(cw * 0.017));

    ctx.fillStyle = '#141414';
    ctx.font = `600 ${titleSize}px "Bricolage Grotesque", system-ui, sans-serif`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(opts.title || 'pen portrait', marginX, topY);

    ctx.fillStyle = '#737373';
    ctx.font = `500 ${metaSize}px "JetBrains Mono", ui-monospace, monospace`;
    ctx.textAlign = 'right';
    ctx.fillText(progress < 1 ? 'ARROW' : 'VECTOR SVG', cw - marginX, topY);

    ctx.fillStyle = '#525252';
    ctx.font = `500 ${metaSize}px "JetBrains Mono", ui-monospace, monospace`;
    ctx.textAlign = 'left';
    ctx.fillText(
      `${visibleAnchors.toLocaleString()} ANCHORS  ·  ${visiblePaths} PATHS`,
      marginX,
      botY
    );

    ctx.fillStyle = '#141414';
    ctx.font = `600 ${Math.round(titleSize * 0.96)}px "Bricolage Grotesque", system-ui, sans-serif`;
    ctx.textAlign = 'right';
    ctx.fillText('Plume', cw - marginX, botY);
  }

  ctx.restore();
  return { visibleAnchors, visiblePaths, activeLayerLabel };
}

function drawVectorArrowCursor(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  canvasWidth: number
): void {
  const s = Math.max(0.75, canvasWidth / 900);
  ctx.save();
  ctx.translate(x, y);

  // Crisp pointer arrow with white halo
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(19 * s, 11 * s);
  ctx.lineTo(10.5 * s, 13 * s);
  ctx.lineTo(8 * s, 21.5 * s);
  ctx.closePath();
  ctx.fillStyle = '#111111';
  ctx.strokeStyle = '#FFFFFF';
  ctx.lineWidth = 2.4 * s;
  ctx.stroke();
  ctx.fill();

  // Compact dark label tag ("Arrow") matching reference
  const labelW = 68 * s;
  const labelH = 26 * s;
  const lx = 10 * s;
  const ly = 24 * s;
  const r = 6 * s;

  ctx.beginPath();
  ctx.roundRect(lx, ly, labelW, labelH, r);
  ctx.fillStyle = '#171717';
  ctx.shadowColor = 'rgba(0,0,0,0.22)';
  ctx.shadowBlur = 10 * s;
  ctx.shadowOffsetY = 3 * s;
  ctx.fill();

  ctx.shadowColor = 'transparent';
  ctx.fillStyle = '#FFFFFF';
  ctx.font = `600 ${Math.round(13 * s)}px "Plus Jakarta Sans", system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('Arrow', lx + labelW * 0.5, ly + labelH * 0.52);

  ctx.restore();
}

export type LabStageId =
  | '01-normalized'
  | '02-landmarks'
  | '03-xdog'
  | '04-etf'
  | '05-surface'
  | '06-primary-hatching'
  | '07-cross-hatching'
  | '08-hair-features'
  | '09-tonal-feedback'
  | '10-final-svg';

export const LAB_STAGES: Array<{
  id: LabStageId;
  number: string;
  title: string;
  summary: string;
  paperRef: string;
}> = [
  {
    id: '01-normalized',
    number: '01',
    title: 'Normalized Portrait & Foreground Mask',
    summary: 'Bilateral edge-preserving denoise, adaptive percentile tonal normalization, and connected border matting with bust vignette.',
    paperRef: 'Preprocessing Module A',
  },
  {
    id: '02-landmarks',
    number: '02',
    title: 'Facial Landmarks & Semantic Regions',
    summary: 'Estimated head oval, eye centers, catchlight shields, eyebrows, nose, lips, ears, hair, neck, and clothing probability masks.',
    paperRef: 'Facial Geometry Module B–C',
  },
  {
    id: '03-xdog',
    number: '03',
    title: 'Multiscale XDoG Contour Map',
    summary: 'Region-adaptive Extended Difference of Gaussians response suppressing noisy skin edges while sharpening eyes, lips, and collar.',
    paperRef: 'Winnemöller et al., 2012',
  },
  {
    id: '04-etf',
    number: '04',
    title: 'Edge Tangent Flow (ETF) Field',
    summary: 'Smoothed structure tensor minor eigenvectors refined through iterative bilateral tangent alignment.',
    paperRef: 'Kang, Lee & Chui (Coherent Line Drawing)',
  },
  {
    id: '05-surface',
    number: '05',
    title: '3D Facial Surface Orientation Field',
    summary: 'Ellipsoidal head curvature field blended axially with ETF so facial shading wraps around 3D cheek and jaw volume.',
    paperRef: 'Rosin & Lai, Portrait Engraving 2020',
  },
  {
    id: '06-primary-hatching',
    number: '06',
    title: 'Adaptive Primary Curved Hatching',
    summary: 'RK2 streamline integration seeded by variable-density importance sampling with occupancy collision spacing.',
    paperRef: 'Salisbury et al., SIGGRAPH 1997',
  },
  {
    id: '07-cross-hatching',
    number: '07',
    title: 'Multi-Pass Cross-Hatching',
    summary: 'Residual-error-driven secondary hatching pass offset from primary flow only where shadow tone remains under-inked.',
    paperRef: 'Engine 4 · Multi-Pass Shading',
  },
  {
    id: '08-hair-features',
    number: '08',
    title: 'Specialized Hair & Feature Strokes',
    summary: 'High-coherence hair strand groups with preserved specular highlights plus precision eye, brow, lip, and ear anatomy.',
    paperRef: 'Engine 7 · Region Intelligence',
  },
  {
    id: '09-tonal-feedback',
    number: '09',
    title: 'Tonal Feedback Residual Error Map',
    summary: 'Multiscale perceived rasterized ink compared against target artistic tone map (blue = light deficit, amber = over-inked).',
    paperRef: 'Engine 5 · Closed-Loop Tonal Optimization',
  },
  {
    id: '10-final-svg',
    number: '10',
    title: 'Optimized Bézier Vector Composite',
    summary: 'All 12 semantic layers fitted with Philip J. Schneider cubic Béziers, zero embedded rasters, ready for vector editors.',
    paperRef: 'Graphics Gems Curve Fitting',
  },
];

function drawOrientationQuivers(
  ctx: CanvasRenderingContext2D,
  field: OrientationField,
  mask: Float32Array,
  canvasW: number,
  canvasH: number,
  color: string,
  step = 11
): void {
  const sx = canvasW / field.width;
  const sy = canvasH / field.height;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1, canvasW / 320);
  ctx.lineCap = 'round';

  for (let y = Math.floor(step / 2); y < field.height; y += step) {
    for (let x = Math.floor(step / 2); x < field.width; x += step) {
      const idx = y * field.width + x;
      if (mask[idx] < 0.15) continue;
      const dx = field.tx[idx];
      const dy = field.ty[idx];
      const len = step * 0.42 * (0.45 + 0.55 * field.coherence[idx]);
      ctx.globalAlpha = 0.35 + 0.6 * field.coherence[idx];
      ctx.beginPath();
      ctx.moveTo((x - dx * len) * sx, (y - dy * len) * sy);
      ctx.lineTo((x + dx * len) * sx, (y + dy * len) * sy);
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

/**
 * Render any of the 10 Research Lab intermediate pipeline visualizations onto a canvas.
 */
export function renderLabStageCanvas(
  canvas: HTMLCanvasElement,
  result: PipelineResult,
  config: RenderConfig,
  stageId: LabStageId
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const { stages, width, height, landmarks } = result;
  const cw = canvas.width;
  const ch = canvas.height;
  ctx.clearRect(0, 0, cw, ch);
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, cw, ch);

  const putGrayField = (field: Float32Array, invert = false, tint?: [number, number, number]) => {
    const tmp = document.createElement('canvas');
    tmp.width = width;
    tmp.height = height;
    const tctx = tmp.getContext('2d');
    if (!tctx) return;
    const id = tctx.createImageData(width, height);
    for (let i = 0; i < width * height; i++) {
      const v = clamp(invert ? 1 - field[i] : field[i], 0, 1);
      const p = i * 4;
      if (tint) {
        id.data[p] = Math.round(255 - (255 - tint[0]) * v);
        id.data[p + 1] = Math.round(255 - (255 - tint[1]) * v);
        id.data[p + 2] = Math.round(255 - (255 - tint[2]) * v);
      } else {
        const g = Math.round(v * 255);
        id.data[p] = g;
        id.data[p + 1] = g;
        id.data[p + 2] = g;
      }
      id.data[p + 3] = 255;
    }
    tctx.putImageData(id, 0, 0);
    ctx.drawImage(tmp, 0, 0, cw, ch);
  };

  if (stageId === '01-normalized') {
    const masked = new Float32Array(width * height);
    for (let i = 0; i < masked.length; i++) {
      masked[i] = 1 - (1 - stages.normalizedLuminance[i]) * stages.foregroundMask[i];
    }
    putGrayField(masked, false);
    return;
  }

  if (stageId === '02-landmarks') {
    // Color-coded semantic region overlay on soft luminance base
    const tmp = document.createElement('canvas');
    tmp.width = width;
    tmp.height = height;
    const tctx = tmp.getContext('2d');
    if (tctx) {
      const id = tctx.createImageData(width, height);
      const { regions } = stages;
      for (let i = 0; i < width * height; i++) {
        const base = 255 - (1 - stages.normalizedLuminance[i]) * stages.foregroundMask[i] * 140;
        let r = base;
        let g = base;
        let b = base;
        const blend = (tr: number, tg: number, tb: number, w: number) => {
          const a = clamp(w * 0.55, 0, 0.72);
          r = r * (1 - a) + tr * a;
          g = g * (1 - a) + tg * a;
          b = b * (1 - a) + tb * a;
        };
        blend(180, 140, 110, regions.skin[i]);
        blend(37, 99, 235, regions.hair[i]);
        blend(15, 118, 110, regions.clothing[i]);
        blend(124, 58, 237, regions.neck[i]);
        blend(220, 38, 38, regions.eyes[i]);
        blend(217, 119, 6, regions.lips[i]);
        blend(5, 150, 105, regions.eyebrows[i]);

        const p = i * 4;
        id.data[p] = clamp(Math.round(r), 0, 255);
        id.data[p + 1] = clamp(Math.round(g), 0, 255);
        id.data[p + 2] = clamp(Math.round(b), 0, 255);
        id.data[p + 3] = 255;
      }
      tctx.putImageData(id, 0, 0);
      ctx.drawImage(tmp, 0, 0, cw, ch);
    }

    // Draw landmark geometry vectors
    ctx.strokeStyle = '#2563EB';
    ctx.lineWidth = Math.max(1.5, cw * 0.004);
    ctx.beginPath();
    ctx.ellipse(
      landmarks.headCenter.x * cw,
      landmarks.headCenter.y * ch,
      landmarks.headRx * cw,
      landmarks.headRy * ch,
      0,
      0,
      Math.PI * 2
    );
    ctx.stroke();

    const pts = [
      landmarks.leftEye,
      landmarks.rightEye,
      landmarks.noseTip,
      landmarks.mouthCenter,
      landmarks.chin,
    ];
    for (const pt of pts) {
      ctx.beginPath();
      ctx.arc(pt.x * cw, pt.y * ch, Math.max(3, cw * 0.011), 0, Math.PI * 2);
      ctx.fillStyle = '#FFFFFF';
      ctx.fill();
      ctx.strokeStyle = '#DC2626';
      ctx.stroke();
    }
    return;
  }

  if (stageId === '03-xdog') {
    putGrayField(stages.xdogMap, true);
    return;
  }

  if (stageId === '04-etf') {
    putGrayField(stages.normalizedLuminance, false);
    ctx.fillStyle = 'rgba(255,255,255,0.72)';
    ctx.fillRect(0, 0, cw, ch);
    drawOrientationQuivers(ctx, stages.etfField, stages.foregroundMask, cw, ch, '#1D4ED8', 10);
    return;
  }

  if (stageId === '05-surface') {
    putGrayField(stages.normalizedLuminance, false);
    ctx.fillStyle = 'rgba(255,255,255,0.75)';
    ctx.fillRect(0, 0, cw, ch);
    drawOrientationQuivers(ctx, stages.blendedField, stages.foregroundMask, cw, ch, '#0F766E', 10);
    return;
  }

  if (stageId === '06-primary-hatching') {
    renderPortraitArtboard(canvas, {
      result,
      config: { ...config, background: 'white' },
      visibleLayers: new Set<LayerId>(['primary-hatching', 'neck', 'clothing']),
      progress: 1,
      showAnchors: false,
      showArtboardChrome: false,
    });
    return;
  }

  if (stageId === '07-cross-hatching') {
    renderPortraitArtboard(canvas, {
      result,
      config: { ...config, background: 'white' },
      visibleLayers: new Set<LayerId>(['primary-hatching', 'cross-hatching']),
      progress: 1,
      showAnchors: false,
      showArtboardChrome: false,
    });
    return;
  }

  if (stageId === '08-hair-features') {
    renderPortraitArtboard(canvas, {
      result,
      config: { ...config, background: 'white' },
      visibleLayers: new Set<LayerId>(['hair', 'eyebrows', 'eyes', 'nose', 'lips', 'ears', 'face-contours']),
      progress: 1,
      showAnchors: false,
      showArtboardChrome: false,
    });
    return;
  }

  if (stageId === '09-tonal-feedback') {
    const tmp = document.createElement('canvas');
    tmp.width = width;
    tmp.height = height;
    const tctx = tmp.getContext('2d');
    if (tctx) {
      const id = tctx.createImageData(width, height);
      for (let i = 0; i < width * height; i++) {
        const err = stages.residualErrorMap[i]; // + under-inked (blue), - over-inked (amber)
        const mag = clamp(Math.abs(err) * 2.2, 0, 1);
        const p = i * 4;
        if (err >= 0) {
          id.data[p] = Math.round(248 - 210 * mag);
          id.data[p + 1] = Math.round(248 - 145 * mag);
          id.data[p + 2] = Math.round(248 - 10 * mag);
        } else {
          id.data[p] = Math.round(248 - 20 * mag);
          id.data[p + 1] = Math.round(248 - 135 * mag);
          id.data[p + 2] = Math.round(248 - 225 * mag);
        }
        id.data[p + 3] = 255;
      }
      tctx.putImageData(id, 0, 0);
      ctx.drawImage(tmp, 0, 0, cw, ch);
    }
    return;
  }

  // Stage 10: Complete Optimized Bezier Composite
  renderPortraitArtboard(canvas, {
    result,
    config: { ...config, background: 'white' },
    visibleLayers: new Set<LayerId>([
      'clothing',
      'neck',
      'face-contours',
      'primary-hatching',
      'cross-hatching',
      'hair',
      'ears',
      'nose',
      'lips',
      'eyebrows',
      'eyes',
      'fine-details',
    ]),
    progress: 1,
    showAnchors: false,
    showArtboardChrome: false,
  });
}
