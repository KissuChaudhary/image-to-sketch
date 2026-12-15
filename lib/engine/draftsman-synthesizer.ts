import { computeGradients, sampleAxialField } from './analysis';
import { fitCubicBezierPath } from './bezier';
import { clamp, gaussianBlur, sampleField, smoothstep } from './image-ops';
import type { IntrinsicPortraitFields } from './intrinsic-tone';
import { polygonArea } from './iso-contours';
import { fillPolygonMask } from './neural-perception';
import type { SeededRandom } from './prng';
import { OccupancyGrid } from './strokes';
import { computeTonalFeedback } from './tonal-feedback';
import type {
  AnatomicalMeshFeatures,
  FaceLandmarks,
  LayerId,
  OrientationField,
  RegionMasks,
  RenderConfig,
  Vec2,
  VectorStroke,
} from './types';

type DraftsmanContext = {
  width: number;
  height: number;
  /** Resolution scale relative to canonical 880px portrait grid */
  px: number;
  rawLum: Float32Array;
  intrinsic: IntrinsicPortraitFields;
  surfaceField: OrientationField;
  regions: RegionMasks;
  landmarks: FaceLandmarks;
  anatomy: AnatomicalMeshFeatures;
  config: RenderConfig;
  rng: SeededRandom;
  strokes: VectorStroke[];
  nextOrder: () => number;
};

export type SynthesizerOutput = {
  strokes: VectorStroke[];
  renderedToneBeforeFeedback: Float32Array;
  renderedToneAfterFeedback: Float32Array;
  residualErrorMap: Float32Array;
  tonalRmseBefore: number;
  tonalRmseAfter: number;
  inkCoveragePercent: number;
};

export type SynthesizerInput = {
  width: number;
  height: number;
  rawLum: Float32Array;
  intrinsic: IntrinsicPortraitFields;
  surfaceField: OrientationField;
  regions: RegionMasks;
  landmarks: FaceLandmarks;
  anatomy: AnatomicalMeshFeatures;
  config: RenderConfig;
  rng: SeededRandom;
};

/**
 * Emit a 100% pure vector pen stroke (zero flat Marching-Squares polygon fills anywhere!).
 * Supports optional per-vertex `pointWidths880` for continuous image-driven pressure swell.
 */
function pushPenStroke(
  ctx: DraftsmanContext,
  layer: LayerId,
  stratumKey: string,
  points: Vec2[],
  width880: number,
  opacity: number,
  taper: number,
  toleranceScale = 1.0,
  pointWidths880?: number[]
): void {
  if (points.length < 2) return;
  const tol = Math.max(0.30, ctx.config.curveTolerance * ctx.px * toleranceScale);
  const segments = fitCubicBezierPath(points, tol);
  if (segments.length === 0) return;

  const scaleW = ctx.px * ctx.config.penThickness;
  const minW = 0.12 * ctx.px;
  const maxW = 3.0 * ctx.px;
  const baseW = clamp(width880 * scaleW, minW, maxW);
  const pointWidths =
    pointWidths880 && pointWidths880.length === points.length
      ? pointWidths880.map((w) => clamp(w * scaleW, minW * 0.7, maxW))
      : undefined;

  const orderIndex = ctx.nextOrder();
  ctx.strokes.push({
    id: `${layer}-${orderIndex}`,
    layer,
    stratumKey,
    segments,
    points,
    width: baseW,
    pointWidths,
    opacity: clamp(opacity, 0.04, 0.98),
    taper: clamp(taper, 0, 1),
    orderIndex,
    kind: 'stroke',
  });
}

function pointInPolygon(pt: Vec2, poly: Vec2[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect =
      yi > pt.y !== yj > pt.y && pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function smoothPolyline(pts: Vec2[], passes = 2): Vec2[] {
  if (pts.length <= 2) return pts;
  let cur = pts;
  for (let p = 0; p < passes; p++) {
    const next: Vec2[] = new Array(cur.length);
    next[0] = cur[0];
    next[cur.length - 1] = cur[cur.length - 1];
    for (let i = 1; i < cur.length - 1; i++) {
      next[i] = {
        x: cur[i - 1].x * 0.23 + cur[i].x * 0.54 + cur[i + 1].x * 0.23,
        y: cur[i - 1].y * 0.23 + cur[i].y * 0.54 + cur[i + 1].y * 0.23,
      };
    }
    cur = next;
  }
  return cur;
}

function snapCurveToImageFeature(
  curve: Vec2[],
  lum: Float32Array,
  width: number,
  height: number,
  maxSearchPx: number,
  mode: 'valley' | 'edge'
): Vec2[] {
  if (curve.length < 2) return curve;
  const out: Vec2[] = new Array(curve.length);
  const steps = Math.max(2, Math.ceil(maxSearchPx));

  for (let i = 0; i < curve.length; i++) {
    const prev = curve[Math.max(0, i - 1)];
    const next = curve[Math.min(curve.length - 1, i + 1)];
    const tx = next.x - prev.x;
    const ty = next.y - prev.y;
    const len = Math.hypot(tx, ty) || 1;
    const nx = -ty / len;
    const ny = tx / len;

    let bestOffset = 0;
    let bestScore = -Infinity;

    for (let s = -steps; s <= steps; s++) {
      const off = (s / steps) * maxSearchPx;
      const sx = clamp(curve[i].x + nx * off, 2, width - 3);
      const sy = clamp(curve[i].y + ny * off, 2, height - 3);
      const distPenalty = Math.abs(off / Math.max(1, maxSearchPx)) * 0.09;

      let score = 0;
      if (mode === 'valley') {
        const cVal = sampleField(lum, width, height, sx, sy);
        const pVal = sampleField(lum, width, height, sx + nx * 1.5, sy + ny * 1.5);
        const mVal = sampleField(lum, width, height, sx - nx * 1.5, sy - ny * 1.5);
        score = (1 - cVal) * 0.65 + Math.max(0, 0.5 * (pVal + mVal) - cVal) * 1.85 - distPenalty;
      } else {
        const pVal = sampleField(lum, width, height, sx + nx * 1.4, sy + ny * 1.4);
        const mVal = sampleField(lum, width, height, sx - nx * 1.4, sy - ny * 1.4);
        score = Math.abs(pVal - mVal) * 1.65 - distPenalty;
      }

      if (score > bestScore) {
        bestScore = score;
        bestOffset = off;
      }
    }

    out[i] = {
      x: curve[i].x + nx * bestOffset,
      y: curve[i].y + ny * bestOffset,
    };
  }

  return smoothPolyline(out, 1);
}

type TracedFeatureLine = {
  points: Vec2[];
  pointStrengths: number[];
  pointDarkness: number[];
  avgStrength: number;
  avgDarkness: number;
};

/**
 * High-Definition Semantically Regulated Sub-Pixel Image Linework Extractor.
 *
 * Captures 100% of real photographic details (eyelids, eyelashes, iris rims, eyebrow slits,
 * nostril curls, alar creases, Cupid's bow, real lip parting & mouth corner dimples, ear folds,
 * glasses frames, collar ribs, shirt buttons/plackets, and full shoulder/neck silhouettes)
 * while STRICTLY suppressing one-sided illumination shadow-terminator scars on smooth skin!
 */
function extractArtistImageLinework(
  rawLum: Float32Array,
  detailLum: Float32Array,
  regions: RegionMasks,
  faceInteriorEroded: Float32Array,
  width: number,
  height: number,
  px: number,
  contourScale: number
): TracedFeatureLine[] {
  const n = width * height;
  const lumGrad = computeGradients(detailLum, width, height);
  const fgGrad = computeGradients(regions.foreground, width, height);
  const clothGrad = computeGradients(regions.clothing, width, height);
  const neckGrad = computeGradients(regions.neck, width, height);

  // Multi-scale dark-valley DoG responses (strictly positive in real physical creases/lines)
  const g0 = gaussianBlur(rawLum, width, height, Math.max(0.55, 0.68 * px));
  const g1 = gaussianBlur(rawLum, width, height, Math.max(1.2, 1.55 * px));
  const g2 = gaussianBlur(rawLum, width, height, Math.max(2.3, 3.1 * px));

  const response = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const fg = regions.foreground[i];
    if (fg < 0.08 || regions.catchlights[i] > 0.30) continue;

    // Never trace a cartoon helmet outline around or inside hair; hair edges come 100% from tapered strands!
    if (
      regions.hair[i] > 0.10 &&
      regions.eyes[i] < 0.25 &&
      regions.eyebrows[i] < 0.25 &&
      regions.ears[i] < 0.28 &&
      (!regions.accessories || regions.accessories[i] < 0.30)
    ) {
      continue;
    }

    const fineValley = Math.max(0, g1[i] - g0[i]);
    const midValley = Math.max(0, g2[i] - g1[i]);

    const featureFocus = clamp(
      regions.eyes[i] * 1.45 +
        regions.lips[i] * 1.25 +
        regions.nose[i] * 0.95 +
        regions.ears[i] * 1.15 +
        regions.eyebrows[i] * 0.65 +
        (regions.accessories ? regions.accessories[i] * 1.45 : 0),
      0,
      1.5
    );
    const clothFocus = regions.clothing[i];

    // CRITICAL ARTIST RULE:
    // On smooth interior skin away from eyes/nose/lips/ears/glasses, suppress one-sided step
    // gradients (`stepWeight -> 0.08`) so cheek/nose cast-shadow terminators NEVER get outlined,
    // while keeping narrow dark valleys (`valleyWeight = 1.0`) for real smile lines & dimples!
    const smoothInteriorSkin =
      clamp(faceInteriorEroded[i] * 1.25, 0, 1) * clamp(1 - featureFocus * 1.15, 0, 1);

    const stepWeight = (1 - smoothInteriorSkin * 0.90) * (0.85 + 0.45 * featureFocus + 0.25 * clothFocus);
    const valleyWeight = 1.0 + 0.65 * featureFocus + 0.35 * clothFocus - smoothInteriorSkin * 0.25;

    // Semantic silhouette boundary reinforcement (guarantees crisp full shoulders, collar & jaw!)
    const boundarySignal =
      fgGrad.mag[i] * (1 - regions.hair[i] * 0.85) * 1.35 +
      clothGrad.mag[i] * 0.95 +
      neckGrad.mag[i] * (1 - regions.hair[i]) * 0.55;

    const rawResp =
      lumGrad.mag[i] * 1.75 * stepWeight +
      (fineValley * 5.8 + midValley * 2.7) * valleyWeight +
      boundarySignal * 0.85;

    const darkBoost = 0.72 + 0.48 * (1 - detailLum[i]);
    response[i] = clamp(rawResp * darkBoost * clamp(fg * 1.25, 0, 1), 0, 2.0);
  }

  // 1px Directional Non-Maximum Suppression (NMS)
  const lowThresh = clamp(0.115 / Math.max(0.45, contourScale), 0.06, 0.22);
  const highThresh = clamp(0.245 / Math.max(0.45, contourScale), 0.13, 0.44);

  const nms = new Float32Array(n);
  const respGrad = computeGradients(response, width, height);

  for (let y = 2; y < height - 2; y++) {
    const row = y * width;
    for (let x = 2; x < width - 2; x++) {
      const idx = row + x;
      const v = response[idx];
      if (v < lowThresh) continue;

      let nx = lumGrad.gx[idx] + fgGrad.gx[idx] * 0.5;
      let ny = lumGrad.gy[idx] + fgGrad.gy[idx] * 0.5;
      let nlen = Math.hypot(nx, ny);
      if (nlen < 0.015) {
        nx = respGrad.gx[idx];
        ny = respGrad.gy[idx];
        nlen = Math.hypot(nx, ny);
      }
      if (nlen < 1e-5) continue;
      nx /= nlen;
      ny /= nlen;

      const p1 = sampleField(response, width, height, x + nx, y + ny);
      const p2 = sampleField(response, width, height, x - nx, y - ny);
      if (v >= p1 && v >= p2) {
        nms[idx] = v;
      }
    }
  }

  // Hysteresis connectivity
  const state = new Uint8Array(n);
  const stack: number[] = [];
  for (let i = 0; i < n; i++) {
    if (nms[i] >= highThresh) {
      state[i] = 2;
      stack.push(i);
    } else if (nms[i] >= lowThresh) {
      state[i] = 1;
    }
  }

  const dx8 = [-1, 0, 1, -1, 1, -1, 0, 1];
  const dy8 = [-1, -1, -1, 0, 0, 1, 1, 1];
  while (stack.length > 0) {
    const idx = stack.pop()!;
    const x = idx % width;
    const y = (idx - x) / width;
    if (x <= 1 || x >= width - 2 || y <= 1 || y >= height - 2) continue;
    for (let k = 0; k < 8; k++) {
      const nIdx = (y + dy8[k]) * width + (x + dx8[k]);
      if (state[nIdx] === 1) {
        state[nIdx] = 2;
        stack.push(nIdx);
      }
    }
  }

  const seeds: Array<{ idx: number; v: number }> = [];
  for (let i = 0; i < n; i++) {
    if (state[i] === 2) seeds.push({ idx: i, v: nms[i] });
  }
  seeds.sort((a, b) => b.v - a.v);

  const visited = new Uint8Array(n);
  const minPts = Math.max(4, Math.round(5.5 * px));
  const maxPts = Math.max(40, Math.round(145 * px));
  const lines: TracedFeatureLine[] = [];

  const traceDir = (sx: number, sy: number, idx0: number, initDx: number, initDy: number, limit: number): number[] => {
    const chain: number[] = [];
    let cx = sx;
    let cy = sy;
    let prevDx = initDx;
    let prevDy = initDy;
    void idx0;

    for (let step = 0; step < limit; step++) {
      let bestIdx = -1;
      let bestScore = -1;
      let bestDx = 0;
      let bestDy = 0;

      for (let k = 0; k < 8; k++) {
        const nx = cx + dx8[k];
        const ny = cy + dy8[k];
        if (nx <= 1 || nx >= width - 2 || ny <= 1 || ny >= height - 2) continue;
        const nIdx = ny * width + nx;
        if (state[nIdx] !== 2 || visited[nIdx]) continue;
        const slen = Math.hypot(dx8[k], dy8[k]);
        const ux = dx8[k] / slen;
        const uy = dy8[k] / slen;
        const dot = prevDx === 0 && prevDy === 0 ? 1 : ux * prevDx + uy * prevDy;
        if (dot < 0.32) continue;
        const score = (0.55 + 0.45 * dot) * (0.35 + nms[nIdx]);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = nIdx;
          bestDx = ux;
          bestDy = uy;
        }
      }

      // 2px bridge across tiny 1px NMS gap along clean edges
      if (bestIdx < 0 && (prevDx !== 0 || prevDy !== 0)) {
        const bx2 = Math.round(cx + prevDx * 2);
        const by2 = Math.round(cy + prevDy * 2);
        if (bx2 > 1 && bx2 < width - 2 && by2 > 1 && by2 < height - 2) {
          const bIdx = by2 * width + bx2;
          if (state[bIdx] === 2 && !visited[bIdx]) {
            bestIdx = bIdx;
            bestDx = prevDx;
            bestDy = prevDy;
          }
        }
      }

      if (bestIdx < 0) break;
      visited[bestIdx] = 1;
      chain.push(bestIdx);
      const bx = bestIdx % width;
      const by = (bestIdx - bx) / width;
      prevDx = prevDx * 0.58 + bestDx * 0.42;
      prevDy = prevDy * 0.58 + bestDy * 0.42;
      const plen = Math.hypot(prevDx, prevDy) || 1;
      prevDx /= plen;
      prevDy /= plen;
      cx = bx;
      cy = by;
    }
    return chain;
  };

  for (let s = 0; s < seeds.length; s++) {
    const seedIdx = seeds[s].idx;
    if (visited[seedIdx]) continue;
    visited[seedIdx] = 1;

    const sx = seedIdx % width;
    const sy = (seedIdx - sx) / width;
    let tx = -(lumGrad.gy[seedIdx] + fgGrad.gy[seedIdx] * 0.5);
    let ty = lumGrad.gx[seedIdx] + fgGrad.gx[seedIdx] * 0.5;
    const tlen = Math.hypot(tx, ty);
    if (tlen > 1e-4) {
      tx /= tlen;
      ty /= tlen;
    } else {
      tx = 0;
      ty = 0;
    }

    const half = Math.floor(maxPts * 0.5);
    const fwd = traceDir(sx, sy, seedIdx, tx, ty, half);
    const back = traceDir(sx, sy, seedIdx, -tx, -ty, half).reverse();
    const indices = [...back, seedIdx, ...fwd];
    if (indices.length < minPts) continue;

    let rawPts: Vec2[] = new Array(indices.length);
    const rawStr: number[] = new Array(indices.length);
    const rawDark: number[] = new Array(indices.length);
    let sumStr = 0;
    let sumDark = 0;

    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      const ix = idx % width;
      const iy = (idx - ix) / width;
      rawPts[i] = { x: ix + 0.5, y: iy + 0.5 };
      rawStr[i] = nms[idx];
      rawDark[i] = 1 - detailLum[idx];
      sumStr += rawStr[i];
      sumDark += rawDark[i];
    }

    rawPts = smoothPolyline(rawPts, 2);

    // Downsample cleanly (~1.7px spacing) preserving synchronized per-point strength & darkness
    const sampledPts: Vec2[] = [rawPts[0]];
    const sampledStr: number[] = [rawStr[0]];
    const sampledDark: number[] = [rawDark[0]];
    const minStep = Math.max(1.3, 1.65 * px);

    for (let i = 1; i < rawPts.length - 1; i++) {
      const last = sampledPts[sampledPts.length - 1];
      if (Math.hypot(rawPts[i].x - last.x, rawPts[i].y - last.y) >= minStep) {
        sampledPts.push(rawPts[i]);
        sampledStr.push(rawStr[i]);
        sampledDark.push(rawDark[i]);
      }
    }
    const lastI = rawPts.length - 1;
    sampledPts.push(rawPts[lastI]);
    sampledStr.push(rawStr[lastI]);
    sampledDark.push(rawDark[lastI]);

    if (sampledPts.length >= 2) {
      lines.push({
        points: sampledPts,
        pointStrengths: sampledStr,
        pointDarkness: sampledDark,
        avgStrength: sumStr / indices.length,
        avgDarkness: sumDark / indices.length,
      });
    }
  }

  return lines;
}

/**
 * Variable-Pressure Continuous Hatching Generator:
 * Every point `(x_k, y_k)` along a hatch stroke samples the local high-definition shade
 * field and modulates its local pen ribbon thickness (`pointWidths880[k]`) — so lines
 * naturally swell over darker micro-features (upper lip, philtrum, nostril shadow, eye bag,
 * cheek hollow, knit fold) and feather seamlessly to needle-thin whispers in halftones!
 */
function generateVariablePressureHatchStrokes(opts: {
  shadeField: Float32Array;
  mask: Float32Array;
  catchlights: Float32Array;
  excludeMask?: Float32Array;
  flowField: OrientationField;
  width: number;
  height: number;
  baseAngleDeg: number;
  angleOffsetDeg?: number;
  spacingPx: number;
  phaseOffset: number;
  threshold: number;
  minLenPx: number;
  maxLenPx: number;
  flowInflection: number;
  minWidth880: number;
  maxWidth880: number;
  rng: SeededRandom;
}): Array<{ points: Vec2[]; pointWidths880: number[]; avgShade: number }> {
  const {
    shadeField,
    mask,
    catchlights,
    excludeMask,
    flowField,
    width,
    height,
    baseAngleDeg,
    angleOffsetDeg = 0,
    spacingPx,
    phaseOffset,
    threshold,
    minLenPx,
    maxLenPx,
    flowInflection,
    minWidth880,
    maxWidth880,
    rng,
  } = opts;

  const totalAngleRad = ((baseAngleDeg + angleOffsetDeg) * Math.PI) / 180;
  const ux = Math.cos(totalAngleRad);
  const uy = Math.sin(totalAngleRad);
  const vx = -uy;
  const vy = ux;

  const cx = width * 0.5;
  const cy = height * 0.5;
  const diag = Math.hypot(width, height) * 0.55;
  const stepPx = Math.max(1.35, spacingPx * 0.42);
  const offsetRad = (angleOffsetDeg * Math.PI) / 180;

  const out: Array<{ points: Vec2[]; pointWidths880: number[]; avgShade: number }> = [];

  for (let vBase = -diag + phaseOffset * spacingPx; vBase <= diag; vBase += spacingPx) {
    const vLine = vBase + rng.signed() * spacingPx * 0.17;
    let pts: Vec2[] = [];
    let widths: number[] = [];
    let shadeSum = 0;
    let len = 0;
    let targetLen = rng.range(maxLenPx * 0.52, maxLenPx * 1.18);
    let cooldown = 0;
    let lateralDrift = 0;

    const flush = () => {
      if (pts.length >= 2 && len >= minLenPx) {
        out.push({
          points: pts,
          pointWidths880: widths,
          avgShade: shadeSum / pts.length,
        });
      }
      pts = [];
      widths = [];
      shadeSum = 0;
      len = 0;
      lateralDrift = 0;
      targetLen = rng.range(maxLenPx * 0.52, maxLenPx * 1.18);
    };

    for (let u = -diag; u <= diag; u += stepPx) {
      if (cooldown > 0) {
        cooldown -= stepPx;
        continue;
      }

      const baseX = cx + ux * u + vx * (vLine + lateralDrift);
      const baseY = cy + uy * u + vy * (vLine + lateralDrift);
      if (baseX < 2 || baseX >= width - 2 || baseY < 2 || baseY >= height - 2) {
        flush();
        continue;
      }

      if (sampleField(catchlights, width, height, baseX, baseY) > 0.18) {
        flush();
        continue;
      }
      const mVal = sampleField(mask, width, height, baseX, baseY);
      if (mVal < 0.18) {
        flush();
        continue;
      }
      if (excludeMask && sampleField(excludeMask, width, height, baseX, baseY) > 0.55) {
        flush();
        continue;
      }

      const s = sampleField(shadeField, width, height, baseX, baseY);
      // Soft entry/exit feathering hysteresis so strokes taper gradually into light planes
      const activeThresh = pts.length > 0 ? threshold * 0.78 : threshold;

      if (s >= activeThresh) {
        if (flowInflection > 0.01) {
          const dir = sampleAxialField(flowField, baseX, baseY, ux, uy, offsetRad);
          const crossDot = dir.dx * vx + dir.dy * vy;
          lateralDrift = clamp(
            lateralDrift + crossDot * stepPx * flowInflection,
            -spacingPx * 1.15,
            spacingPx * 1.15
          );
        }

        const pxPt = cx + ux * u + vx * (vLine + lateralDrift + rng.signed() * 0.14);
        const pyPt = cy + uy * u + vy * (vLine + lateralDrift + rng.signed() * 0.14);

        if (pts.length > 0) {
          const prev = pts[pts.length - 1];
          len += Math.hypot(pxPt - prev.x, pyPt - prev.y);
        }

        // Local tone-driven pressure swell!
        const excess = clamp((s - threshold * 0.75) / Math.max(0.12, 0.52 - threshold * 0.5), 0, 1);
        const localW = (minWidth880 + excess * (maxWidth800Or(maxWidth880, minWidth880))) * clamp(mVal * 1.3, 0.45, 1);

        pts.push({ x: pxPt, y: pyPt });
        widths.push(localW);
        shadeSum += s;

        if (len >= targetLen) {
          flush();
          cooldown = rng.range(stepPx * 0.75, stepPx * 1.9);
        }
      } else {
        flush();
      }
    }
    flush();
  }

  return out;
}

function maxWidth800Or(maxW: number, minW: number): number {
  return Math.max(0.02, maxW - minW);
}

/**
 * Continuous back-and-forth diagonal artist oscillation ribbons (`/\/\/\`)
 * with per-vertex tone-modulated line pressure (`pointWidths880`).
 */
function generateContinuousOscillationRibbons(opts: {
  shadeField: Float32Array;
  regionMask: Float32Array;
  catchlights: Float32Array;
  width: number;
  height: number;
  angleDeg: number;
  pitchPx: number;
  threshold: number;
  minChordPx: number;
  maxChordPx: number;
  minWidth880: number;
  maxWidth880: number;
  rng: SeededRandom;
}): Array<{ points: Vec2[]; pointWidths880: number[] }> {
  const {
    shadeField,
    regionMask,
    catchlights,
    width,
    height,
    angleDeg,
    pitchPx,
    threshold,
    minChordPx,
    maxChordPx,
    minWidth880,
    maxWidth880,
    rng,
  } = opts;

  const rad = (angleDeg * Math.PI) / 180;
  const ux = Math.cos(rad);
  const uy = Math.sin(rad);
  const vx = -uy;
  const vy = ux;

  const cx = width * 0.5;
  const cy = height * 0.5;
  const diag = Math.hypot(width, height) * 0.54;
  const uStep = Math.max(1.1, pitchPx * 0.5);

  type Chord = { v: number; u0: number; u1: number; used: boolean };
  const rows: Chord[][] = [];

  for (let v = -diag; v <= diag; v += pitchPx) {
    const rowChords: Chord[] = [];
    let inRun = false;
    let runStart = 0;
    let runLast = 0;

    const commitRun = () => {
      if (!inRun) return;
      inRun = false;
      const len = runLast - runStart;
      if (len >= minChordPx) {
        if (len <= maxChordPx) {
          rowChords.push({ v, u0: runStart, u1: runLast, used: false });
        } else {
          const pieces = Math.ceil(len / maxChordPx);
          const subLen = len / pieces;
          for (let p = 0; p < pieces; p++) {
            rowChords.push({
              v,
              u0: runStart + p * subLen,
              u1: runStart + (p + 1) * subLen - pitchPx * 0.3,
              used: false,
            });
          }
        }
      }
    };

    for (let u = -diag; u <= diag; u += uStep) {
      const x = cx + ux * u + vx * v;
      const y = cy + uy * u + vy * v;
      if (x < 2 || x >= width - 2 || y < 2 || y >= height - 2) {
        commitRun();
        continue;
      }
      if (sampleField(catchlights, width, height, x, y) > 0.2) {
        commitRun();
        continue;
      }
      const m = sampleField(regionMask, width, height, x, y);
      const s = sampleField(shadeField, width, height, x, y);
      if (m >= 0.22 && s >= threshold) {
        if (!inRun) {
          inRun = true;
          runStart = u;
        }
        runLast = u;
      } else {
        commitRun();
      }
    }
    commitRun();
    rows.push(rowChords);
  }

  const ribbons: Array<{ points: Vec2[]; pointWidths880: number[] }> = [];
  const toXY = (u: number, v: number): Vec2 => ({
    x: cx + ux * u + vx * v,
    y: cy + uy * u + vy * v,
  });

  for (let r = 0; r < rows.length; r++) {
    for (let c = 0; c < rows[r].length; c++) {
      const startChord = rows[r][c];
      if (startChord.used) continue;
      startChord.used = true;

      const chain: Chord[] = [startChord];
      let cur = startChord;
      let curRow = r;

      while (curRow + 1 < rows.length) {
        let bestNext: Chord | null = null;
        let bestOverlap = -Infinity;
        let foundRow = curRow + 1;

        for (let nr = curRow + 1; nr <= Math.min(rows.length - 1, curRow + 2); nr++) {
          for (const cand of rows[nr]) {
            if (cand.used) continue;
            const overlap = Math.min(cur.u1, cand.u1) - Math.max(cur.u0, cand.u0);
            const centerDist = Math.abs(0.5 * (cur.u0 + cur.u1) - 0.5 * (cand.u0 + cand.u1));
            if (overlap > -pitchPx * 1.8 && centerDist < maxChordPx * 0.72) {
              const score = overlap - centerDist * 0.35 - (nr - curRow - 1) * pitchPx * 2;
              if (score > bestOverlap) {
                bestOverlap = score;
                bestNext = cand;
                foundRow = nr;
              }
            }
          }
          if (bestNext) break;
        }

        if (!bestNext) break;
        bestNext.used = true;
        chain.push(bestNext);
        cur = bestNext;
        curRow = foundRow;
        if (chain.length >= 36) break;
      }

      if (chain.length < 3) continue;

      const pts: Vec2[] = [];
      const widths: number[] = [];
      let forward = true;

      const pushSampledPt = (u: number, v: number, isTurnaround: boolean) => {
        const pt = toXY(u, v);
        const s = sampleField(shadeField, width, height, pt.x, pt.y);
        const t = clamp((s - threshold * 0.8) / 0.38, 0, 1);
        const w = (minWidth880 + t * (maxWidth880 - minWidth880)) * (isTurnaround ? 0.72 : 1.0);
        pts.push(pt);
        widths.push(w);
      };

      for (let k = 0; k < chain.length; k++) {
        const ch = chain[k];
        const j0 = rng.signed() * pitchPx * 0.45;
        const j1 = rng.signed() * pitchPx * 0.45;
        const vJit = ch.v + rng.signed() * pitchPx * 0.14;
        const aU = ch.u0 + j0;
        const bU = ch.u1 + j1;
        const midU = (aU + bU) * 0.5;
        const bowV = vJit + (forward ? 1 : -1) * pitchPx * 0.12;

        if (forward) {
          pushSampledPt(aU, vJit, true);
          pushSampledPt(midU, bowV, false);
          pushSampledPt(bU, vJit, true);
        } else {
          pushSampledPt(bU, vJit, true);
          pushSampledPt(midU, bowV, false);
          pushSampledPt(aU, vJit, true);
        }
        forward = !forward;
      }

      ribbons.push({ points: pts, pointWidths880: widths });
    }
  }

  return ribbons;
}

/**
 * 100% Pure-Stroke Variable-Pressure Hair Lock Synthesizer (ZERO flat gray blobs!).
 * Modulates every point's ribbon thickness directly by local hair darkness `(1 - rawLum)`
 * and highlight sheen so strands coalesce into velvety jet-black lock cores while thinning
 * into gleaming individual fibers across wavy hair highlights and outer lock tips!
 */
function traceVariablePressureHairStrands(
  ctx: DraftsmanContext,
  opts: {
    stratumKey: string;
    gateField: Float32Array;
    minGate: number;
    seedStepPx: number;
    maxSeeds: number;
    stepPx: number;
    maxSteps: number;
    minSpacingPx: number;
    maxSpacingPx: number;
    minWidth880: number;
    maxWidth880: number;
    opacity: number;
    angleOffsetDeg?: number;
    taper: number;
  }
): void {
  const { width, height, rawLum, intrinsic, regions, rng } = ctx;
  const field = intrinsic.hairFlowField;
  const occupancy = new OccupancyGrid(width, height, Math.max(1, Math.round(ctx.px * 1.15)));
  const step = Math.max(1.5, opts.seedStepPx);
  const offsetRad = ((opts.angleOffsetDeg ?? 0) * Math.PI) / 180;

  const seeds: Array<{ x: number; y: number; g: number }> = [];
  for (let y = 3; y < height - 3; y += step) {
    for (let x = 3; x < width - 3; x += step) {
      const jx = clamp(x + rng.range(-step * 0.44, step * 0.44), 2, width - 3);
      const jy = clamp(y + rng.range(-step * 0.44, step * 0.44), 2, height - 3);
      const g = sampleField(opts.gateField, width, height, jx, jy);
      if (g >= opts.minGate) {
        seeds.push({ x: jx, y: jy, g });
      }
    }
  }

  // Deterministic Fisher-Yates spatial shuffle so lit locks, crown highlights, and silver hair
  // get the EXACT same spatial seed opportunity as dark shadow locks (never truncate lit hair!)
  for (let i = seeds.length - 1; i > 0; i--) {
    const j = Math.floor(rng.next() * (i + 1));
    const tmp = seeds[i];
    seeds[i] = seeds[j];
    seeds[j] = tmp;
  }
  if (seeds.length > opts.maxSeeds) seeds.length = opts.maxSeeds;

  for (let i = 0; i < seeds.length; i++) {
    const s = seeds[i];
    const spacing =
      opts.maxSpacingPx - clamp(s.g, 0, 1) * (opts.maxSpacingPx - opts.minSpacingPx);
    if (occupancy.isBlocked(s.x, s.y, spacing * 0.72, 1.10)) continue;

    const init = sampleAxialField(field, s.x, s.y, undefined, undefined, offsetRad);

    const walk = (sign: 1 | -1): Vec2[] => {
      const pts: Vec2[] = [];
      let x = s.x;
      let y = s.y;
      let prevDx = init.dx * sign;
      let prevDy = init.dy * sign;
      const half = Math.max(2, Math.floor(opts.maxSteps * 0.5));
      let outsideHairSteps = 0;

      for (let k = 0; k < half; k++) {
        const dir = sampleAxialField(field, x, y, prevDx, prevDy, offsetRad);
        let dx = prevDx * 0.58 + dir.dx * 0.42;
        let dy = prevDy * 0.58 + dir.dy * 0.42;
        const dlen = Math.hypot(dx, dy) || 1;
        dx /= dlen;
        dy /= dlen;

        if (dx * prevDx + dy * prevDy < 0.86) break;
        if (dx * init.dx * sign + dy * init.dy * sign < 0.46) break;

        const nx = x + dx * opts.stepPx;
        const ny = y + dy * opts.stepPx;
        if (nx < 2 || nx >= width - 2 || ny < 2 || ny >= height - 2) break;
        if (sampleField(regions.catchlights, width, height, nx, ny) > 0.2) break;
        if (sampleField(regions.eyes, width, height, nx, ny) > 0.35) break;

        // Allow natural 5-step (~10px) tapered flyaway extension along silhouette-neutralized strand tangent!
        const gateHere = sampleField(opts.gateField, width, height, nx, ny);
        if (gateHere < opts.minGate * 0.55) {
          outsideHairSteps++;
          if (outsideHairSteps > 5) break;
        } else {
          outsideHairSteps = 0;
        }
        if (k > 2 && occupancy.isBlocked(nx, ny, spacing * 0.66, 1.18)) break;

        pts.push({ x: nx, y: ny });
        x = nx;
        y = ny;
        prevDx = dx;
        prevDy = dy;
      }
      return pts;
    };

    const back = walk(-1).reverse();
    const fwd = walk(1);
    const poly = [...back, { x: s.x, y: s.y }, ...fwd];
    if (poly.length >= 3) {
      occupancy.markStroke(poly, 0.9);
      const pointWidths880 = poly.map((pt) => {
        const localDark = 1 - sampleField(rawLum, width, height, pt.x, pt.y);
        const localSheen = sampleField(intrinsic.hairSheen, width, height, pt.x, pt.y);
        const eff = clamp(localDark * (1 - localSheen * 0.65), 0, 1);
        return opts.minWidth880 + eff * (opts.maxWidth880 - opts.minWidth880);
      });
      const avgW =
        pointWidths880.reduce((acc, v) => acc + v, 0) / Math.max(1, pointWidths880.length);

      pushPenStroke(
        ctx,
        'hair',
        opts.stratumKey,
        poly,
        avgW,
        opts.opacity * (0.84 + 0.20 * s.g),
        opts.taper,
        1.0,
        pointWidths880
      );
    }
  }
}

function classifyImageLineLayer(
  pts: Vec2[],
  regions: RegionMasks,
  width: number,
  height: number
): { layer: LayerId; stratum: string; baseW: number; baseOp: number } {
  const mid = pts[Math.floor(pts.length * 0.5)];
  const x = mid.x;
  const y = mid.y;

  if (regions.accessories && sampleField(regions.accessories, width, height, x, y) > 0.38) {
    return { layer: 'face-contours', stratum: 'img-glasses-accessories', baseW: 0.92, baseOp: 0.88 };
  }
  if (sampleField(regions.eyes, width, height, x, y) > 0.34) {
    return { layer: 'eyes', stratum: 'img-eye-creases', baseW: 0.82, baseOp: 0.86 };
  }
  if (sampleField(regions.eyebrows, width, height, x, y) > 0.38) {
    return { layer: 'eyebrows', stratum: 'img-brow-structure', baseW: 0.64, baseOp: 0.68 };
  }
  if (sampleField(regions.lips, width, height, x, y) > 0.36) {
    return { layer: 'lips', stratum: 'img-lip-contours', baseW: 0.78, baseOp: 0.80 };
  }
  if (sampleField(regions.nose, width, height, x, y) > 0.38) {
    return { layer: 'nose', stratum: 'img-nose-creases', baseW: 0.68, baseOp: 0.72 };
  }
  if (sampleField(regions.ears, width, height, x, y) > 0.36) {
    return { layer: 'ears', stratum: 'img-ear-folds', baseW: 0.68, baseOp: 0.72 };
  }
  if (sampleField(regions.clothing, width, height, x, y) > 0.30) {
    return { layer: 'clothing', stratum: 'img-garment-seams', baseW: 0.78, baseOp: 0.72 };
  }
  if (sampleField(regions.neck, width, height, x, y) > 0.36) {
    return { layer: 'neck', stratum: 'img-neck-contours', baseW: 0.68, baseOp: 0.64 };
  }
  return { layer: 'face-contours', stratum: 'img-facial-creases', baseW: 0.62, baseOp: 0.62 };
}

/**
 * Master 8-Act Zero-Blob Image-Faithful Portrait Draftsman Generator.
 * 100% pure calligraphic pen strokes — zero flat gray or black polygon fills!
 */
function* executeEightActsGenerator(
  opts: SynthesizerInput
): Generator<{ strokes: VectorStroke[]; label: string; fraction: number }, SynthesizerOutput, void> {
  const { width, height, rawLum, intrinsic, surfaceField, regions, landmarks, anatomy, config, rng } = opts;
  const px = width / 880;
  let orderCounter = 0;

  const ctx: DraftsmanContext = {
    width,
    height,
    px,
    rawLum,
    intrinsic,
    surfaceField,
    regions,
    landmarks,
    anatomy,
    config,
    rng,
    strokes: [],
    nextOrder: () => orderCounter++,
  };

  const density = clamp(config.shadowDensity, 0.35, 1.65);
  const contourScale = clamp(config.contourWeight, 0.3, 1.65);
  const hairScale = clamp(config.hairDetail, 0.35, 1.65);

  const faceInterior = new Float32Array(width * height);
  fillPolygonMask(anatomy.faceOval, faceInterior, width, height, 1);
  const faceInteriorEroded = gaussianBlur(faceInterior, width, height, Math.max(3, 14 * px));

  // Extract ALL high-definition real photographic linework up front so each Act emits its exact region's lines!
  const allImageLines = extractArtistImageLinework(
    rawLum,
    intrinsic.detailIllumination,
    regions,
    faceInteriorEroded,
    width,
    height,
    px,
    contourScale
  );

  const linesByLayer = new Map<LayerId, Array<{ line: TracedFeatureLine; meta: ReturnType<typeof classifyImageLineLayer> }>>();
  for (const line of allImageLines) {
    const meta = classifyImageLineLayer(line.points, regions, width, height);
    const arr = linesByLayer.get(meta.layer) ?? [];
    arr.push({ line, meta });
    linesByLayer.set(meta.layer, arr);
  }

  const emitImageLinesForLayer = (layer: LayerId) => {
    const items = linesByLayer.get(layer);
    if (!items) return;
    for (const { line, meta } of items) {
      const pointWidths880 = line.points.map((_, k) => {
        const str = clamp(line.pointStrengths[k] * 1.4, 0, 1.2);
        const dk = clamp(line.pointDarkness[k], 0, 1);
        return (meta.baseW * (0.48 + 0.42 * str + 0.45 * dk)) * contourScale;
      });
      const avgW =
        pointWidths880.reduce((a, b) => a + b, 0) / Math.max(1, pointWidths880.length);
      const op = clamp(
        meta.baseOp * (0.62 + 0.32 * line.avgStrength + 0.28 * line.avgDarkness),
        0.26,
        0.94
      );
      pushPenStroke(ctx, layer, meta.stratum, line.points, avgW, op, 0.80, 0.92, pointWidths880);
    }
  };

  // =========================================================================
  // ACT 1: FULL BUST, SHOULDER SILHOUETTE, GARMENT SEAMS & SCULPTED CLOTHING HATCHING
  // Eliminates the "hanging head" by rendering complete shoulders, collar ribs,
  // buttons, plackets, and multi-directional garment fold hatching!
  // =========================================================================
  emitImageLinesForLayer('clothing');

  // Explicit outer shoulder slope reinforcement so even soft-lit shirts have grounded shoulder architecture
  const chinY = landmarks.chin.y * height;
  const chinX = landmarks.chin.x * width;
  const shColStep = Math.max(3, Math.round(8 * px));
  const leftShoulderPts: Vec2[] = [];
  const rightShoulderPts: Vec2[] = [];

  for (let x = 8; x < width - 8; x += shColStep) {
    let topClothY = -1;
    for (let y = Math.max(4, Math.floor(chinY + 6 * px)); y <= Math.min(height - 6, Math.floor(height * 0.94)); y += 2) {
      const idx = y * width + x;
      if (regions.clothing[idx] > 0.40 && regions.foreground[idx] > 0.35 && regions.hair[idx] < 0.45) {
        topClothY = y;
        break;
      }
    }
    if (topClothY > 0) {
      if (x < chinX - 20 * px) leftShoulderPts.push({ x, y: topClothY });
      else if (x > chinX + 20 * px) rightShoulderPts.push({ x, y: topClothY });
    }
  }
  for (const shPts of [leftShoulderPts, rightShoulderPts]) {
    if (shPts.length >= 4) {
      const sm = smoothPolyline(shPts, 2);
      pushPenStroke(ctx, 'clothing', 'act1-shoulder-silhouette', sm, 0.86 * contourScale, 0.74, 0.72, 1.5);
    }
  }

  // 3-Pass Airy-Yet-Grounded Garment Hatching (crisp individual strokes along folds & shoulder planes!)
  const clothSpacing = Math.max(2.6, (6.4 * px) / Math.pow(density, 0.48));
  const clothPasses: Array<{ key: string; angle: number; phase: number; thresh: number; minW: number; maxW: number; op: number; maxL: number; flow: number }> = [
    { key: 'act1-cloth-hatch-1', angle: -48, phase: 0.0, thresh: 0.065, minW: 0.30, maxW: 0.66, op: 0.36, maxL: 64, flow: 0.28 },
    { key: 'act1-cloth-hatch-2', angle: -48, phase: 0.5, thresh: 0.195, minW: 0.36, maxW: 0.76, op: 0.46, maxL: 48, flow: 0.30 },
    { key: 'act1-cloth-cross', angle: -22, phase: 0.35, thresh: 0.295, minW: 0.36, maxW: 0.78, op: 0.48, maxL: 34, flow: 0.18 },
  ];
  for (const cp of clothPasses) {
    const strokes = generateVariablePressureHatchStrokes({
      shadeField: intrinsic.clothShade,
      mask: regions.clothing,
      catchlights: regions.catchlights,
      flowField: intrinsic.clothFlowField,
      width,
      height,
      baseAngleDeg: cp.angle,
      spacingPx: clothSpacing,
      phaseOffset: cp.phase,
      threshold: clamp(cp.thresh / Math.pow(density, 0.32), 0.03, 0.48),
      minLenPx: Math.max(4, 9 * px),
      maxLenPx: Math.max(14, cp.maxL * px),
      flowInflection: cp.flow,
      minWidth880: cp.minW,
      maxWidth880: cp.maxW,
      rng,
    });
    for (const st of strokes) {
      const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
      pushPenStroke(ctx, 'clothing', cp.key, st.points, avgW, cp.op, 0.86, 1.15, st.pointWidths880);
    }
  }

  yield { strokes: ctx.strokes, label: 'Sketching shoulders & garment folds', fraction: 0.28 };

  // =========================================================================
  // ACT 2: NECK STRUCTURE & CONTINUOUS BACK-AND-FORTH CAST-SHADOW SHADING
  // =========================================================================
  emitImageLinesForLayer('neck');

  const neckRibbons1 = generateContinuousOscillationRibbons({
    shadeField: intrinsic.neckShade,
    regionMask: regions.neck,
    catchlights: regions.catchlights,
    width,
    height,
    angleDeg: -53,
    pitchPx: Math.max(1.6, (2.7 * px) / Math.pow(density, 0.5)),
    threshold: clamp(0.15 / Math.pow(density, 0.35), 0.09, 0.24),
    minChordPx: Math.max(4, 8 * px),
    maxChordPx: Math.max(18, 72 * px),
    minWidth880: 0.38,
    maxWidth880: 0.80,
    rng,
  });
  for (const rib of neckRibbons1) {
    const avgW = rib.pointWidths880.reduce((a, b) => a + b, 0) / rib.pointWidths880.length;
    pushPenStroke(ctx, 'neck', 'act2-neck-osc-primary', rib.points, avgW, 0.44, 0.42, 0.9, rib.pointWidths880);
  }

  const neckRibbons2 = generateContinuousOscillationRibbons({
    shadeField: intrinsic.neckShade,
    regionMask: regions.neck,
    catchlights: regions.catchlights,
    width,
    height,
    angleDeg: -25,
    pitchPx: Math.max(1.7, (2.9 * px) / Math.pow(density, 0.5)),
    threshold: clamp(0.28 / Math.pow(density, 0.35), 0.17, 0.40),
    minChordPx: Math.max(4, 7.5 * px),
    maxChordPx: Math.max(16, 60 * px),
    minWidth880: 0.42,
    maxWidth880: 0.86,
    rng,
  });
  for (const rib of neckRibbons2) {
    const avgW = rib.pointWidths880.reduce((a, b) => a + b, 0) / rib.pointWidths880.length;
    pushPenStroke(ctx, 'neck', 'act2-neck-osc-cross', rib.points, avgW, 0.48, 0.42, 0.9, rib.pointWidths880);
  }

  yield { strokes: ctx.strokes, label: 'Shading neck anatomy', fraction: 0.36 };

  // =========================================================================
  // ACT 3: FACIAL EXPRESSION CREASES & EYEGLASSES (CLEAN SILKY SKIN PREP)
  // =========================================================================
  emitImageLinesForLayer('face-contours');

  yield { strokes: ctx.strokes, label: 'Sculpting facial planes', fraction: 0.44 };

  // =========================================================================
  // ACT 4: 100% PURE-STROKE FIBROUS HAIR & BEARD SYNTHESIS (100% COVERAGE!)
  // Spatial Fisher-Yates seeding guarantees EVERY lit lock, crown highlight, and
  // silver wave gets crisp individual strands, while dark locks stay fibrous!
  // =========================================================================
  let hairPixels = 0;
  for (let i = 0; i < regions.hair.length; i++) {
    if (regions.hair[i] > 0.15) hairPixels++;
  }
  const hairAreaScale = clamp(hairPixels / Math.max(1, width * height * 0.105), 0.95, 2.35);
  const effHairScale = hairScale * hairAreaScale;

  // Pass 1: Complete spatial hair foundation (covers 100% of hair including lit waves & silver locks!)
  const hairBaseGate = new Float32Array(width * height);
  for (let i = 0; i < hairBaseGate.length; i++) {
    const h = regions.hair[i];
    const fadeStubble =
      h > 0.025 && h < 0.35 ? clamp((0.68 - rawLum[i]) * 1.4, 0, 0.75) * smoothstep(0.02, 0.20, h) : 0;
    hairBaseGate[i] = Math.max(
      h > 0.10 ? clamp(0.32 + 0.68 * (1 - rawLum[i]), 0.25, 1) * smoothstep(0.08, 0.28, h) : 0,
      fadeStubble
    );
  }
  traceVariablePressureHairStrands(ctx, {
    stratumKey: 'act4-hair-base-strands',
    gateField: hairBaseGate,
    minGate: 0.16,
    seedStepPx: 2.5 * px,
    maxSeeds: Math.round(4200 * effHairScale),
    stepPx: 2.2 * px,
    maxSteps: 44,
    minSpacingPx: (1.65 * px) / Math.pow(hairScale, 0.45),
    maxSpacingPx: (2.75 * px) / Math.pow(hairScale, 0.45),
    minWidth880: 0.28,
    maxWidth880: 0.62,
    opacity: 0.48,
    taper: 0.95,
  });

  // Pass 2: Medium-dark directional hair locks (anchored to true photo darkness `1 - rawLum`)
  const midHairGate = new Float32Array(width * height);
  for (let i = 0; i < midHairGate.length; i++) {
    const h = regions.hair[i];
    if (h < 0.05) continue;
    const trueDark = 1 - rawLum[i];
    midHairGate[i] = clamp(trueDark * (1 - intrinsic.hairSheen[i] * 0.48), 0, 1) * smoothstep(0.04, 0.32, h);
  }
  traceVariablePressureHairStrands(ctx, {
    stratumKey: 'act4-hair-locks-mid',
    gateField: midHairGate,
    minGate: 0.28,
    seedStepPx: 2.3 * px,
    maxSeeds: Math.round(4400 * effHairScale),
    stepPx: 2.1 * px,
    maxSteps: 42,
    minSpacingPx: (1.42 * px) / Math.pow(hairScale, 0.48),
    maxSpacingPx: (2.35 * px) / Math.pow(hairScale, 0.45),
    minWidth880: 0.36,
    maxWidth880: 0.78,
    opacity: 0.72,
    taper: 0.95,
  });

  // Pass 3: Rich charcoal-black lock weave (+3.5 deg natural strand crossing, parts on bright sheen!)
  const deepHairGate = new Float32Array(width * height);
  for (let i = 0; i < deepHairGate.length; i++) {
    const h = regions.hair[i];
    if (h < 0.08) continue;
    const trueDark = 1 - rawLum[i];
    deepHairGate[i] = clamp(trueDark * (1 - intrinsic.hairSheen[i] * 0.78), 0, 1) * smoothstep(0.08, 0.38, h);
  }
  traceVariablePressureHairStrands(ctx, {
    stratumKey: 'act4-hair-locks-deep',
    gateField: deepHairGate,
    minGate: 0.52,
    seedStepPx: 2.2 * px,
    maxSeeds: Math.round(4000 * effHairScale),
    stepPx: 2.0 * px,
    maxSteps: 38,
    minSpacingPx: (1.44 * px) / Math.pow(hairScale, 0.5),
    maxSpacingPx: (2.20 * px) / Math.pow(hairScale, 0.45),
    minWidth880: 0.42,
    maxWidth880: 0.86,
    opacity: 0.85,
    angleOffsetDeg: 3.5,
    taper: 0.95,
  });

  // Pass 4: Crisp jet-black root & undercut shadow accents (keeps fine strand texture & paper micro-slivers!)
  traceVariablePressureHairStrands(ctx, {
    stratumKey: 'act4-hair-locks-jet',
    gateField: deepHairGate,
    minGate: 0.74,
    seedStepPx: 2.2 * px,
    maxSeeds: Math.round(3300 * effHairScale),
    stepPx: 1.95 * px,
    maxSteps: 34,
    minSpacingPx: (1.48 * px) / Math.pow(hairScale, 0.5),
    maxSpacingPx: (2.25 * px) / Math.pow(hairScale, 0.45),
    minWidth880: 0.48,
    maxWidth880: 0.96,
    opacity: 0.94,
    angleOffsetDeg: -3.5,
    taper: 0.96,
  });

  // Pass 5: Tangent-Swept Upper-Crown Flyaway Wisps & Organic Forehead Hairline Fringe
  // Strictly active above eyebrow height (`y < browTopY - 10 * px`) so long wavy side hair stays sleek
  // while short crops & bangs get lively hand-sketched crown tips and natural forehead fringe wisps!
  const hairEdgeBlur = gaussianBlur(regions.hair, width, height, Math.max(2, 4.5 * px));
  const skinEdgeBlur = gaussianBlur(regions.skin, width, height, Math.max(2, 4.5 * px));
  const browTopY = Math.min(
    ...anatomy.leftBrowUpper.map((p) => p.y),
    ...anatomy.rightBrowUpper.map((p) => p.y)
  );
  const wispStep = Math.max(2.4, 3.2 * px);
  const crownMaxY = Math.max(6, Math.floor(browTopY - 10 * px));
  const headCenterX = landmarks.headCenter.x * width;

  for (let y = 6; y < crownMaxY; y += wispStep) {
    for (let x = 6; x < width - 6; x += wispStep) {
      const jx = clamp(x + rng.range(-wispStep * 0.45, wispStep * 0.45), 4, width - 5);
      const jy = clamp(y + rng.range(-wispStep * 0.45, wispStep * 0.45), 4, height - 5);
      const hBlur = sampleField(hairEdgeBlur, width, height, jx, jy);
      if (hBlur < 0.16 || hBlur > 0.74) continue;

      const sBlur = sampleField(skinEdgeBlur, width, height, jx, jy);
      // Outward normal of the hair silhouette (-grad(hairEdgeBlur))
      const gx =
        sampleField(hairEdgeBlur, width, height, jx + 2 * px, jy) -
        sampleField(hairEdgeBlur, width, height, jx - 2 * px, jy);
      const gy =
        sampleField(hairEdgeBlur, width, height, jx, jy + 2 * px) -
        sampleField(hairEdgeBlur, width, height, jx, jy - 2 * px);
      const gLen = Math.hypot(gx, gy);
      if (gLen < 0.035) continue;
      const outX = -gx / gLen;
      const outY = -gy / gLen;

      const isUpperCrownRim = sBlur < 0.08 && outY < -0.42 && jy < browTopY - 16 * px;
      const isForeheadFringe = sBlur > 0.16 && outY > 0.18;
      if (!isUpperCrownRim && !isForeheadFringe) continue;

      // Sample hair darkness slightly inside the hair root so background white doesn't mute wisps
      const rootSampleX = clamp(jx - outX * 5.0 * px, 2, width - 3);
      const rootSampleY = clamp(jy - outY * 5.0 * px, 2, height - 3);
      const rootDark = 1 - sampleField(rawLum, width, height, rootSampleX, rootSampleY);
      if (rootDark < 0.18) continue;
      if (rng.next() > (isUpperCrownRim ? 0.52 : 0.62)) continue;

      const tDir = sampleAxialField(intrinsic.hairFlowField, rootSampleX, rootSampleY);
      let tx = tDir.dx;
      let ty = tDir.dy;
      // Orient tangent consistently with outward sweep (or outward from center part if pure tangent)
      const outDot = tx * outX + ty * outY;
      if (Math.abs(outDot) > 0.12) {
        if (outDot < 0) {
          tx = -tx;
          ty = -ty;
        }
      } else {
        const preferredSign = jx >= headCenterX ? 1 : -1;
        if (tx * preferredSign < 0) {
          tx = -tx;
          ty = -ty;
        }
      }

      // Gentle 11-16 deg tangential peel (never 90-deg porcupine spikes!)
      const lift = isUpperCrownRim ? rng.range(0.14, 0.24) : rng.range(0.18, 0.30);
      let wx = tx * (1 - lift) + outX * lift;
      let wy = ty * (1 - lift) + outY * lift;
      const wLenNorm = Math.hypot(wx, wy) || 1;
      wx /= wLenNorm;
      wy /= wLenNorm;

      const wispLen = (isUpperCrownRim ? rng.range(7.5, 16.5) : rng.range(5.5, 13.0)) * px;
      const startX = jx - wx * wispLen * 0.42;
      const startY = jy - wy * wispLen * 0.42;
      const midX = jx + wx * wispLen * 0.12 + outX * rng.range(0.4, 1.3) * px;
      const midY = jy + wy * wispLen * 0.12 + outY * rng.range(0.4, 1.3) * px;
      const endX = jx + (wx * 0.88 + tx * 0.12) * wispLen * 0.58;
      const endY = jy + (wy * 0.88 + ty * 0.12) * wispLen * 0.58;

      pushPenStroke(
        ctx,
        'hair',
        isUpperCrownRim ? 'act4-crown-wisps' : 'act4-forehead-fringe',
        [
          { x: startX, y: startY },
          { x: midX, y: midY },
          { x: endX, y: endY },
        ],
        (isUpperCrownRim ? 0.38 : 0.44) * (0.65 + 0.55 * rootDark),
        clamp(0.30 + rootDark * 0.54, 0.26, 0.78),
        0.98,
        0.75
      );
    }
  }

  // Pass 6: Seamless Barbershop Temple Skin-Fade (includes 22px downward band above ears!) & Beard Fibers!
  const hairBroadHalo = gaussianBlur(regions.hair, width, height, Math.max(3, 14 * px));
  const fadeStep = Math.max(1.7, 2.2 * px);
  const earTopY = Math.min(landmarks.leftEye.y, landmarks.rightEye.y) * height - 34 * px;
  const jawBottomY = landmarks.chin.y * height + 28 * px;
  for (let y = Math.max(4, Math.floor(earTopY)); y < Math.min(height - 4, Math.ceil(jawBottomY)); y += fadeStep) {
    for (let x = 4; x < width - 4; x += fadeStep) {
      const jx = clamp(x + rng.range(-fadeStep * 0.45, fadeStep * 0.45), 3, width - 4);
      const jy = clamp(y + rng.range(-fadeStep * 0.45, fadeStep * 0.45), 3, height - 4);
      const hW = sampleField(regions.hair, width, height, jx, jy);
      const haloW = sampleField(hairBroadHalo, width, height, jx, jy);
      const sW =
        sampleField(regions.skin, width, height, jx, jy) +
        sampleField(regions.ears, width, height, jx, jy);
      const beardW = regions.facialHair ? sampleField(regions.facialHair, width, height, jx, jy) : 0;
      const isTempleFade = haloW > 0.04 && hW < 0.58 && sW > 0.04 && sampleField(regions.eyes, width, height, jx, jy) < 0.1;
      const isBeard = beardW > 0.18;
      if (!isTempleFade && !isBeard) continue;

      const dark = 1 - sampleField(rawLum, width, height, jx, jy);
      if (dark < 0.20) continue;
      if (rng.next() > clamp(dark * 1.4, 0.22, 0.95)) continue;

      const dir = sampleAxialField(intrinsic.hairFlowField, jx, jy);
      let dx = dir.dx;
      let dy = dir.dy;
      if (dy < 0) {
        dx = -dx;
        dy = -dy;
      }
      if (isBeard) {
        const towardChin = landmarks.chin.x * width - jx;
        dx = clamp(towardChin * 0.0024 + rng.signed() * 0.12, -0.45, 0.45);
        dy = Math.sqrt(Math.max(0.2, 1 - dx * dx));
      }
      const flickLen = (isBeard ? rng.range(5.0, 11.8) : rng.range(3.2, 9.2) * (0.42 + 0.78 * haloW)) * px;
      const pts: Vec2[] = [
        { x: jx - dx * flickLen * 0.45, y: jy - dy * flickLen * 0.45 },
        { x: jx - dy * rng.signed() * 0.45 * px, y: jy + dx * rng.signed() * 0.45 * px },
        { x: jx + dx * flickLen * 0.55, y: jy + dy * flickLen * 0.55 },
      ];
      pushPenStroke(
        ctx,
        'hair',
        isBeard ? 'act4-beard-fibers' : 'act4-temple-fade',
        pts,
        isBeard ? 0.60 : 0.44 * (0.65 + 0.55 * dark),
        clamp(0.26 + dark * 0.62, 0.24, 0.86),
        0.96,
        0.75
      );
    }
  }

  yield { strokes: ctx.strokes, label: 'Drawing hair locks & strands', fraction: 0.62 };

  // =========================================================================
  // ACT 5: LOST-AND-FOUND JAWLINE CONTOUR, EDGE-TURNING TICKS & EAR ANATOMY
  // =========================================================================
  emitImageLinesForLayer('ears');

  const snappedJaw = snapCurveToImageFeature(
    anatomy.jawContour,
    intrinsic.detailIllumination,
    width,
    height,
    4.5 * px,
    'edge'
  );
  if (snappedJaw.length >= 6) {
    const jawWidths = snappedJaw.map((p) => {
      const sh = sampleField(intrinsic.skinShade, width, height, p.x, p.y);
      const chinBoost = p.y > chinY - 24 * px ? 0.22 : 0;
      return (0.42 + (sh + chinBoost) * 1.15) * contourScale;
    });
    const avgJawW = jawWidths.reduce((a, b) => a + b, 0) / jawWidths.length;
    pushPenStroke(ctx, 'ears', 'act5-jawline-contour', snappedJaw, avgJawW, 0.68, 0.62, 1.35, jawWidths);

    // Subtle form-turning diagonal ticks tucked inside the jawline & chin underside
    const faceCenter = { x: landmarks.headCenter.x * width, y: landmarks.headCenter.y * height };
    for (let i = 1; i < snappedJaw.length - 1; i++) {
      const p = snappedJaw[i];
      const toInX = faceCenter.x - p.x;
      const toInY = faceCenter.y - p.y;
      const inLen = Math.hypot(toInX, toInY) || 1;
      const ix = toInX / inLen;
      const iy = toInY / inLen;

      const localShade = sampleField(intrinsic.skinShade, width, height, p.x + ix * 4 * px, p.y + iy * 4 * px);
      const isChinBottom = p.y > chinY - 18 * px;
      if (localShade < 0.08 && !isChinBottom) continue;

      const count = isChinBottom ? 3 : 2;
      const nextP = snappedJaw[Math.min(snappedJaw.length - 1, i + 1)];
      const prevP = snappedJaw[Math.max(0, i - 1)];
      const tx = nextP.x - prevP.x;
      const ty = nextP.y - prevP.y;
      const tlen = Math.hypot(tx, ty) || 1;

      for (let c = 0; c < count; c++) {
        const alongT = (c / count - 0.3) * 4.5 * px;
        const sx = p.x + (tx / tlen) * alongT + ix * 0.7 * px;
        const sy = p.y + (ty / tlen) * alongT + iy * 0.7 * px;
        const tickLen = rng.range(5.5, 13.0) * px;
        const ex = sx + (ix * 0.55 + 0.67 * 0.45) * tickLen;
        const ey = sy + (iy * 0.55 - 0.74 * 0.45) * tickLen;
        pushPenStroke(
          ctx,
          'ears',
          'act5-jaw-turning-ticks',
          [
            { x: sx, y: sy },
            { x: ex, y: ey },
          ],
          0.44,
          clamp(0.24 + localShade * 0.70, 0.24, 0.58),
          0.92,
          0.85
        );
      }
    }
  }

  const earHatches = generateVariablePressureHatchStrokes({
    shadeField: intrinsic.skinShade,
    mask: regions.ears,
    catchlights: regions.catchlights,
    flowField: surfaceField,
    width,
    height,
    baseAngleDeg: -48,
    spacingPx: Math.max(1.6, (2.6 * px) / Math.pow(density, 0.45)),
    phaseOffset: 0.25,
    threshold: 0.065,
    minLenPx: Math.max(2.8, 4.8 * px),
    maxLenPx: Math.max(8, 22 * px),
    flowInflection: 0.10,
    minWidth880: 0.34,
    maxWidth880: 0.72,
    rng,
  });
  for (const st of earHatches) {
    const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
    pushPenStroke(ctx, 'ears', 'act5-ear-hatch', st.points, avgW, 0.44, 0.88, 0.95, st.pointWidths880);
  }

  // =========================================================================
  // ACT 6: VARIABLE-PRESSURE MULTI-STRATUM HALFTONE & CORE-SHADOW PEN HATCHING
  // Every stroke dynamically swells over facial micro-details and tapers into light!
  // =========================================================================
  const skinAndNeckMask = new Float32Array(width * height);
  const unifiedSkinNeckShade = new Float32Array(width * height);
  const featureExclude = new Float32Array(width * height);
  for (let i = 0; i < skinAndNeckMask.length; i++) {
    skinAndNeckMask[i] = clamp(regions.skin[i] + regions.neck[i] * 0.9, 0, 1);
    unifiedSkinNeckShade[i] = Math.max(intrinsic.skinShade[i], intrinsic.neckShade[i] * 0.88);
    featureExclude[i] = clamp(regions.hair[i] + regions.eyes[i] * 1.15, 0, 1);
  }

  const baseSpacing = Math.max(1.9, (4.1 * px) / Math.pow(density, 0.58));
  const hatchTiers: Array<{
    key: string;
    phase: number;
    thresh: number;
    minW: number;
    maxW: number;
    op: number;
    maxL: number;
  }> = [
    { key: 'act6-halftone-whisper', phase: 0.0, thresh: 0.042, minW: 0.28, maxW: 0.56, op: 0.26, maxL: 34 },
    { key: 'act6-halftone-light', phase: 0.5, thresh: 0.115, minW: 0.34, maxW: 0.66, op: 0.36, maxL: 28 },
    { key: 'act6-halftone-mid', phase: 0.25, thresh: 0.200, minW: 0.40, maxW: 0.78, op: 0.46, maxL: 23 },
    { key: 'act6-halftone-deep', phase: 0.75, thresh: 0.295, minW: 0.46, maxW: 0.88, op: 0.56, maxL: 19 },
  ];

  for (const tier of hatchTiers) {
    const strokes = generateVariablePressureHatchStrokes({
      shadeField: unifiedSkinNeckShade,
      mask: skinAndNeckMask,
      catchlights: regions.catchlights,
      excludeMask: featureExclude,
      flowField: surfaceField,
      width,
      height,
      baseAngleDeg: -48,
      spacingPx: baseSpacing,
      phaseOffset: tier.phase,
      threshold: clamp(tier.thresh / Math.pow(density, 0.32), 0.028, 0.44),
      minLenPx: Math.max(3.0, 5.8 * px),
      maxLenPx: Math.max(10, tier.maxL * px),
      flowInflection: 0.24,
      minWidth880: tier.minW,
      maxWidth880: tier.maxW,
      rng,
    });
    for (const st of strokes) {
      const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
      pushPenStroke(ctx, 'primary-hatching', tier.key, st.points, avgW, tier.op, 0.90, 1.0, st.pointWidths880);
    }
  }

  if (config.crossHatching) {
    const acuteOffset = clamp(config.crossHatchAngle, 15, 34);
    const crossStrokes1 = generateVariablePressureHatchStrokes({
      shadeField: unifiedSkinNeckShade,
      mask: skinAndNeckMask,
      catchlights: regions.catchlights,
      excludeMask: featureExclude,
      flowField: surfaceField,
      width,
      height,
      baseAngleDeg: -48,
      angleOffsetDeg: acuteOffset,
      spacingPx: baseSpacing * 0.82,
      phaseOffset: 0.33,
      threshold: clamp(0.24 / Math.pow(density, 0.35), 0.15, 0.38),
      minLenPx: Math.max(2.8, 5.2 * px),
      maxLenPx: Math.max(9, 19 * px),
      flowInflection: 0.18,
      minWidth880: 0.34,
      maxWidth880: 0.72,
      rng,
    });
    for (const st of crossStrokes1) {
      const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
      pushPenStroke(ctx, 'cross-hatching', 'act6-core-cross-1', st.points, avgW, 0.40, 0.90, 1.0, st.pointWidths880);
    }

    const crossStrokes2 = generateVariablePressureHatchStrokes({
      shadeField: unifiedSkinNeckShade,
      mask: skinAndNeckMask,
      catchlights: regions.catchlights,
      excludeMask: featureExclude,
      flowField: surfaceField,
      width,
      height,
      baseAngleDeg: -61,
      spacingPx: baseSpacing * 0.75,
      phaseOffset: 0.66,
      threshold: clamp(0.35 / Math.pow(density, 0.35), 0.23, 0.48),
      minLenPx: Math.max(2.6, 4.8 * px),
      maxLenPx: Math.max(8, 15 * px),
      flowInflection: 0.15,
      minWidth880: 0.38,
      maxWidth880: 0.80,
      rng,
    });
    for (const st of crossStrokes2) {
      const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
      pushPenStroke(ctx, 'cross-hatching', 'act6-core-cross-2', st.points, avgW, 0.46, 0.90, 1.0, st.pointWidths880);
    }
  }

  yield { strokes: ctx.strokes, label: 'Shading halftone planes', fraction: 0.78 };

  // =========================================================================
  // ACT 7: PHOTOGRAPH-FAITHFUL NOSE, LIPS, EYEBROWS & EYES (ZERO CARTOON TEMPLATES!)
  // =========================================================================

  // --- 7A. NOSE: Clean Photographic Nostril/Alar Creases + Surgical Nostril Aperture Accents ---
  // Note: Act 6 variable-pressure diagonal hatching already shades the nasal bridge wall and
  // under-tip plane smoothly without seams or blotches! Here we emit real image creases and
  // darken ONLY the tiny true black nostril holes (rawLum < 0.24).
  emitImageLinesForLayer('nose');

  const nostrilPocketField = new Float32Array(width * height);
  for (const nc of [anatomy.leftNostrilCenter, anatomy.rightNostrilCenter]) {
    const nr = Math.max(3, anatomy.nostrilRadius * 1.18);
    const x0 = Math.max(2, Math.floor(nc.x - nr));
    const x1 = Math.min(width - 3, Math.ceil(nc.x + nr));
    const y0 = Math.max(2, Math.floor(nc.y - nr));
    const y1 = Math.min(height - 3, Math.ceil(nc.y + nr));
    let minL = 1;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (Math.hypot(x - nc.x, y - nc.y) <= nr) {
          const v = rawLum[y * width + x];
          if (v < minL) minL = v;
        }
      }
    }
    if (minL > 0.52) continue;
    const holeCutoff = Math.min(0.34, minL + 0.11);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const d = Math.hypot(x - nc.x, y - nc.y);
        if (d <= nr) {
          const v = rawLum[y * width + x];
          if (v <= holeCutoff) {
            const idx = y * width + x;
            nostrilPocketField[idx] = Math.max(
              nostrilPocketField[idx],
              clamp((holeCutoff + 0.06 - v) * 6.0, 0, 0.95) * (1 - smoothstep(nr * 0.72, nr, d))
            );
          }
        }
      }
    }
  }

  const nostrilHoleStrokes = generateVariablePressureHatchStrokes({
    shadeField: nostrilPocketField,
    mask: regions.foreground,
    catchlights: regions.catchlights,
    flowField: surfaceField,
    width,
    height,
    baseAngleDeg: -22,
    spacingPx: Math.max(0.95, 1.15 * px),
    phaseOffset: 0.0,
    threshold: 0.28,
    minLenPx: Math.max(1.6, 2.2 * px),
    maxLenPx: Math.max(6, 11 * px),
    flowInflection: 0.02,
    minWidth880: 0.52,
    maxWidth880: 1.02,
    rng,
  });
  for (const st of nostrilHoleStrokes) {
    const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
    pushPenStroke(ctx, 'nose', 'act7-nostril-core', st.points, avgW, 0.88, 0.84, 0.75, st.pointWidths880);
  }

  // Subtle alar wing contour hint on both sides when local valley exists
  for (const wing of [anatomy.leftAlarWing, anatomy.rightAlarWing]) {
    const snappedWing = snapCurveToImageFeature(wing, rawLum, width, height, 2.2 * px, 'valley');
    let localContrast = 0;
    for (const p of snappedWing) {
      localContrast += sampleField(intrinsic.microCrease, width, height, p.x, p.y);
    }
    localContrast /= Math.max(1, snappedWing.length);
    if (localContrast > 0.012) {
      pushPenStroke(
        ctx,
        'nose',
        'act7-alar-wings',
        snappedWing,
        0.50,
        clamp(0.28 + localContrast * 4.2, 0.28, 0.68),
        0.86,
        0.9
      );
    }
  }

  // --- 7B. LIPS & MOUTH: 100% Real Photographic Lip Creases, Cupid's Bow & Volumetric Hatching! ---
  emitImageLinesForLayer('lips');

  // Reinforce ONLY the true dark lip-parting valley from the actual image (zero vertical end-tick cartoons!)
  const midIdxLip = Math.floor(anatomy.lipCommissureUpper.length * 0.5);
  const mouthGapPx = Math.hypot(
    anatomy.lipCommissureLower[midIdxLip].x - anatomy.lipCommissureUpper[midIdxLip].x,
    anatomy.lipCommissureLower[midIdxLip].y - anatomy.lipCommissureUpper[midIdxLip].y
  );
  if (mouthGapPx < 4.5 * px) {
    const midline = anatomy.lipCommissureUpper.map((u, idx) => ({
      x: (u.x + anatomy.lipCommissureLower[idx].x) * 0.5,
      y: (u.y + anatomy.lipCommissureLower[idx].y) * 0.5,
    }));
    const snappedComm = snapCurveToImageFeature(midline, rawLum, width, height, 3.0 * px, 'valley');
    const commWidths = snappedComm.map((p) => {
      const dk = clamp(1 - sampleField(rawLum, width, height, p.x, p.y), 0, 1);
      return 0.34 + dk * 0.92;
    });
    const avgCommW = commWidths.reduce((a, b) => a + b, 0) / commWidths.length;
    pushPenStroke(ctx, 'lips', 'act7-lip-commissure', snappedComm, avgCommW, 0.82, 0.84, 0.85, commWidths);
  }

  // Image-driven lip & mentolabial shading (captures real Cupid's bow, upper lip fullness, lower lip pillow & corner shadows!)
  const fullLipRegion = new Float32Array(width * height);
  fillPolygonMask(
    [...anatomy.lipOuterUpper, ...[...anatomy.lipOuterLower].reverse()],
    fullLipRegion,
    width,
    height,
    1
  );
  const mentoPoly = [
    ...anatomy.lipOuterLower.slice(1, -1),
    ...[...anatomy.mentolabialCurve].reverse(),
  ];
  if (mentoPoly.length >= 4) {
    fillPolygonMask(mentoPoly, fullLipRegion, width, height, 0.85);
  }
  const fullLipSoft = gaussianBlur(fullLipRegion, width, height, Math.max(1.5, 2.8 * px));

  // Measure lit lower-lip highlight so the brightest pillow of the lower lip stays luminous!
  const lowerLipMask = new Float32Array(width * height);
  fillPolygonMask(
    [...anatomy.lipCommissureLower, ...[...anatomy.lipOuterLower].reverse()],
    lowerLipMask,
    width,
    height,
    1
  );
  let maxLipLum = 0.55;
  for (let i = 0; i < lowerLipMask.length; i++) {
    if (lowerLipMask[i] > 0.5 && intrinsic.detailIllumination[i] > maxLipLum) {
      maxLipLum = intrinsic.detailIllumination[i];
    }
  }

  const lipVolumeShade = new Float32Array(width * height);
  for (let i = 0; i < lipVolumeShade.length; i++) {
    if (fullLipSoft[i] > 0.10) {
      const relLipDark = clamp((maxLipLum * 0.96 - intrinsic.detailIllumination[i]) * 1.65, 0, 0.76);
      lipVolumeShade[i] =
        Math.max(relLipDark, intrinsic.skinShade[i] * 1.1) * smoothstep(0.08, 0.42, fullLipSoft[i]);
    }
  }

  const lipPass1 = generateVariablePressureHatchStrokes({
    shadeField: lipVolumeShade,
    mask: regions.foreground,
    catchlights: regions.catchlights,
    flowField: surfaceField,
    width,
    height,
    baseAngleDeg: -52,
    spacingPx: Math.max(1.25, 1.75 * px),
    phaseOffset: 0.0,
    threshold: 0.12,
    minLenPx: Math.max(2.0, 3.0 * px),
    maxLenPx: Math.max(8, 16 * px),
    flowInflection: 0.10,
    minWidth880: 0.32,
    maxWidth880: 0.78,
    rng,
  });
  for (const st of lipPass1) {
    const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
    pushPenStroke(ctx, 'lips', 'act7-lip-volume-1', st.points, avgW, 0.44, 0.88, 0.8, st.pointWidths880);
  }

  const lipPass2 = generateVariablePressureHatchStrokes({
    shadeField: lipVolumeShade,
    mask: regions.foreground,
    catchlights: regions.catchlights,
    flowField: surfaceField,
    width,
    height,
    baseAngleDeg: -34,
    spacingPx: Math.max(1.35, 1.95 * px),
    phaseOffset: 0.5,
    threshold: 0.28,
    minLenPx: Math.max(2.0, 2.8 * px),
    maxLenPx: Math.max(7, 13 * px),
    flowInflection: 0.08,
    minWidth880: 0.36,
    maxWidth880: 0.84,
    rng,
  });
  for (const st of lipPass2) {
    const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
    pushPenStroke(ctx, 'lips', 'act7-lip-volume-2', st.points, avgW, 0.50, 0.88, 0.8, st.pointWidths880);
  }

  // --- 7C. EYEBROWS: Image-Guided Multi-Layer Directional Brow Hair Flicks ---
  emitImageLinesForLayer('eyebrows');

  const renderEyebrowHairs = (upper: Vec2[], lower: Vec2[], isViewerLeft: boolean) => {
    const poly = [...upper, ...[...lower].reverse()];
    if (poly.length < 6) return;
    let minX = width;
    let maxX = 0;
    let minY = height;
    let maxY = 0;
    for (const p of poly) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }

    const medialPt = upper[0];
    const tailPt = upper[upper.length - 1];
    const spanLen = Math.max(8, Math.hypot(tailPt.x - medialPt.x, tailPt.y - medialPt.y));
    const stepB = Math.max(1.15, 1.55 * px);

    for (let y = Math.max(2, Math.floor(minY - 2 * px)); y <= Math.min(height - 3, Math.ceil(maxY + 2 * px)); y += stepB) {
      for (let x = Math.max(2, Math.floor(minX - 2 * px)); x <= Math.min(width - 3, Math.ceil(maxX + 2 * px)); x += stepB) {
        const jx = x + rng.signed() * stepB * 0.44;
        const jy = y + rng.signed() * stepB * 0.44;
        if (!pointInPolygon({ x: jx, y: jy }, poly)) continue;

        // Strictly respect real image brightness inside the brow (preserves real brow slits/scars!)
        const dark = 1 - sampleField(rawLum, width, height, jx, jy);
        if (dark < 0.20) continue;

        const t = clamp(Math.hypot(jx - medialPt.x, jy - medialPt.y) / spanLen, 0, 1);
        const lateralSign = isViewerLeft ? -1 : 1;
        const angleUpward = (1 - t) * 0.86 + t * -0.20 + rng.signed() * 0.10;
        let dx = lateralSign * Math.cos(angleUpward);
        let dy = -Math.sin(angleUpward);
        const dlen = Math.hypot(dx, dy) || 1;
        dx /= dlen;
        dy /= dlen;

        const hairLen = rng.range(5.5, 11.5) * px * (1.08 - 0.25 * t);
        const bow = rng.signed() * 0.7 * px;
        const hPts: Vec2[] = [
          { x: jx - dx * hairLen * 0.45, y: jy - dy * hairLen * 0.45 },
          { x: jx - dy * bow, y: jy + dx * bow },
          { x: jx + dx * hairLen * 0.55, y: jy + dy * hairLen * 0.55 },
        ];

        if (dark > 0.44) {
          pushPenStroke(
            ctx,
            'eyebrows',
            'act7-brows-core',
            hPts,
            0.76,
            clamp(0.64 + dark * 0.32, 0.60, 0.92),
            0.94,
            0.75
          );
        } else {
          pushPenStroke(
            ctx,
            'eyebrows',
            'act7-brows-soft',
            hPts,
            0.52,
            clamp(0.34 + dark * 0.38, 0.30, 0.62),
            0.94,
            0.75
          );
        }
      }
    }
  };
  renderEyebrowHairs(anatomy.leftBrowUpper, anatomy.leftBrowLower, true);
  renderEyebrowHairs(anatomy.rightBrowUpper, anatomy.rightBrowLower, false);

  // --- 7D. EYES: 100% Pure-Stroke Hand-Sketched Irises, Pupils, Catchlight Cutout & Lashes! ---
  emitImageLinesForLayer('eyes');

  const renderHandSketchedEye = (
    upperLidRaw: Vec2[],
    lowerLidRaw: Vec2[],
    foldRaw: Vec2[],
    irisCenter: Vec2,
    irisRadius: number,
    eyeTag: 'left' | 'right'
  ) => {
    const upperLid = snapCurveToImageFeature(upperLidRaw, rawLum, width, height, 2.2 * px, 'valley');
    const lowerLid = snapCurveToImageFeature(lowerLidRaw, rawLum, width, height, 1.8 * px, 'edge');
    const lidFold = snapCurveToImageFeature(foldRaw, rawLum, width, height, 2.4 * px, 'valley');

    // Upper orbital socket shading
    const socketPoly = [...lidFold, ...[...upperLid].reverse()];
    if (socketPoly.length >= 6) {
      const socketMask = new Float32Array(width * height);
      fillPolygonMask(socketPoly, socketMask, width, height, 1);
      const socketShade = new Float32Array(width * height);
      for (let i = 0; i < socketShade.length; i++) {
        socketShade[i] = socketMask[i] * clamp((1 - rawLum[i]) * 0.85, 0, 0.70);
      }
      const socketHatches = generateVariablePressureHatchStrokes({
        shadeField: socketShade,
        mask: socketMask,
        catchlights: regions.catchlights,
        flowField: surfaceField,
        width,
        height,
        baseAngleDeg: -48,
        spacingPx: Math.max(1.2, 1.65 * px),
        phaseOffset: 0.0,
        threshold: 0.16,
        minLenPx: Math.max(2.0, 2.8 * px),
        maxLenPx: Math.max(8, 17 * px),
        flowInflection: 0.08,
        minWidth880: 0.34,
        maxWidth880: 0.74,
        rng,
      });
      for (const st of socketHatches) {
        const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
        pushPenStroke(ctx, 'eyes', 'act7-orbital-shade', st.points, avgW, 0.46, 0.88, 0.75, st.pointWidths880);
      }
    }

    // Pure-stroke iris, pupil, & upper-lid eyeball cast shadow (ZERO flat circle stickers!)
    const aperturePoly = [...upperLid, ...[...lowerLid].reverse()];
    if (Math.abs(polygonArea(aperturePoly)) > 6 * px * px && irisRadius >= 1.8 * px) {
      // Locate brightest real specular catchlight inside iris (or upper-lit studio glint)
      let glintX = irisCenter.x + (anatomy.headYaw >= 0 ? 0.24 : -0.24) * irisRadius;
      let glintY = irisCenter.y - 0.24 * irisRadius;
      let bestGlintLum = -1;
      const sr = Math.ceil(irisRadius * 0.90);
      for (let dy = -sr; dy <= sr; dy++) {
        for (let dx = -sr; dx <= sr; dx++) {
          if (Math.hypot(dx, dy) > irisRadius * 0.82) continue;
          const gx = clamp(Math.round(irisCenter.x + dx), 1, width - 2);
          const gy = clamp(Math.round(irisCenter.y + dy), 1, height - 2);
          if (!pointInPolygon({ x: gx, y: gy }, aperturePoly)) continue;
          const v = rawLum[gy * width + gx];
          if (v > bestGlintLum) {
            bestGlintLum = v;
            glintX = gx;
            glintY = gy;
          }
        }
      }
      const glintCenter = { x: glintX, y: glintY };
      const glintR = clamp(irisRadius * 0.26, 1.0 * px, 4.2 * px);

      // Build continuous pixel-accurate eyeball & iris shade field inside the eyelid aperture!
      const eyeMask = new Float32Array(width * height);
      fillPolygonMask(aperturePoly, eyeMask, width, height, 1);
      const irisAndScleraShade = new Float32Array(width * height);
      const pupilCoreField = new Float32Array(width * height);
      const glintShield = new Float32Array(width * height);

      const eyeTopY = Math.min(...upperLid.map((p) => p.y));
      const eyeBotY = Math.max(...lowerLid.map((p) => p.y));
      const eyeH = Math.max(3, eyeBotY - eyeTopY);

      const x0 = Math.max(1, Math.floor(Math.min(...aperturePoly.map((p) => p.x)) - 2));
      const x1 = Math.min(width - 2, Math.ceil(Math.max(...aperturePoly.map((p) => p.x)) + 2));
      const y0 = Math.max(1, Math.floor(eyeTopY - 2));
      const y1 = Math.min(height - 2, Math.ceil(eyeBotY + 2));

      for (let y = y0; y <= y1; y++) {
        const lidCast = 1 - smoothstep(0.0, 0.55, (y - eyeTopY) / eyeH);
        const row = y * width;
        for (let x = x0; x <= x1; x++) {
          const idx = row + x;
          if (eyeMask[idx] < 0.5) continue;
          const dGlint = Math.hypot(x - glintCenter.x, y - glintCenter.y);
          if (dGlint <= glintR * 1.08) {
            glintShield[idx] = 1;
            continue;
          }
          const dIris = Math.hypot(x - irisCenter.x, y - irisCenter.y) / Math.max(1, irisRadius);
          if (dIris <= 1.02) {
            // Inside iris: dark pupil core + dark limbus rim + upper-lid shadow + real photo iris tone
            const photoDark = 1 - rawLum[idx];
            const limbusBoost = smoothstep(0.72, 0.98, dIris) * 0.25;
            const pupilBoost = (1 - smoothstep(0.32, 0.55, dIris)) * 0.45;
            irisAndScleraShade[idx] = clamp(
              0.38 + photoDark * 0.42 + lidCast * 0.24 + limbusBoost + pupilBoost,
              0.32,
              0.98
            );
            if (dIris <= 0.52) {
              pupilCoreField[idx] = 0.95;
            }
          } else {
            // Sclera (white of eye): subtle cast shadow right under upper lashes & corners!
            irisAndScleraShade[idx] = clamp(lidCast * 0.34 + (1 - rawLum[idx]) * 0.16, 0, 0.42);
          }
        }
      }

      // Pass A: Rich diagonal (-48 deg) pen shading across iris body & upper sclera shadow (skipping catchlight!)
      const eyeDiagStrokes = generateVariablePressureHatchStrokes({
        shadeField: irisAndScleraShade,
        mask: eyeMask,
        catchlights: glintShield,
        flowField: surfaceField,
        width,
        height,
        baseAngleDeg: -48,
        spacingPx: Math.max(0.68, 0.85 * px),
        phaseOffset: 0.0,
        threshold: 0.18,
        minLenPx: Math.max(1.4, 1.8 * px),
        maxLenPx: Math.max(10, 22 * px),
        flowInflection: 0.02,
        minWidth880: 0.48,
        maxWidth880: 1.08,
        rng,
      });
      for (const st of eyeDiagStrokes) {
        const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
        pushPenStroke(ctx, 'eyes', 'act7-iris-diag-shade', st.points, avgW, 0.82, 0.80, 0.6, st.pointWidths880);
      }

      // Pass B: Dense radial iris pen fibers radiating from pupil to limbus (skipping catchlight!)
      const numFibers = 44;
      for (let f = 0; f < numFibers; f++) {
        const ang = (f / numFibers) * Math.PI * 2 + rng.signed() * 0.035;
        const fPts: Vec2[] = [];
        for (let rFrac = 0.18; rFrac <= 0.96; rFrac += 0.16) {
          const pxF = irisCenter.x + Math.cos(ang) * irisRadius * rFrac;
          const pyF = irisCenter.y + Math.sin(ang) * irisRadius * rFrac;
          if (Math.hypot(pxF - glintCenter.x, pyF - glintCenter.y) <= glintR * 1.15) {
            if (fPts.length >= 2) break;
            fPts.length = 0;
            continue;
          }
          if (pointInPolygon({ x: pxF, y: pyF }, aperturePoly)) {
            fPts.push({ x: pxF, y: pyF });
          }
        }
        if (fPts.length >= 2) {
          const isUpperHalf = Math.sin(ang) < 0.18;
          pushPenStroke(
            ctx,
            'eyes',
            'act7-iris-fibers',
            fPts,
            isUpperHalf ? 0.62 : 0.46,
            isUpperHalf ? 0.86 : 0.62,
            0.82,
            0.5
          );
        }
      }

      // Pass C: Pure-stroke jet-black pupil core cross-hatching + crisp sketched limbus arc!
      const pupilStrokes = generateVariablePressureHatchStrokes({
        shadeField: pupilCoreField,
        mask: eyeMask,
        catchlights: glintShield,
        flowField: surfaceField,
        width,
        height,
        baseAngleDeg: -12,
        spacingPx: Math.max(0.7, 0.85 * px),
        phaseOffset: 0.0,
        threshold: 0.5,
        minLenPx: Math.max(1.2, 1.6 * px),
        maxLenPx: Math.max(8, 16 * px),
        flowInflection: 0,
        minWidth880: 0.82,
        maxWidth880: 1.24,
        rng,
      });
      for (const st of pupilStrokes) {
        pushPenStroke(ctx, 'eyes', `act7-pupil-strokes-${eyeTag}`, st.points, 1.08, 0.96, 0.72, 0.5);
      }

      // Clipped iris limbus rim strokes (broken cleanly across catchlight if glint sits on rim!)
      let rimRun: Vec2[] = [];
      for (let k = 0; k <= 28; k++) {
        const a = (k / 28) * Math.PI * 2;
        const rxPt = irisCenter.x + Math.cos(a) * irisRadius * 0.95;
        const ryPt = irisCenter.y + Math.sin(a) * irisRadius * 0.95;
        const inAp = pointInPolygon({ x: rxPt, y: ryPt }, aperturePoly);
        const inGlint = Math.hypot(rxPt - glintCenter.x, ryPt - glintCenter.y) <= glintR * 1.1;
        if (inAp && !inGlint) {
          rimRun.push({ x: rxPt, y: ryPt });
        } else {
          if (rimRun.length >= 2) {
            pushPenStroke(ctx, 'eyes', 'act7-iris-rim', rimRun, 0.78, 0.88, 0.7, 0.65);
          }
          rimRun = [];
        }
      }
      if (rimRun.length >= 2) {
        pushPenStroke(ctx, 'eyes', 'act7-iris-rim', rimRun, 0.78, 0.88, 0.7, 0.65);
      }
    }

    // Feathered Jet-Black Upper Lash Line & Subtle Lower-Lid Plane Micro-Shading
    pushPenStroke(ctx, 'eyes', 'act7-upper-lashes', upperLid, 1.18, 0.96, 0.62, 0.75);
    if (upperLid.length >= 4) {
      const lashSub =
        eyeTag === 'left'
          ? upperLid.slice(0, Math.ceil(upperLid.length * 0.78))
          : upperLid.slice(Math.floor(upperLid.length * 0.22));
      pushPenStroke(ctx, 'eyes', 'act7-upper-lashes', lashSub, 0.96, 0.92, 0.75, 0.75);
    }

    if (lowerLid.length >= 4) {
      const lowerShelf = lowerLid.map((p) => ({ x: p.x, y: p.y + 4.8 * px }));
      const lowerLidPoly = [...lowerLid, ...[...lowerShelf].reverse()];
      const lowerLidMask = new Float32Array(width * height);
      fillPolygonMask(lowerLidPoly, lowerLidMask, width, height, 1);
      const lowerLidHatches = generateVariablePressureHatchStrokes({
        shadeField: intrinsic.skinShade,
        mask: lowerLidMask,
        catchlights: regions.catchlights,
        flowField: surfaceField,
        width,
        height,
        baseAngleDeg: -48,
        spacingPx: Math.max(1.4, 2.0 * px),
        phaseOffset: 0.35,
        threshold: 0.065,
        minLenPx: Math.max(1.8, 2.8 * px),
        maxLenPx: Math.max(6, 12 * px),
        flowInflection: 0.06,
        minWidth880: 0.30,
        maxWidth880: 0.58,
        rng,
      });
      for (const st of lowerLidHatches) {
        const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
        pushPenStroke(ctx, 'eyes', 'act7-lower-lid-shade', st.points, avgW, 0.36, 0.90, 0.8, st.pointWidths880);
      }
    }
  };

  renderHandSketchedEye(
    anatomy.leftEyeUpper,
    anatomy.leftEyeLower,
    anatomy.leftEyeFold,
    anatomy.leftIrisCenter,
    anatomy.leftIrisRadius,
    'left'
  );
  renderHandSketchedEye(
    anatomy.rightEyeUpper,
    anatomy.rightEyeLower,
    anatomy.rightEyeFold,
    anatomy.rightIrisCenter,
    anatomy.rightIrisRadius,
    'right'
  );

  yield { strokes: ctx.strokes, label: 'Refining eyes, nose & lips', fraction: 0.92 };

  // =========================================================================
  // ACT 8: CLOSED-LOOP TONAL MICRO-HATCH REFINEMENT (100% PURE PEN STROKES!)
  // =========================================================================
  const fbBefore = computeTonalFeedback(
    ctx.strokes,
    intrinsic.targetDarkness,
    regions.foreground,
    width,
    height
  );

  if (config.stippling) {
    const deficitField = new Float32Array(width * height);
    const bodyAndFaceMask = new Float32Array(width * height);
    for (let i = 0; i < deficitField.length; i++) {
      bodyAndFaceMask[i] = clamp(
        regions.skin[i] + regions.neck[i] + regions.clothing[i] * 0.85,
        0,
        1
      );
      const err = fbBefore.residualError[i];
      deficitField[i] =
        err > 0.15 && intrinsic.targetDarkness[i] > 0.18
          ? clamp((err - 0.11) * 1.9, 0, 0.62) * (1 - regions.catchlights[i])
          : 0;
    }

    const microAccents = generateVariablePressureHatchStrokes({
      shadeField: deficitField,
      mask: bodyAndFaceMask,
      catchlights: regions.catchlights,
      excludeMask: featureExclude,
      flowField: surfaceField,
      width,
      height,
      baseAngleDeg: -55,
      spacingPx: baseSpacing * 0.76,
      phaseOffset: 0.5,
      threshold: 0.12,
      minLenPx: Math.max(2.8, 4.8 * px),
      maxLenPx: Math.max(8, 17 * px),
      flowInflection: 0.15,
      minWidth880: 0.32,
      maxWidth880: 0.68,
      rng,
    });
    for (const st of microAccents) {
      const avgW = st.pointWidths880.reduce((a, b) => a + b, 0) / st.pointWidths880.length;
      pushPenStroke(ctx, 'fine-details', 'act8-micro-accents', st.points, avgW, 0.40, 0.92, 1.0, st.pointWidths880);
    }
  }

  const fbAfter = computeTonalFeedback(
    ctx.strokes,
    intrinsic.targetDarkness,
    regions.foreground,
    width,
    height
  );

  return {
    strokes: ctx.strokes,
    renderedToneBeforeFeedback: fbBefore.renderedTone,
    renderedToneAfterFeedback: fbAfter.renderedTone,
    residualErrorMap: fbAfter.residualError,
    tonalRmseBefore: fbBefore.rmse,
    tonalRmseAfter: fbAfter.rmse,
    inkCoveragePercent: fbAfter.inkCoveragePercent,
  };
}

export function runEightActDraftsmanSynthesizerSync(opts: SynthesizerInput): SynthesizerOutput {
  const gen = executeEightActsGenerator(opts);
  let step = gen.next();
  while (!step.done) {
    step = gen.next();
  }
  return step.value;
}

export async function runEightActDraftsmanSynthesizer(
  opts: SynthesizerInput,
  hooks?: {
    yieldFrame?: () => Promise<void>;
    shouldCancel?: () => boolean;
    onActComplete?: (strokes: VectorStroke[], label: string, fraction: number) => void;
  }
): Promise<SynthesizerOutput | null> {
  const gen = executeEightActsGenerator(opts);
  let step = gen.next();
  while (!step.done) {
    if ('label' in step.value) {
      hooks?.onActComplete?.(step.value.strokes, step.value.label, step.value.fraction);
    }
    if (hooks?.yieldFrame) {
      await hooks.yieldFrame();
    }
    if (hooks?.shouldCancel?.()) return null;
    step = gen.next();
  }
  return step.value;
}
