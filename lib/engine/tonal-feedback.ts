import { clamp, gaussianBlur } from './image-ops';
import type { Vec2, VectorStroke } from './types';

/**
 * Scanline even-odd polygon fill into float ink buffer for closed Bezier tonal glazes.
 */
function rasterizeClosedRingsEvenOdd(
  rings: Vec2[][],
  opacity: number,
  ink: Float32Array,
  width: number,
  height: number
): void {
  if (rings.length === 0) return;

  let minY = height;
  let maxY = 0;
  for (let r = 0; r < rings.length; r++) {
    const pts = rings[r];
    for (let i = 0; i < pts.length; i++) {
      if (pts[i].y < minY) minY = pts[i].y;
      if (pts[i].y > maxY) maxY = pts[i].y;
    }
  }

  const yStart = Math.max(0, Math.floor(minY));
  const yEnd = Math.min(height - 1, Math.ceil(maxY));
  const xs: number[] = [];

  for (let y = yStart; y <= yEnd; y++) {
    const sy = y + 0.5;
    xs.length = 0;

    for (let r = 0; r < rings.length; r++) {
      const pts = rings[r];
      const n = pts.length;
      if (n < 3) continue;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const yi = pts[i].y;
        const yj = pts[j].y;
        if ((yi > sy) !== (yj > sy)) {
          const x = pts[i].x + ((sy - yi) * (pts[j].x - pts[i].x)) / (yj - yi);
          xs.push(x);
        }
      }
    }

    if (xs.length < 2) continue;
    xs.sort((a, b) => a - b);

    const row = y * width;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const x0 = Math.max(0, Math.ceil(xs[k]));
      const x1 = Math.min(width - 1, Math.floor(xs[k + 1]));
      for (let x = x0; x <= x1; x++) {
        const idx = row + x;
        // Standard alpha compositing: out = src + dst * (1 - src)
        ink[idx] = clamp(opacity + ink[idx] * (1 - opacity), 0, 1);
      }
    }
  }
}

/**
 * Rasterize both closed translucent graphite tonal glazes and open pen strokes
 * into an internal continuous float ink buffer [0..1] for multiscale tonal feedback.
 */
export function rasterizeStrokesToToneBuffer(
  strokes: VectorStroke[],
  width: number,
  height: number
): Float32Array {
  const ink = new Float32Array(width * height);

  for (let s = 0; s < strokes.length; s++) {
    const stroke = strokes[s];

    if (stroke.kind === 'fill') {
      if (stroke.compoundRings && stroke.compoundRings.length > 0) {
        const polyRings = stroke.compoundRings.map((segs) => segs.map((sg) => sg.p0));
        rasterizeClosedRingsEvenOdd(polyRings, stroke.opacity, ink, width, height);
      } else if (stroke.points.length >= 3) {
        rasterizeClosedRingsEvenOdd([stroke.points], stroke.opacity, ink, width, height);
      }
      continue;
    }

    const pts = stroke.points;
    if (pts.length < 2) continue;
    const deposit = clamp(stroke.width * 0.45 * stroke.opacity, 0.05, 0.92);
    const r = Math.max(0, Math.floor(stroke.width * 0.5));

    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      const dist = Math.hypot(b.x - a.x, b.y - a.y);
      const steps = Math.max(1, Math.ceil(dist * 1.2));
      for (let t = 0; t <= steps; t++) {
        const f = t / steps;
        const px = Math.round(a.x + (b.x - a.x) * f);
        const py = Math.round(a.y + (b.y - a.y) * f);
        if (px < 0 || px >= width || py < 0 || py >= height) continue;

        if (r === 0) {
          const idx = py * width + px;
          ink[idx] = clamp(deposit + ink[idx] * (1 - deposit * 0.85), 0, 1);
        } else {
          for (let dy = -r; dy <= r; dy++) {
            const ny = py + dy;
            if (ny < 0 || ny >= height) continue;
            for (let dx = -r; dx <= r; dx++) {
              const nx = px + dx;
              if (nx < 0 || nx >= width) continue;
              const d = Math.hypot(dx, dy);
              if (d <= r + 0.35) {
                const falloff = 1 - d / (r + 0.8);
                const idx = ny * width + nx;
                const dep = deposit * falloff;
                ink[idx] = clamp(dep + ink[idx] * (1 - dep * 0.85), 0, 1);
              }
            }
          }
        }
      }
    }
  }

  return ink;
}

/**
 * Evaluate multiscale perceived rendered tone and compute local residual darkness
 * error: positive values mean the portrait needs additional ink strokes there.
 */
export function computeTonalFeedback(
  strokes: VectorStroke[],
  targetDarkness: Float32Array,
  foregroundMask: Float32Array,
  width: number,
  height: number
): {
  renderedTone: Float32Array;
  residualError: Float32Array;
  rmse: number;
  inkCoveragePercent: number;
} {
  const rawInk = rasterizeStrokesToToneBuffer(strokes, width, height);

  const blurFine = gaussianBlur(rawInk, width, height, 1.5);
  const blurBroad = gaussianBlur(rawInk, width, height, 3.6);

  const renderedTone = new Float32Array(width * height);
  const residualError = new Float32Array(width * height);

  let sqErrSum = 0;
  let fgWeightSum = 0;
  let inkedPixels = 0;

  for (let i = 0; i < rawInk.length; i++) {
    const perceived = clamp(blurFine[i] * 0.62 + blurBroad[i] * 0.38, 0, 1);
    renderedTone[i] = perceived;
    if (rawInk[i] > 0.04) inkedPixels++;

    const fg = foregroundMask[i];
    if (fg > 0.1) {
      const err = targetDarkness[i] - perceived;
      residualError[i] = err;
      sqErrSum += err * err * fg;
      fgWeightSum += fg;
    }
  }

  const rmse = fgWeightSum > 0 ? Math.sqrt(sqErrSum / fgWeightSum) : 0;
  const inkCoveragePercent = (inkedPixels / Math.max(1, rawInk.length)) * 100;

  return { renderedTone, residualError, rmse, inkCoveragePercent };
}
