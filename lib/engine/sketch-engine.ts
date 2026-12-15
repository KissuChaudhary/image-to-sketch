import { computeGradients } from './analysis';
import { clamp, gaussianBlur, sampleField, smoothstep } from './image-ops';
import type { SeededRandom } from './prng';
import type { OrientationField, Vec2 } from './types';

export type StructuralContour = {
  points: Vec2[];
  avgStrength: number;
  avgDarkness: number;
};

/**
 * Detect bright specular eye catchlights directly from the image (works on single
 * portraits AND multi-person group photos without relying solely on centered ovals):
 * a tiny bright specular pixel (lum > 0.68) immediately encircled by dark iris/pupil pixels.
 */
export function detectImageCatchlights(
  lum: Float32Array,
  fgMask: Float32Array,
  landmarkCatchlights: Float32Array,
  width: number,
  height: number
): Float32Array {
  const out = new Float32Array(width * height);
  for (let i = 0; i < out.length; i++) {
    out[i] = landmarkCatchlights[i];
  }

  for (let y = 4; y < height - 4; y++) {
    const row = y * width;
    for (let x = 4; x < width - 4; x++) {
      const idx = row + x;
      if (fgMask[idx] < 0.35) continue;
      const v = lum[idx];
      if (v < 0.68) continue;

      // Sample 8-point ring at radius 3px and 4px to verify dark pupil/iris surround
      let darkCount = 0;
      const offsets: Array<[number, number]> = [
        [-3, 0], [3, 0], [0, -3], [0, 3],
        [-2, -2], [2, -2], [-2, 2], [2, 2],
      ];
      for (let k = 0; k < offsets.length; k++) {
        const nv = lum[(y + offsets[k][1]) * width + (x + offsets[k][0])];
        if (nv < 0.34) darkCount++;
      }
      if (darkCount >= 5) {
        const strength = smoothstep(0.66, 0.84, v);
        out[idx] = Math.max(out[idx], strength);
        // Protect 1px halo so hatch strokes never clip the glint
        out[idx - 1] = Math.max(out[idx - 1], strength * 0.7);
        out[idx + 1] = Math.max(out[idx + 1], strength * 0.7);
        out[idx - width] = Math.max(out[idx - width], strength * 0.7);
        out[idx + width] = Math.max(out[idx + width], strength * 0.7);
      }
    }
  }
  return out;
}

/**
 * Image-driven dark fiber / hair / eyebrow / beard probability map.
 * Works purely from local darkness, high-frequency strand texture energy, and
 * structure tensor coherence — so it adapts naturally to short spiky hair, long hair,
 * beards, eyebrows, headbands, and multi-person group photos with zero fake boxes!
 */
export function computeImageDrivenHairMap(
  rawLum: Float32Array,
  normLum: Float32Array,
  etf: OrientationField,
  fgMask: Float32Array,
  width: number,
  height: number
): Float32Array {
  const n = width * height;
  const smoothLum = gaussianBlur(rawLum, width, height, 2.6);
  const hiFreq = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    hiFreq[i] = Math.abs(rawLum[i] - smoothLum[i]);
  }
  const textureEnergy = gaussianBlur(hiFreq, width, height, 2.4);

  const hairMap = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const fg = fgMask[i];
    if (fg < 0.08) continue;
    const dark = 1 - normLum[i];
    // Very dark masses (>0.62 darkness) or moderately dark fibrous/textured masses (>0.38 dark + strand texture)
    const darkCore = smoothstep(0.56, 0.80, dark);
    const fibrousDark =
      smoothstep(0.30, 0.62, dark) *
      smoothstep(0.014, 0.055, textureEnergy[i]) *
      (0.45 + 0.55 * etf.coherence[i]);
    hairMap[i] = clamp(Math.max(darkCore * 0.92, fibrousDark) * fg, 0, 1);
  }
  return gaussianBlur(hairMap, width, height, 1.2);
}

/**
 * Extract razor-sharp, 1-pixel-thinned, artist-quality continuous pen contour lines
 * using combined Sobel step-edges + Multi-Scale Dark-Crease DoG + Directional Non-Maximum
 * Suppression (NMS) + Hysteresis + 8-connected minimum-angle chain tracing.
 *
 * Captures eyelids, pupils, nostrils, lip parting line, jawline, ear helix, glasses,
 * collar seams, and every person in group photos with zero muddy double lines!
 */
export function extractStructuralContours(
  normLum: Float32Array,
  fgMask: Float32Array,
  catchlights: Float32Array,
  width: number,
  height: number,
  options: {
    highThreshold: number;
    lowThreshold: number;
    minLengthPts?: number;
    maxLengthPts?: number;
  }
): StructuralContour[] {
  const n = width * height;
  const { gx, gy, mag } = computeGradients(normLum, width, height);

  // Fine and structural dark-crease DoG (positive strictly on dark lines/valleys)
  const g1 = gaussianBlur(normLum, width, height, 0.75);
  const g2 = gaussianBlur(normLum, width, height, 1.65);
  const g3 = gaussianBlur(normLum, width, height, 3.0);

  const response = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const fg = fgMask[i];
    if (fg < 0.12 || catchlights[i] > 0.35) continue;
    const fineCrease = Math.max(0, g2[i] - g1[i]);
    const midCrease = Math.max(0, g3[i] - g2[i]);
    // Step edges (jawline, silhouette, collar, glasses) + dark valley creases (eyelids, lips, nostrils, ear folds)
    const combined = mag[i] * 2.05 + fineCrease * 5.2 + midCrease * 2.4;
    // Slight dark boost so real dark features pop over bright faint noise
    const darkBoost = 0.75 + 0.45 * (1 - normLum[i]);
    response[i] = clamp(combined * darkBoost * fg, 0, 1.5);
  }

  // Directional Non-Maximum Suppression (NMS) perpendicular to edge tangent -> exact 1px ridge crest!
  const nms = new Float32Array(n);
  const respGrad = computeGradients(response, width, height);

  for (let y = 2; y < height - 2; y++) {
    const row = y * width;
    for (let x = 2; x < width - 2; x++) {
      const idx = row + x;
      const v = response[idx];
      if (v < options.lowThreshold) continue;

      // Prefer image luminance gradient direction; fall back to response gradient for thin valleys
      let nx = gx[idx];
      let ny = gy[idx];
      let nlen = Math.hypot(nx, ny);
      if (nlen < 0.012) {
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

  // Double-Threshold Hysteresis (Canny-style connectivity from strong anchors)
  const edgeState = new Uint8Array(n); // 0 = none, 1 = weak, 2 = strong
  const stack: number[] = [];

  for (let i = 0; i < n; i++) {
    const v = nms[i];
    if (v >= options.highThreshold) {
      edgeState[i] = 2;
      stack.push(i);
    } else if (v >= options.lowThreshold) {
      edgeState[i] = 1;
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
      if (edgeState[nIdx] === 1) {
        edgeState[nIdx] = 2;
        stack.push(nIdx);
      }
    }
  }

  // Collect strong pixels sorted strongest-first so primary lines trace unbroken
  const seeds: Array<{ idx: number; v: number }> = [];
  for (let i = 0; i < n; i++) {
    if (edgeState[i] === 2) {
      seeds.push({ idx: i, v: nms[i] });
    }
  }
  seeds.sort((a, b) => b.v - a.v);

  const visited = new Uint8Array(n);
  const minLen = options.minLengthPts ?? 4;
  const maxLen = options.maxLengthPts ?? 90;
  const contours: StructuralContour[] = [];

  const traceOneDir = (
    startX: number,
    startY: number,
    initDx: number,
    initDy: number,
    limit: number
  ): number[] => {
    const chain: number[] = [];
    let cx = startX;
    let cy = startY;
    let prevDx = initDx;
    let prevDy = initDy;

    for (let step = 0; step < limit; step++) {
      let bestIdx = -1;
      let bestScore = -1;
      let bestDx = 0;
      let bestDy = 0;

      // Search 8-neighborhood (and 2px bridge if 1px gap breaks a clean line)
      for (let k = 0; k < 8; k++) {
        const nx = cx + dx8[k];
        const ny = cy + dy8[k];
        if (nx <= 1 || nx >= width - 2 || ny <= 1 || ny >= height - 2) continue;
        const nIdx = ny * width + nx;
        if (edgeState[nIdx] !== 2 || visited[nIdx]) continue;
        const stepLen = Math.hypot(dx8[k], dy8[k]);
        const ux = dx8[k] / stepLen;
        const uy = dy8[k] / stepLen;
        const dot = prevDx === 0 && prevDy === 0 ? 1 : ux * prevDx + uy * prevDy;
        if (dot < 0.34) continue; // Break sharply at >70deg corners to keep corners crisp
        const score = (0.55 + 0.45 * dot) * (0.4 + nms[nIdx]);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = nIdx;
          bestDx = ux;
          bestDy = uy;
        }
      }

      if (bestIdx < 0) break;
      visited[bestIdx] = 1;
      chain.push(bestIdx);
      const bx = bestIdx % width;
      const by = (bestIdx - bx) / width;
      // Exponentially smoothed running tangent so 45deg pixel zigzags don't skew dot product
      prevDx = prevDx * 0.55 + bestDx * 0.45;
      prevDy = prevDy * 0.55 + bestDy * 0.45;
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

    // Initial edge tangent perpendicular to luminance gradient
    let tx = -gy[seedIdx];
    let ty = gx[seedIdx];
    const tlen = Math.hypot(tx, ty);
    if (tlen > 1e-4) {
      tx /= tlen;
      ty /= tlen;
    } else {
      tx = 0;
      ty = 0;
    }

    const half = Math.floor(maxLen * 0.5);
    const fwd = traceOneDir(sx, sy, tx, ty, half);
    const back = traceOneDir(sx, sy, -tx, -ty, half).reverse();
    const indices = [...back, seedIdx, ...fwd];

    if (indices.length < minLen) continue;

    let sumStr = 0;
    let sumDark = 0;
    const rawPts: Vec2[] = new Array(indices.length);
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      const px = idx % width;
      const py = (idx - px) / width;
      rawPts[i] = { x: px + 0.5, y: py + 0.5 };
      sumStr += nms[idx];
      sumDark += 1 - normLum[idx];
    }

    // Gentle 2-pass corner-preserving smoothing to eliminate 1px pixel staircases
    let pts = rawPts;
    for (let pass = 0; pass < 2; pass++) {
      const next: Vec2[] = new Array(pts.length);
      next[0] = pts[0];
      next[pts.length - 1] = pts[pts.length - 1];
      for (let i = 1; i < pts.length - 1; i++) {
        next[i] = {
          x: pts[i - 1].x * 0.22 + pts[i].x * 0.56 + pts[i + 1].x * 0.22,
          y: pts[i - 1].y * 0.22 + pts[i].y * 0.56 + pts[i + 1].y * 0.22,
        };
      }
      pts = next;
    }

    // Downsample slightly (~1.6px spacing) before Schneider cubic Bezier fitting
    const sampled: Vec2[] = [pts[0]];
    for (let i = 1; i < pts.length - 1; i++) {
      const last = sampled[sampled.length - 1];
      if (Math.hypot(pts[i].x - last.x, pts[i].y - last.y) >= 1.55) {
        sampled.push(pts[i]);
      }
    }
    sampled.push(pts[pts.length - 1]);

    if (sampled.length >= 2) {
      contours.push({
        points: sampled,
        avgStrength: sumStr / indices.length,
        avgDarkness: sumDark / indices.length,
      });
    }
  }

  return contours;
}

export type ParallelHatchStroke = {
  points: Vec2[];
  avgDarkness: number;
};

/**
 * Generate clean, crisp, hand-drawn PARALLEL wrist-angle pen-sketch hatching strokes
 * using interleaved multi-phase parallel scanlines (zero crossing, zero fishnet,
 * zero paint blobs, pure white paper on highlights!).
 *
 * Inspired by classic architectural/ballpoint portrait sketching (reference image #4):
 * - Single consistent artist wrist angle (e.g. -50 deg `/` strokes)
 * - Subtle smooth hand-curvature warp so lines feel organic without tangling
 * - Natural pen lifts breaking long runs into crisp 10–32px sketch strokes
 * - Interleaved phases (0.0 -> 0.5 -> 0.25/0.75) smoothly double & quadruple ink
 *   density in deeper shadows without ever creating a fishnet!
 */
export function generateParallelHatchStrokes(opts: {
  darkness: Float32Array;
  mask: Float32Array;
  catchlights: Float32Array;
  excludeMask?: Float32Array;
  width: number;
  height: number;
  angleDeg: number;
  spacingPx: number;
  phaseOffset: number; // 0, 0.5, 0.25, 0.75
  threshold: number;
  stepPx?: number;
  minStrokeLenPx?: number;
  maxStrokeLenPx?: number;
  warpAmp?: number;
  rng: SeededRandom;
}): ParallelHatchStroke[] {
  const {
    darkness,
    mask,
    catchlights,
    excludeMask,
    width,
    height,
    angleDeg,
    spacingPx,
    phaseOffset,
    threshold,
    stepPx = 2.0,
    minStrokeLenPx = 6,
    maxStrokeLenPx = 28,
    warpAmp = 1.6,
    rng,
  } = opts;

  const rad = (angleDeg * Math.PI) / 180;
  // Unit vector along stroke direction (u) and perpendicular scanline axis (v)
  const ux = Math.cos(rad);
  const uy = Math.sin(rad);
  const vx = -uy;
  const vy = ux;

  const cx = width * 0.5;
  const cy = height * 0.5;
  const diag = Math.hypot(width, height) * 0.55;

  const results: ParallelHatchStroke[] = [];
  const vStart = -diag + phaseOffset * spacingPx;

  for (let vBase = vStart; vBase <= diag; vBase += spacingPx) {
    // Tiny per-line hand offset so spacing feels naturally sketched, never mechanical
    const lineJitter = rng.signed() * spacingPx * 0.14;
    const linePhase = rng.range(0, Math.PI * 2);
    const vLine = vBase + lineJitter;

    let currentPts: Vec2[] = [];
    let darkSum = 0;
    let darkCount = 0;
    let currentLen = 0;
    let targetBreakLen = rng.range(maxStrokeLenPx * 0.52, maxStrokeLenPx * 1.15);
    let penLiftCooldown = 0;

    const flushSegment = () => {
      if (currentPts.length >= 2 && currentLen >= minStrokeLenPx) {
        results.push({
          points: currentPts,
          avgDarkness: darkSum / Math.max(1, darkCount),
        });
      }
      currentPts = [];
      darkSum = 0;
      darkCount = 0;
      currentLen = 0;
      targetBreakLen = rng.range(maxStrokeLenPx * 0.52, maxStrokeLenPx * 1.15);
    };

    for (let u = -diag; u <= diag; u += stepPx) {
      if (penLiftCooldown > 0) {
        penLiftCooldown -= stepPx;
        continue;
      }

      // Subtle low-frequency curvature warp so parallel lines gently hug organic forms
      const wave =
        Math.sin(u * 0.032 + vLine * 0.018 + linePhase * 0.15) * warpAmp +
        Math.cos(u * 0.075 - vLine * 0.025) * (warpAmp * 0.28);
      const vCur = vLine + wave;

      const x = cx + ux * u + vx * vCur;
      const y = cy + uy * u + vy * vCur;

      if (x < 2 || x >= width - 2 || y < 2 || y >= height - 2) {
        flushSegment();
        continue;
      }

      // Never draw into bright white eye catchlights
      if (sampleField(catchlights, width, height, x, y) > 0.22) {
        flushSegment();
        continue;
      }

      const m = sampleField(mask, width, height, x, y);
      if (m < 0.18) {
        flushSegment();
        continue;
      }

      if (excludeMask && sampleField(excludeMask, width, height, x, y) > 0.65) {
        flushSegment();
        continue;
      }

      const d = sampleField(darkness, width, height, x, y);
      // Slight hysteresis when already drawing a stroke so strokes taper cleanly across edges
      const activeThresh = currentPts.length > 0 ? threshold * 0.86 : threshold;

      if (d >= activeThresh) {
        // Subtle hand-drawn micro-jitter perpendicular to stroke (<0.28px)
        const micro = rng.signed() * 0.24;
        const px = x + vx * micro;
        const py = y + vy * micro;
        if (currentPts.length > 0) {
          const prev = currentPts[currentPts.length - 1];
          currentLen += Math.hypot(px - prev.x, py - prev.y);
        }
        currentPts.push({ x: px, y: py });
        darkSum += d;
        darkCount++;

        // Natural artist pen-lift break so long shadow regions read as brisk hand strokes
        if (currentLen >= targetBreakLen) {
          flushSegment();
          penLiftCooldown = rng.range(1.4, 3.2);
        }
      } else {
        flushSegment();
      }
    }

    flushSegment();
  }

  return results;
}
