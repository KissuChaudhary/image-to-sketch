import { clamp, gaussianBlur } from './image-ops';
import type { OrientationField, RegionMasks } from './types';

/**
 * Compute Sobel gradients (gx, gy) and gradient magnitude on luminance field.
 */
export function computeGradients(
  lum: Float32Array,
  width: number,
  height: number
): { gx: Float32Array; gy: Float32Array; mag: Float32Array } {
  const n = width * height;
  const gx = new Float32Array(n);
  const gy = new Float32Array(n);
  const mag = new Float32Array(n);

  for (let y = 1; y < height - 1; y++) {
    const rowUp = (y - 1) * width;
    const row = y * width;
    const rowDn = (y + 1) * width;
    for (let x = 1; x < width - 1; x++) {
      const dx =
        -lum[rowUp + x - 1] +
        lum[rowUp + x + 1] -
        2 * lum[row + x - 1] +
        2 * lum[row + x + 1] -
        lum[rowDn + x - 1] +
        lum[rowDn + x + 1];
      const dy =
        -lum[rowUp + x - 1] -
        2 * lum[rowUp + x] -
        lum[rowUp + x + 1] +
        lum[rowDn + x - 1] +
        2 * lum[rowDn + x] +
        lum[rowDn + x + 1];
      const idx = row + x;
      gx[idx] = dx * 0.25;
      gy[idx] = dy * 0.25;
      mag[idx] = Math.hypot(gx[idx], gy[idx]);
    }
  }
  return { gx, gy, mag };
}

/**
 * Multiscale Extended Difference of Gaussians (XDoG — Winnemöller et al. 2012)
 * with region-aware weighting: sharp structural contours for eyes, lips, hairline,
 * collar, and glasses; gently suppressed response on smooth cheeks & nose bridge
 * so the portrait never looks cartoonish.
 */
export function computeMultiscaleXDoG(
  lum: Float32Array,
  width: number,
  height: number,
  regions: RegionMasks
): Float32Array {
  const n = width * height;

  // Fine scale for eyelashes, eyelids, lips, hair strands, glasses
  const gFine1 = gaussianBlur(lum, width, height, 0.85);
  const gFine2 = gaussianBlur(lum, width, height, 1.75);

  // Structural scale for jawline, ears, neck folds, collar creases
  const gMid1 = gaussianBlur(lum, width, height, 1.45);
  const gMid2 = gaussianBlur(lum, width, height, 3.2);

  const out = new Float32Array(n);

  const pFine = 18.0;
  const pMid = 14.0;
  const phi = 9.5;

  for (let i = 0; i < n; i++) {
    const fg = regions.foreground[i];
    if (fg < 0.04) continue;

    // XDoG difference response: positive in dark lines/creases
    const dFine = (1 + pFine) * gFine1[i] - pFine * gFine2[i];
    const dMid = (1 + pMid) * gMid1[i] - pMid * gMid2[i];

    // Region-adaptive threshold epsilon (higher threshold = cleaner, more selective lines)
    const eyeBoost = regions.eyes[i] * 0.14 + regions.lips[i] * 0.08 + regions.eyebrows[i] * 0.06;
    const noseSoften = regions.nose[i] * 0.065;
    const skinSoften = regions.skin[i] * 0.055;
    const epsilonFine = 0.035 + skinSoften + noseSoften - eyeBoost * 0.4;
    const epsilonMid = 0.042 + skinSoften * 0.65;

    const respFine = dFine < epsilonFine ? 1 - Math.tanh(phi * (dFine - epsilonFine)) : 0;
    const respMid = dMid < epsilonMid ? 1 - Math.tanh(phi * (dMid - epsilonMid)) : 0;

    // Normalize tanh response [0..2] -> [0..1]
    const eFine = clamp((respFine - 1) * 1.15, 0, 1);
    const eMid = clamp((respMid - 1) * 1.15, 0, 1);

    // Protect specular eye catchlights from ever receiving ink
    const catchlightBlock = 1 - regions.catchlights[i];

    // Blend fine detail with structural contour based on facial region
    const fineWeight = clamp(
      0.38 + regions.eyes[i] * 0.62 + regions.lips[i] * 0.4 + regions.hair[i] * 0.35 + regions.eyebrows[i] * 0.45,
      0,
      1
    );
    const midWeight = clamp(
      0.55 + regions.clothing[i] * 0.4 + regions.ears[i] * 0.35 + regions.neck[i] * 0.25 - regions.nose[i] * 0.25,
      0.15,
      1
    );

    const combined = Math.max(eFine * fineWeight, eMid * midWeight);
    out[i] = clamp(combined * fg * catchlightBlock, 0, 1);
  }

  return out;
}

/**
 * Compute smoothed Structure Tensor and iterative Edge Tangent Flow (ETF — Kang, Lee & Chui).
 * Returns coherent unit tangent vectors (tx, ty) and anisotropy/coherence in [0, 1].
 */
export function computeEdgeTangentFlow(
  lum: Float32Array,
  width: number,
  height: number,
  tensorSigma = 2.4,
  etfIterations = 2
): OrientationField {
  const n = width * height;
  const { gx, gy, mag } = computeGradients(lum, width, height);

  // Structure tensor components J = [g_x^2, g_x g_y; g_x g_y, g_y^2]
  const jxx = new Float32Array(n);
  const jxy = new Float32Array(n);
  const jyy = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    jxx[i] = gx[i] * gx[i];
    jxy[i] = gx[i] * gy[i];
    jyy[i] = gy[i] * gy[i];
  }

  const sxx = gaussianBlur(jxx, width, height, tensorSigma);
  const sxy = gaussianBlur(jxy, width, height, tensorSigma);
  const syy = gaussianBlur(jyy, width, height, tensorSigma);

  let tx = new Float32Array(n);
  let ty = new Float32Array(n);
  const coherence = new Float32Array(n);

  // Extract minor eigenvector (tangent direction perpendicular to gradient)
  for (let i = 0; i < n; i++) {
    const a = sxx[i];
    const b = sxy[i];
    const c = syy[i];
    const trace = a + c;
    const diff = a - c;
    const disc = Math.sqrt(diff * diff + 4 * b * b);

    const lambda1 = 0.5 * (trace + disc);
    const lambda2 = 0.5 * (trace - disc);

    // Anisotropy / coherence measure
    const coh = trace > 1e-6 ? clamp((lambda1 - lambda2) / (lambda1 + lambda2 + 1e-6), 0, 1) : 0;
    coherence[i] = coh * clamp(Math.sqrt(trace) * 14, 0, 1);

    // Tangent direction angle (minor eigenvector of structure tensor)
    const theta = 0.5 * Math.atan2(2 * b, diff) + Math.PI * 0.5;
    let vx = Math.cos(theta);
    let vy = Math.sin(theta);
    if (vy < 0 || (vy === 0 && vx < 0)) {
      vx = -vx;
      vy = -vy;
    }
    tx[i] = vx;
    ty[i] = vy;
  }

  // Iterative Kang-Lee-Chui bilateral ETF smoothing
  const radius = 3;
  for (let iter = 0; iter < etfIterations; iter++) {
    const nextTx = new Float32Array(n);
    const nextTy = new Float32Array(n);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const cx = tx[idx];
        const cy = ty[idx];
        const cmag = mag[idx];
        let accX = cx * 0.25;
        let accY = cy * 0.25;

        const y0 = Math.max(0, y - radius);
        const y1 = Math.min(height - 1, y + radius);
        const x0 = Math.max(0, x - radius);
        const x1 = Math.min(width - 1, x + radius);

        for (let ny = y0; ny <= y1; ny += 2) {
          const row = ny * width;
          for (let nx = x0; nx <= x1; nx += 2) {
            const nIdx = row + nx;
            let ntx = tx[nIdx];
            let nty = ty[nIdx];
            let dot = cx * ntx + cy * nty;
            // Axial alignment: flip neighbor if pointing opposite hemisphere
            if (dot < 0) {
              ntx = -ntx;
              nty = -nty;
              dot = -dot;
            }
            const wm = 0.5 * (1 + clamp((mag[nIdx] - cmag) * 4, -1, 1));
            const wd = Math.abs(dot);
            const w = wm * wd * (0.25 + coherence[nIdx]);
            accX += ntx * w;
            accY += nty * w;
          }
        }

        const len = Math.hypot(accX, accY);
        if (len > 1e-6) {
          let vx = accX / len;
          let vy = accY / len;
          if (vy < 0 || (vy === 0 && vx < 0)) {
            vx = -vx;
            vy = -vy;
          }
          nextTx[idx] = vx;
          nextTy[idx] = vy;
        } else {
          nextTx[idx] = cx;
          nextTy[idx] = cy;
        }
      }
    }
    tx = nextTx;
    ty = nextTy;
  }

  return { width, height, tx, ty, coherence };
}

/**
 * Blend the ETF (image texture & edge flow) with the 3D Facial Surface Curvature Field
 * using axial doubled-angle averaging (cos 2theta, sin 2theta), because strokes are
 * undirected line fields (theta === theta + pi).
 */
export function blendOrientationFields(
  etf: OrientationField,
  surface: OrientationField,
  regions: RegionMasks
): OrientationField {
  const { width, height } = etf;
  const n = width * height;
  const tx = new Float32Array(n);
  const ty = new Float32Array(n);
  const coherence = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    // High-structure regions (hair, eyes, eyebrows, clothing folds, lips) trust ETF strongly;
    // Smooth facial skin & neck blend strongly toward curved 3D ellipsoidal surface geometry.
    const etfRegionTrust = clamp(
      0.18 +
        regions.hair[i] * 0.78 +
        regions.eyes[i] * 0.75 +
        regions.eyebrows[i] * 0.72 +
        regions.lips[i] * 0.65 +
        regions.clothing[i] * 0.58 +
        regions.ears[i] * 0.55 -
        regions.skin[i] * 0.22,
      0.12,
      0.96
    );

    const wEtf = etfRegionTrust * (0.35 + 0.65 * etf.coherence[i]);
    const wSurf = (1 - etfRegionTrust * 0.72) * (0.45 + 0.55 * surface.coherence[i]);

    // Axial doubling: (cos 2a, sin 2a) = (tx^2 - ty^2, 2*tx*ty)
    const e2x = etf.tx[i] * etf.tx[i] - etf.ty[i] * etf.ty[i];
    const e2y = 2 * etf.tx[i] * etf.ty[i];

    const s2x = surface.tx[i] * surface.tx[i] - surface.ty[i] * surface.ty[i];
    const s2y = 2 * surface.tx[i] * surface.ty[i];

    const bx = wEtf * e2x + wSurf * s2x;
    const by = wEtf * e2y + wSurf * s2y;
    const halfAngle = 0.5 * Math.atan2(by, bx);

    let vx = Math.cos(halfAngle);
    let vy = Math.sin(halfAngle);
    if (vy < 0 || (vy === 0 && vx < 0)) {
      vx = -vx;
      vy = -vy;
    }
    tx[i] = vx;
    ty[i] = vy;
    coherence[i] = clamp(Math.hypot(bx, by) / Math.max(1e-5, wEtf + wSurf), 0, 1);
  }

  return { width, height, tx, ty, coherence };
}

/**
 * Sample an axial orientation field smoothly at floating-point coordinates (x, y),
 * aligning the returned unit vector with an optional reference direction (prevDx, prevDy)
 * so streamline integrators never flip 180 degrees mid-stroke.
 */
export function sampleAxialField(
  field: OrientationField,
  x: number,
  y: number,
  prevDx?: number,
  prevDy?: number,
  angleOffsetRad = 0
): { dx: number; dy: number; coherence: number } {
  const { width, height, tx, ty, coherence } = field;
  const cx = clamp(x, 0, width - 1.001);
  const cy = clamp(y, 0, height - 1.001);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;

  const i00 = y0 * width + x0;
  const i10 = y0 * width + x1;
  const i01 = y1 * width + x0;
  const i11 = y1 * width + x1;

  // Axial bilinear interpolation via doubled-angle vectors
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  const d2x =
    w00 * (tx[i00] * tx[i00] - ty[i00] * ty[i00]) +
    w10 * (tx[i10] * tx[i10] - ty[i10] * ty[i10]) +
    w01 * (tx[i01] * tx[i01] - ty[i01] * ty[i01]) +
    w11 * (tx[i11] * tx[i11] - ty[i11] * ty[i11]);
  const d2y =
    w00 * (2 * tx[i00] * ty[i00]) +
    w10 * (2 * tx[i10] * ty[i10]) +
    w01 * (2 * tx[i01] * ty[i01]) +
    w11 * (2 * tx[i11] * ty[i11]);

  let theta = 0.5 * Math.atan2(d2y, d2x) + angleOffsetRad;
  let dx = Math.cos(theta);
  let dy = Math.sin(theta);

  if (prevDx !== undefined && prevDy !== undefined) {
    if (dx * prevDx + dy * prevDy < 0) {
      dx = -dx;
      dy = -dy;
    }
  }

  const coh =
    w00 * coherence[i00] +
    w10 * coherence[i10] +
    w01 * coherence[i01] +
    w11 * coherence[i11];

  return { dx, dy, coherence: coh };
}
