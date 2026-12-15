import type { RgbaImageBuffer } from './types';

export function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Convert RGBA buffer to perceptual linear-ish luminance in [0, 1] (Rec. 709).
 */
export function rgbaToLuminance(img: RgbaImageBuffer): Float32Array {
  const { width, height, data } = img;
  const out = new Float32Array(width * height);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    const r = data[p] / 255;
    const g = data[p + 1] / 255;
    const b = data[p + 2] / 255;
    out[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  return out;
}

/**
 * Build 1D normalized Gaussian kernel for separable convolutions.
 */
export function makeGaussianKernel(sigma: number): Float32Array {
  const radius = Math.max(1, Math.ceil(sigma * 2.5));
  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  const inv2s2 = 1 / (2 * sigma * sigma);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const w = Math.exp(-(i * i) * inv2s2);
    kernel[i + radius] = w;
    sum += w;
  }
  for (let i = 0; i < size; i++) kernel[i] /= sum;
  return kernel;
}

/**
 * Separable Gaussian blur on a Float32Array field.
 */
export function gaussianBlur(
  src: Float32Array,
  width: number,
  height: number,
  sigma: number
): Float32Array {
  if (sigma <= 0.25) return new Float32Array(src);
  const kernel = makeGaussianKernel(sigma);
  const radius = (kernel.length - 1) >> 1;
  const tmp = new Float32Array(width * height);
  const dst = new Float32Array(width * height);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = clamp(x + k, 0, width - 1);
        acc += src[rowOffset + sx] * kernel[k + radius];
      }
      tmp[rowOffset + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = clamp(y + k, 0, height - 1);
        acc += tmp[sy * width + x] * kernel[k + radius];
      }
      dst[y * width + x] = acc;
    }
  }

  return dst;
}

/**
 * Edge-preserving bilateral filter (fast small-radius spatial + range weights)
 * that suppresses skin pores and camera sensor noise while keeping eye rims,
 * eyelashes, hair edges, and lip boundaries sharp.
 */
export function bilateralSmooth(
  src: Float32Array,
  width: number,
  height: number,
  radius = 2,
  sigmaSpace = 2.0,
  sigmaRange = 0.085
): Float32Array {
  const dst = new Float32Array(width * height);
  const inv2s = 1 / (2 * sigmaSpace * sigmaSpace);
  const inv2r = 1 / (2 * sigmaRange * sigmaRange);

  const spaceWeights: number[] = [];
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      spaceWeights.push(Math.exp(-(dx * dx + dy * dy) * inv2s));
    }
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const center = src[idx];
      let sum = 0;
      let wSum = 0;
      let k = 0;
      for (let dy = -radius; dy <= radius; dy++) {
        const sy = clamp(y + dy, 0, height - 1);
        const row = sy * width;
        for (let dx = -radius; dx <= radius; dx++) {
          const sx = clamp(x + dx, 0, width - 1);
          const val = src[row + sx];
          const diff = val - center;
          const w = spaceWeights[k++] * Math.exp(-(diff * diff) * inv2r);
          sum += val * w;
          wSum += w;
        }
      }
      dst[idx] = wSum > 0 ? sum / wSum : center;
    }
  }

  return dst;
}

/**
 * Adaptive tonal normalization tailored for pen-and-ink portraits:
 * Maps percentile [p2, p96] inside the foreground mask to clean paper highlights
 * and rich ink shadows while preserving midtone skin separation.
 */
export function normalizePortraitTone(
  lum: Float32Array,
  fgMask: Float32Array
): Float32Array {
  const bins = 256;
  const hist = new Float32Array(bins);
  let total = 0;

  for (let i = 0; i < lum.length; i++) {
    const w = fgMask[i];
    if (w > 0.25) {
      const b = clamp(Math.floor(lum[i] * 255), 0, 255);
      hist[b] += w;
      total += w;
    }
  }

  let low = 0.04;
  let high = 0.94;
  if (total > 50) {
    let cum = 0;
    for (let b = 0; b < bins; b++) {
      cum += hist[b];
      if (cum >= total * 0.025) {
        low = b / 255;
        break;
      }
    }
    cum = 0;
    for (let b = bins - 1; b >= 0; b--) {
      cum += hist[b];
      if (cum >= total * 0.04) {
        high = b / 255;
        break;
      }
    }
  }

  // Avoid extreme stretching on already high-contrast or dark-complexion photos
  const span = Math.max(0.32, high - low);
  const out = new Float32Array(lum.length);
  for (let i = 0; i < lum.length; i++) {
    const normalized = clamp((lum[i] - low) / span, 0, 1);
    // Gentle artistic tone curve: slightly lift paper highlights, keep rich darks
    const gammaAdjusted = Math.pow(normalized, 0.92);
    out[i] = clamp(gammaAdjusted, 0, 1);
  }
  return out;
}

/**
 * Estimate portrait foreground mask cleanly separating subject from studio or
 * natural background using border color statistics + flood-fill connectedness
 * + soft lower-bust vignette fade (matching classic pen-portrait framing).
 */
export function computeForegroundMask(
  img: RgbaImageBuffer,
  enabled: boolean
): Float32Array {
  const { width, height, data } = img;
  const n = width * height;
  const mask = new Float32Array(n);

  if (!enabled) {
    mask.fill(1);
    applyBottomBustFade(mask, width, height);
    return mask;
  }

  // Sample top, left, and right border colors to model background
  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  let bgCount = 0;

  const samplePixel = (x: number, y: number) => {
    const p = (y * width + x) * 4;
    bgR += data[p];
    bgG += data[p + 1];
    bgB += data[p + 2];
    bgCount++;
  };

  for (let x = 0; x < width; x += 2) {
    samplePixel(x, 0);
    samplePixel(x, Math.min(3, height - 1));
  }
  for (let y = 0; y < Math.floor(height * 0.65); y += 2) {
    samplePixel(0, y);
    samplePixel(width - 1, y);
  }

  bgR /= Math.max(1, bgCount);
  bgG /= Math.max(1, bgCount);
  bgB /= Math.max(1, bgCount);

  // Measure background variance along top border
  let varSum = 0;
  let varCount = 0;
  for (let x = 0; x < width; x += 4) {
    const p = x * 4;
    const dr = data[p] - bgR;
    const dg = data[p + 1] - bgG;
    const db = data[p + 2] - bgB;
    varSum += Math.sqrt(dr * dr + dg * dg + db * db);
    varCount++;
  }
  const avgVar = varSum / Math.max(1, varCount);
  const bgTolerance = clamp(24 + avgVar * 1.45, 24, 64);

  // Connected-component BFS from top, left, and right edges for background pixels
  const visited = new Uint8Array(n);
  const isBg = new Uint8Array(n);
  const queue = new Int32Array(n);
  let qHead = 0;
  let qTail = 0;

  const colorDist = (idx: number): number => {
    const p = idx * 4;
    const dr = data[p] - bgR;
    const dg = data[p + 1] - bgG;
    const db = data[p + 2] - bgB;
    return Math.sqrt(dr * dr + dg * dg + db * db);
  };

  const enqueue = (x: number, y: number) => {
    const idx = y * width + x;
    if (visited[idx]) return;
    if (colorDist(idx) <= bgTolerance) {
      visited[idx] = 1;
      isBg[idx] = 1;
      queue[qTail++] = idx;
    }
  };

  for (let x = 0; x < width; x++) enqueue(x, 0);
  for (let y = 0; y < Math.floor(height * 0.78); y++) {
    enqueue(0, y);
    enqueue(width - 1, y);
  }

  while (qHead < qTail) {
    const idx = queue[qHead++];
    const x = idx % width;
    const y = (idx - x) / width;

    // Protect interior subject from accidental bleed unless pixel closely matches border backdrop
    const nx = (x / width - 0.5) * 2;
    const ny = (y / height - 0.5) * 2;
    const inInterior = Math.abs(nx) < 0.72 && Math.abs(ny) < 0.72;
    const localTol = inInterior ? bgTolerance * 0.58 : bgTolerance;

    const neighbors = [
      x > 0 ? idx - 1 : -1,
      x + 1 < width ? idx + 1 : -1,
      y > 0 ? idx - width : -1,
      y + 1 < height ? idx + width : -1,
    ];
    for (let k = 0; k < 4; k++) {
      const nb = neighbors[k];
      if (nb >= 0 && !visited[nb]) {
        visited[nb] = 1;
        if (colorDist(nb) <= localTol) {
          isBg[nb] = 1;
          queue[qTail++] = nb;
        }
      }
    }
  }

  // Convert to soft mask without forcing a narrow single-head oval (supports group photos cleanly)
  for (let i = 0; i < n; i++) {
    if (isBg[i]) {
      mask[i] = 0;
    } else {
      const dist = colorDist(i);
      mask[i] = smoothstep(bgTolerance * 0.65, bgTolerance * 1.45, dist);
      // Keep interior pixels solid unless truly connected to border backdrop
      const x = i % width;
      const y = (i - x) / width;
      const edgeDist = Math.min(x, width - 1 - x, y, height - 1 - y) / Math.max(1, Math.min(width, height));
      if (edgeDist > 0.12) {
        mask[i] = Math.max(mask[i], 0.92);
      }
    }
  }

  // Morphological speckle cleanup: suppress tiny isolated foreground islands floating in background
  const cleaned = new Float32Array(n);
  for (let y = 2; y < height - 2; y++) {
    const row = y * width;
    for (let x = 2; x < width - 2; x++) {
      const idx = row + x;
      if (mask[idx] < 0.1) continue;
      let fgNeighbors = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const nr = (y + dy) * width;
        for (let dx = -2; dx <= 2; dx++) {
          if (mask[nr + x + dx] > 0.45) fgNeighbors++;
        }
      }
      cleaned[idx] = fgNeighbors >= 9 ? mask[idx] : 0;
    }
  }

  const feathered = gaussianBlur(cleaned, width, height, 1.8);
  for (let i = 0; i < n; i++) {
    feathered[i] = clamp(feathered[i], 0, 1);
  }
  applyBottomBustFade(feathered, width, height);
  return feathered;
}

/**
 * Gently vignette-fade the very bottom of the shoulders/bust into clean white
 * paper just like traditional hand-drawn pen portraits.
 */
function applyBottomBustFade(mask: Float32Array, width: number, height: number): void {
  const fadeStart = height * 0.84;
  const fadeEnd = height * 0.985;
  for (let y = Math.floor(fadeStart); y < height; y++) {
    const t = (y - fadeStart) / Math.max(1, fadeEnd - fadeStart);
    for (let x = 0; x < width; x++) {
      const dx = (x / width - 0.5) * 2;
      const curvedT = clamp(t + dx * dx * 0.16, 0, 1);
      const fade = 1 - smoothstep(0, 1, curvedT);
      mask[y * width + x] *= fade;
    }
  }
}

/**
 * Bilinear sample a Float32Array field at floating coordinates (x, y).
 */
export function sampleField(
  field: Float32Array,
  width: number,
  height: number,
  x: number,
  y: number
): number {
  const cx = clamp(x, 0, width - 1.001);
  const cy = clamp(y, 0, height - 1.001);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;

  const v00 = field[y0 * width + x0];
  const v10 = field[y0 * width + x1];
  const v01 = field[y1 * width + x0];
  const v11 = field[y1 * width + x1];

  const top = v00 + (v10 - v00) * fx;
  const bot = v01 + (v11 - v01) * fx;
  return top + (bot - top) * fy;
}
