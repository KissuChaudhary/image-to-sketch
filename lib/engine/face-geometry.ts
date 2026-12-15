import { clamp, gaussianBlur, smoothstep } from './image-ops';
import type {
  FaceLandmarks,
  OrientationField,
  RegionMasks,
  RgbaImageBuffer,
} from './types';

/**
 * Pure classical computer-vision skin likelihood map in YCbCr space.
 * Works across diverse skin tones (light through deep melanin) without ML.
 */
export function computeSkinProbability(img: RgbaImageBuffer): Float32Array {
  const { width, height, data } = img;
  const out = new Float32Array(width * height);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    const r = data[p];
    const g = data[p + 1];
    const b = data[p + 2];
    const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    const y = 0.299 * r + 0.587 * g + 0.114 * b;

    // Broad YCbCr skin gamut supporting wide range of complexions & lighting
    const cbDist = Math.abs(cb - 106) / 24;
    const crDist = Math.abs(cr - 150) / 26;
    const yValid = y > 35 && y < 245 ? 1 : 0.2;
    const warmBias = r >= b - 8 ? 1 : 0.35;
    const score = Math.exp(-0.5 * (cbDist * cbDist + crDist * crDist)) * yValid * warmBias;
    out[i] = clamp(score, 0, 1);
  }
  return out;
}

/**
 * Automatically estimate facial landmarks (head center/radii, eyes, nose, mouth, chin)
 * using skin centroid, foreground geometry, and dark-pocket eye/mouth integral projections.
 * Users can override/fine-tune any landmark interactively in the Crop & Landmarks panel.
 */
export function detectFaceLandmarks(
  img: RgbaImageBuffer,
  lum: Float32Array,
  fgMask: Float32Array,
  override?: Partial<FaceLandmarks>
): FaceLandmarks {
  const { width, height } = img;
  const skin = computeSkinProbability(img);

  // Restrict initial face search to upper 72% of portrait frame (head + neck area)
  let sumW = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = Math.floor(height * 0.12); y < Math.floor(height * 0.72); y++) {
    for (let x = Math.floor(width * 0.16); x < Math.floor(width * 0.84); x++) {
      const idx = y * width + x;
      const w = skin[idx] * fgMask[idx];
      if (w > 0.25) {
        sumW += w;
        sumX += x * w;
        sumY += y * w;
      }
    }
  }

  let cx = 0.5;
  let cy = 0.41;
  let rx = 0.21;
  let ry = 0.25;
  let autoDetected = false;

  if (sumW > width * height * 0.025) {
    autoDetected = true;
    const meanX = sumX / sumW;
    const meanY = sumY / sumW;

    let varX = 0;
    let varY = 0;
    for (let y = Math.floor(height * 0.12); y < Math.floor(height * 0.72); y++) {
      for (let x = Math.floor(width * 0.16); x < Math.floor(width * 0.84); x++) {
        const idx = y * width + x;
        const w = skin[idx] * fgMask[idx];
        if (w > 0.25) {
          const dx = x - meanX;
          const dy = y - meanY;
          varX += dx * dx * w;
          varY += dy * dy * w;
        }
      }
    }

    const stdX = Math.sqrt(varX / sumW) / width;
    const stdY = Math.sqrt(varY / sumW) / height;

    // Also compute foreground upper-head horizontal center so strong 3/4 side shadows
    // do not pull the head center away from the true cranial silhouette
    let fgSumX = 0;
    let fgSumW = 0;
    for (let y = Math.floor(height * 0.14); y < Math.floor(height * 0.56); y++) {
      for (let x = Math.floor(width * 0.14); x < Math.floor(width * 0.86); x++) {
        const w = fgMask[y * width + x];
        if (w > 0.45) {
          fgSumX += x * w;
          fgSumW += w;
        }
      }
    }
    const fgMeanX = fgSumW > 20 ? fgSumX / fgSumW : meanX;
    const balancedX = meanX * 0.55 + fgMeanX * 0.45;

    cx = clamp(balancedX / width, 0.34, 0.66);
    // Shift slightly upward from skin centroid because neck skin pulls meanY downward
    cy = clamp(meanY / height - stdY * 0.15, 0.30, 0.50);
    rx = clamp(stdX * 1.62, 0.16, 0.28);
    ry = clamp(stdY * 1.46, 0.19, 0.31);
  }

  // Refine eye vertical line by scanning horizontal darkness & local contrast band in upper half of face
  let bestEyeY = cy - ry * 0.11;
  let bestEyeScore = -Infinity;
  const eyeYStart = Math.max(2, Math.floor((cy - ry * 0.35) * height));
  const eyeYEnd = Math.min(height - 3, Math.floor((cy + ry * 0.12) * height));
  const eyeXStart = Math.max(2, Math.floor((cx - rx * 0.68) * width));
  const eyeXEnd = Math.min(width - 3, Math.floor((cx + rx * 0.68) * width));

  for (let y = eyeYStart; y <= eyeYEnd; y++) {
    let rowContrast = 0;
    let rowDarkness = 0;
    for (let x = eyeXStart; x <= eyeXEnd; x++) {
      const idx = y * width + x;
      const gx = Math.abs(lum[idx + 1] - lum[idx - 1]);
      const gy = Math.abs(lum[idx + width] - lum[idx - width]);
      rowContrast += gx + gy * 1.3;
      rowDarkness += 1 - lum[idx];
    }
    const norm = Math.max(1, eyeXEnd - eyeXStart + 1);
    const score = (rowContrast / norm) * 2.2 + (rowDarkness / norm) * 0.55;
    if (score > bestEyeScore) {
      bestEyeScore = score;
      bestEyeY = y / height;
    }
  }

  // Blend detected eyeY gently with canonical proportion so noisy glasses/bangs don't jump wildly
  const eyeY = clamp(bestEyeY * 0.55 + (cy - ry * 0.10) * 0.45, cy - ry * 0.28, cy + ry * 0.08);
  const eyeSpread = rx * 0.42;

  // Refine left & right eye centers around canonical offsets using dark pupil pocket search
  const findDarkPocket = (targetX: number, targetY: number, searchRx: number, searchRy: number) => {
    let bestX = targetX;
    let bestY = targetY;
    let bestVal = -Infinity;
    const x0 = Math.max(2, Math.floor((targetX - searchRx) * width));
    const x1 = Math.min(width - 3, Math.floor((targetX + searchRx) * width));
    const y0 = Math.max(2, Math.floor((targetY - searchRy) * height));
    const y1 = Math.min(height - 3, Math.floor((targetY + searchRy) * height));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        // Local 3x3 darkness minus slight distance penalty
        let dark = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            dark += 1 - lum[(y + dy) * width + (x + dx)];
          }
        }
        dark /= 9;
        const distPen = Math.hypot((x / width - targetX) / searchRx, (y / height - targetY) / searchRy) * 0.18;
        const val = dark - distPen;
        if (val > bestVal) {
          bestVal = val;
          bestX = x / width;
          bestY = y / height;
        }
      }
    }
    return { x: bestX, y: bestY };
  };

  const leftEye = findDarkPocket(cx - eyeSpread, eyeY, rx * 0.16, ry * 0.09);
  const rightEye = findDarkPocket(cx + eyeSpread, eyeY, rx * 0.16, ry * 0.09);

  const eyeMidX = (leftEye.x + rightEye.x) * 0.5;
  const eyeMidY = (leftEye.y + rightEye.y) * 0.5;
  const interOcular = Math.max(0.08, Math.hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y));

  const noseTip = {
    x: clamp(eyeMidX, 0.25, 0.75),
    y: clamp(eyeMidY + interOcular * 0.78, eyeMidY + 0.05, 0.76),
  };

  const mouthCenter = {
    x: clamp(eyeMidX, 0.25, 0.75),
    y: clamp(eyeMidY + interOcular * 1.24, noseTip.y + 0.04, 0.84),
  };

  const chin = {
    x: clamp(eyeMidX, 0.25, 0.75),
    y: clamp(eyeMidY + interOcular * 1.78, mouthCenter.y + 0.04, 0.92),
  };

  const base: FaceLandmarks = {
    headCenter: { x: cx, y: cy },
    headRx: rx,
    headRy: ry,
    leftEye,
    rightEye,
    noseTip,
    mouthCenter,
    mouthWidth: clamp(interOcular * 0.82, 0.08, 0.26),
    chin,
    autoDetected,
  };

  return {
    ...base,
    ...override,
    headCenter: override?.headCenter ?? base.headCenter,
    leftEye: override?.leftEye ?? base.leftEye,
    rightEye: override?.rightEye ?? base.rightEye,
    noseTip: override?.noseTip ?? base.noseTip,
    mouthCenter: override?.mouthCenter ?? base.mouthCenter,
    chin: override?.chin ?? base.chin,
  };
}

/**
 * Build continuous soft semantic region probability masks for region-specific
 * artistic rendering rules (Section 5C of the specification).
 */
export function buildRegionMasks(
  img: RgbaImageBuffer,
  lum: Float32Array,
  fgMask: Float32Array,
  lm: FaceLandmarks
): RegionMasks {
  const { width, height } = img;
  const n = width * height;
  const skinProb = computeSkinProbability(img);

  const skin = new Float32Array(n);
  const hair = new Float32Array(n);
  const eyes = new Float32Array(n);
  const catchlights = new Float32Array(n);
  const eyebrows = new Float32Array(n);
  const nose = new Float32Array(n);
  const lips = new Float32Array(n);
  const ears = new Float32Array(n);
  const neck = new Float32Array(n);
  const clothing = new Float32Array(n);

  const cx = lm.headCenter.x * width;
  const cy = lm.headCenter.y * height;
  const rx = lm.headRx * width;
  const ry = lm.headRy * height;

  const lex = lm.leftEye.x * width;
  const ley = lm.leftEye.y * height;
  const rex = lm.rightEye.x * width;
  const rey = lm.rightEye.y * height;
  const iod = Math.max(12, Math.hypot(rex - lex, rey - ley));

  const nx = lm.noseTip.x * width;
  const ny = lm.noseTip.y * height;
  const mx = lm.mouthCenter.x * width;
  const my = lm.mouthCenter.y * height;
  const mw = lm.mouthWidth * width * 0.56;
  const chinY = lm.chin.y * height;

  const eyeRx = iod * 0.25;
  const eyeRy = iod * 0.135;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const fg = fgMask[idx];
      if (fg < 0.02) continue;

      // Head oval distance
      const hx = (x - cx) / Math.max(1, rx);
      const hy = (y - cy) / Math.max(1, ry);
      const headDist = Math.sqrt(hx * hx + hy * hy);

      // Eyes
      const dlx = (x - lex) / eyeRx;
      const dly = (y - ley) / eyeRy;
      const drx = (x - rex) / eyeRx;
      const dry = (y - rey) / eyeRy;
      const eyeD = Math.min(Math.sqrt(dlx * dlx + dly * dly), Math.sqrt(drx * drx + dry * dry));
      const eyeW = (1 - smoothstep(0.65, 1.15, eyeD)) * fg;
      eyes[idx] = eyeW;

      // Specular catchlight protection inside eyes: bright pixels inside eye ellipses stay pure white!
      if (eyeW > 0.3 && lum[idx] > 0.66) {
        catchlights[idx] = smoothstep(0.64, 0.82, lum[idx]) * eyeW;
      }

      // Eyebrows (curved band just above each eye)
      const blx = (x - lex) / (eyeRx * 1.28);
      const bly = (y - (ley - eyeRy * 1.48)) / (eyeRy * 0.72);
      const brx = (x - rex) / (eyeRx * 1.28);
      const bry = (y - (rey - eyeRy * 1.48)) / (eyeRy * 0.72);
      const browD = Math.min(Math.sqrt(blx * blx + bly * bly), Math.sqrt(brx * brx + bry * bry));
      eyebrows[idx] = (1 - smoothstep(0.65, 1.18, browD)) * fg;

      // Nose (bridge + tip + nostrils)
      const noseDx = (x - nx) / (iod * 0.26);
      const noseDy = (y - (ny - iod * 0.16)) / (iod * 0.42);
      const noseD = Math.sqrt(noseDx * noseDx + noseDy * noseDy);
      nose[idx] = (1 - smoothstep(0.55, 1.12, noseD)) * fg;

      // Lips
      const lipDx = (x - mx) / Math.max(6, mw);
      const lipDy = (y - my) / Math.max(4, iod * 0.16);
      const lipD = Math.sqrt(lipDx * lipDx + lipDy * lipDy);
      lips[idx] = (1 - smoothstep(0.6, 1.15, lipD)) * fg;

      // Ears (flanking sides of head around eye-to-nose height)
      const earY = (ley + rey) * 0.5 + iod * 0.32;
      const elx = (x - (cx - rx * 1.02)) / (rx * 0.24);
      const ely = (y - earY) / (ry * 0.34);
      const erx = (x - (cx + rx * 1.02)) / (rx * 0.24);
      const ery = (y - earY) / (ry * 0.34);
      const earD = Math.min(Math.sqrt(elx * elx + ely * ely), Math.sqrt(erx * erx + ery * ery));
      ears[idx] = (1 - smoothstep(0.6, 1.15, earD)) * fg;

      // Neck (column below chin oval, above collar line)
      const collarY = chinY + ry * 0.46;
      const neckDx = (x - cx) / (rx * 0.64);
      const belowChin = smoothstep(chinY - ry * 0.10, chinY + ry * 0.08, y);
      const aboveCollar = 1 - smoothstep(collarY - ry * 0.12, collarY + ry * 0.16, y);
      const inNeckWidth = 1 - smoothstep(0.68, 1.18, Math.abs(neckDx));
      const neckW = belowChin * aboveCollar * inNeckWidth * fg * (0.45 + 0.55 * skinProb[idx]);
      neck[idx] = neckW;

      // Clothing (below collar / shoulders outside neck)
      const belowShoulders = smoothstep(collarY - ry * 0.24, collarY + ry * 0.24, y);
      const clothW = clamp(belowShoulders * (1 - neckW * 0.88) * fg, 0, 1);
      clothing[idx] = clothW;

      // Hair (crown & side locks framing the face; explicitly excludes central neck/turtleneck below chin)
      const aboveBrow = 1 - smoothstep(ley - ry * 0.22, ley + ry * 0.08, y);
      const outerHead = smoothstep(0.74, 1.06, headDist) * (1 - smoothstep(1.18, 1.68, headDist));
      const nonSkin = 1 - smoothstep(0.30, 0.68, skinProb[idx]);
      const darkHairSignal = (1 - smoothstep(0.36, 0.76, lum[idx])) * 0.72 + nonSkin * 0.48;
      const inUpperBust = 1 - smoothstep(collarY - ry * 0.16, collarY + ry * 0.42, y);
      const inCentralNeckBelowChin =
        smoothstep(chinY - ry * 0.04, chinY + ry * 0.10, y) *
        (1 - smoothstep(0.52, 0.92, Math.abs((x - cx) / Math.max(1, rx))));
      const hairW = clamp(
        (aboveBrow * (1 - smoothstep(0.85, 1.55, headDist)) + outerHead * inUpperBust * 0.92) *
          clamp(darkHairSignal + 0.22, 0, 1) *
          (1 - clothW * 0.85) *
          (1 - inCentralNeckBelowChin) *
          (1 - eyeW) *
          fg,
        0,
        1
      );
      hair[idx] = hairW;

      // Face skin (inside head oval, excluding eyes/hair/clothing)
      const inFace = 1 - smoothstep(0.82, 1.12, headDist);
      skin[idx] = clamp(
        inFace * (1 - hairW * 0.75) * (1 - eyeW * 0.9) * (1 - clothW) * fg,
        0,
        1
      );
    }
  }

  return {
    width,
    height,
    foreground: fgMask,
    skin: gaussianBlur(skin, width, height, 1.5),
    hair: gaussianBlur(hair, width, height, 1.5),
    eyes,
    catchlights,
    eyebrows,
    nose,
    lips,
    ears,
    neck: gaussianBlur(neck, width, height, 1.5),
    clothing: gaussianBlur(clothing, width, height, 1.8),
  };
}

/**
 * Compute an approximate 3D ellipsoidal facial surface orientation field
 * (inspired by Rosin & Lai, "Image-Based Portrait Engraving", 2020).
 * Curves hatching strokes organically around cheekbones, temples, jaw, and neck
 * rather than using flat mechanical diagonal lines.
 */
export function computeFacialSurfaceField(
  width: number,
  height: number,
  lm: FaceLandmarks
): OrientationField {
  const n = width * height;
  const tx = new Float32Array(n);
  const ty = new Float32Array(n);
  const coherence = new Float32Array(n);

  const cx = lm.headCenter.x * width;
  const cy = lm.headCenter.y * height;
  const rx = Math.max(12, lm.headRx * width);
  const ry = Math.max(12, lm.headRy * height);
  const chinY = lm.chin.y * height;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;

      if (y > chinY + ry * 0.1) {
        // Below chin: gentle sweeping diagonal/curved collar & neck contour lines
        const nx = (x - cx) / (rx * 1.4);
        const angle = Math.atan2(0.58 + nx * 0.25, 1.0);
        tx[idx] = Math.cos(angle);
        ty[idx] = Math.sin(angle);
        coherence[idx] = 0.65;
        continue;
      }

      // Normalized ellipsoid coordinates
      const u = (x - cx) / (rx * 1.12);
      const v = (y - cy) / (ry * 1.12);
      const r2 = u * u + v * v;

      // Approximate 3D surface normal on head ellipsoid + gentle artistic engraving tilt (~-28 deg)
      // Iso-latitude lines on a slightly tilted 3D ovoid curve naturally across cheeks & brow
      const z = Math.sqrt(Math.max(0.06, 1 - Math.min(0.94, r2)));
      // Base cross-contour tangent wraps around the 3D form:
      // Near cheek edges (|u| large), lines bend gracefully along the jawline curvature!
      let vx = z * 0.82 - v * 0.48;
      let vy = -u * 0.72 * (0.6 + 0.4 * Math.abs(v)) + 0.42 * z;

      // Normalize and enforce axial convention (angle in [0, pi), so ty >= 0 or canonical sign)
      const len = Math.hypot(vx, vy) || 1;
      vx /= len;
      vy /= len;
      if (vy < 0 || (vy === 0 && vx < 0)) {
        vx = -vx;
        vy = -vy;
      }

      tx[idx] = vx;
      ty[idx] = vy;
      coherence[idx] = 0.85 * (1 - smoothstep(0.95, 1.55, Math.sqrt(r2)));
    }
  }

  return { width, height, tx, ty, coherence };
}
