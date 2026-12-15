import { computeEdgeTangentFlow } from './analysis';
import { clamp, gaussianBlur, smoothstep } from './image-ops';
import { boxFilter, guidedFilter } from './neural-perception';
import type {
  AnatomicalMeshFeatures,
  FaceLandmarks,
  OrientationField,
  RegionMasks,
} from './types';

export type IntrinsicPortraitFields = {
  /** High-definition detail-preserving illumination (removes 1px grain, keeps every facial & fabric micro-plane) */
  detailIllumination: Float32Array;
  /** Broad macro 3D plane illumination [0..1] */
  smoothIllumination: Float32Array;
  /** High-frequency local dark valley / crease detail (positive in eyelids, lip parting, seams, strands) */
  microCrease: Float32Array;
  /** Detail-faithful artist skin & ear tonal target [0..0.58], 0 on lit paper highlights */
  skinShade: Float32Array;
  /** Neck cast-shadow & anatomical sternocleidomastoid plane target [0..0.68] */
  neckShade: Float32Array;
  /** Full-structure clothing fold, rib, & garment tonal target [0..0.64] */
  clothShade: Float32Array;
  /** True high-definition hair lock darkness [0..0.98] */
  hairDarkness: Float32Array;
  /** Specular hair highlight sheen [0..1] where dark locks part into individual gleaming strands */
  hairSheen: Float32Array;
  /** Composite target artistic darkness [0..1] for Research Lab & closed-loop tonal feedback */
  targetDarkness: Float32Array;
  /** Anisotropic Gabor + crown-growth regularized hair strand direction field */
  hairFlowField: OrientationField;
  /** Garment fold & shoulder flow field (blends real fabric crease tangents with artist wrist diagonal) */
  clothFlowField: OrientationField;
};

function computeWeightedPercentiles(
  values: Float32Array,
  weights: Float32Array,
  percentiles: number[]
): number[] {
  const bins = 256;
  const hist = new Float32Array(bins);
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    const w = weights[i];
    if (w > 0.22) {
      const b = clamp(Math.floor(values[i] * 255), 0, 255);
      hist[b] += w;
      total += w;
    }
  }
  if (total < 20) {
    return percentiles.map((p) => p);
  }
  return percentiles.map((p) => {
    const target = total * clamp(p, 0, 1);
    let cum = 0;
    for (let b = 0; b < bins; b++) {
      cum += hist[b];
      if (cum >= target) return b / 255;
    }
    return 1;
  });
}

/**
 * Compute true photographic hair strand & lock flow from multi-scale Structure Tensor / ETF
 * AFTER neutralizing the hair-to-background and hair-to-forehead silhouette step!
 *
 * Without silhouette neutralization, the massive brightness jump between dark hair and white
 * background/forehead forces ETF tangents to wrap parallel along the outer perimeter like a
 * smooth barber helmet. Neutralizing exterior pixels lets true interior strand angles shoot
 * naturally out through crown tufts, forehead bangs, and wavy lock ends!
 */
export function computeAnisotropicHairFlowField(
  rawLum: Float32Array,
  regions: RegionMasks,
  landmarks: FaceLandmarks,
  anatomy: AnatomicalMeshFeatures,
  width: number,
  height: number
): OrientationField {
  const n = width * height;
  void anatomy;

  // Push-pull interior hair luminance extrapolation across silhouette boundary
  const coreWeight = new Float32Array(n);
  const weightedLum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const w = smoothstep(0.32, 0.78, regions.hair[i]);
    coreWeight[i] = w;
    weightedLum[i] = rawLum[i] * w;
  }
  const rFill = Math.max(8, Math.round(width * 0.032));
  const blurWL = boxFilter(weightedLum, width, height, rFill);
  const blurW = boxFilter(coreWeight, width, height, rFill);

  const hairInternalLum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const interior = coreWeight[i];
    const extrap = blurW[i] > 1e-4 ? blurWL[i] / blurW[i] : 0.25;
    hairInternalLum[i] = rawLum[i] * interior + extrap * (1 - interior);
  }

  const fineEtf = computeEdgeTangentFlow(hairInternalLum, width, height, Math.max(1.5, width * 0.0022), 2);
  const lockEtf = computeEdgeTangentFlow(hairInternalLum, width, height, Math.max(3.4, width * 0.005), 3);

  const headCx = landmarks.headCenter.x * width;
  const browY = Math.min(landmarks.leftEye.y, landmarks.rightEye.y) * height - landmarks.headRy * height * 0.16;

  const tx = new Float32Array(n);
  const ty = new Float32Array(n);
  const coherence = new Float32Array(n);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    const isTopCrown = 1 - smoothstep(browY - height * 0.06, browY + height * 0.05, y);

    for (let x = 0; x < width; x++) {
      const idx = row + x;

      const wf = 0.55 * (0.18 + fineEtf.coherence[idx]);
      const wl = 0.45 * (0.18 + lockEtf.coherence[idx]);
      const eCos2 =
        wf * (fineEtf.tx[idx] * fineEtf.tx[idx] - fineEtf.ty[idx] * fineEtf.ty[idx]) +
        wl * (lockEtf.tx[idx] * lockEtf.tx[idx] - lockEtf.ty[idx] * lockEtf.ty[idx]);
      const eSin2 =
        wf * (2 * fineEtf.tx[idx] * fineEtf.ty[idx]) +
        wl * (2 * lockEtf.tx[idx] * lockEtf.ty[idx]);
      const etfCoh = clamp(Math.max(fineEtf.coherence[idx], lockEtf.coherence[idx]), 0, 1);

      // In low-contrast deep black hair cores on top of the crown, bias gently upward/forward
      // for natural textured crop lift; below brow line, bias downward along gravity drape.
      const sideSign = x < headCx ? -1 : 1;
      let px = sideSign * 0.44 * isTopCrown + sideSign * 0.08 * (1 - isTopCrown);
      let py = -0.82 * isTopCrown + 0.96 * (1 - isTopCrown);
      const plen = Math.hypot(px, py) || 1;
      px /= plen;
      py /= plen;
      const pCos2 = px * px - py * py;
      const pSin2 = 2 * px * py;

      const trust = clamp(0.22 + etfCoh * 1.18, 0.22, 0.96);
      const eMag = Math.hypot(eCos2, eSin2) || 1;
      const bCos2 = (eCos2 / eMag) * trust + pCos2 * (1 - trust);
      const bSin2 = (eSin2 / eMag) * trust + pSin2 * (1 - trust);

      const theta = 0.5 * Math.atan2(bSin2, bCos2);
      let vx = Math.cos(theta);
      let vy = Math.sin(theta);
      if (vy < 0 || (vy === 0 && vx < 0)) {
        vx = -vx;
        vy = -vy;
      }

      tx[idx] = vx;
      ty[idx] = vy;
      coherence[idx] = clamp(0.45 + 0.55 * etfCoh, 0, 1);
    }
  }

  return { width, height, tx, ty, coherence };
}

/**
 * Decompose the portrait into high-definition micro-detail illumination + macro 3D plane
 * illumination, preserving 100% of real photographic facial & garment micro-planes while
 * enforcing authentic pen-portrait value hierarchy.
 */
export function computeIntrinsicPortraitFields(
  rawLum: Float32Array,
  regions: RegionMasks,
  landmarks: FaceLandmarks,
  anatomy: AnatomicalMeshFeatures,
  width: number,
  height: number
): IntrinsicPortraitFields {
  const n = width * height;

  // 1. Detail-preserving micro-illumination (r=2px removes 1px camera grain, preserves every real feature!)
  const detailIllumination = guidedFilter(rawLum, rawLum, width, height, 2, 0.0012);

  // 2. Macro 3D plane illumination (suppresses pores while holding structural plane turns)
  const rMid = Math.max(3, Math.round(width * 0.011));
  const smoothIllumination = guidedFilter(rawLum, detailIllumination, width, height, rMid, 0.0065);

  const microCrease = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    microCrease[i] = Math.max(0, smoothIllumination[i] - rawLum[i]);
  }

  // 3. Skin & Neck Artist Value Calibration
  const skinAndNeckWeight = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    skinAndNeckWeight[i] = clamp(
      regions.skin[i] + regions.neck[i] * 0.8 + regions.ears[i] * 0.5,
      0,
      1
    );
  }
  const [skinP06, skinP28, skinP58, skinP88] = computeWeightedPercentiles(
    detailIllumination,
    skinAndNeckWeight,
    [0.06, 0.28, 0.58, 0.88]
  );

  // Top ~34% brightest lit skin stays pure paper white; subtle mid-halftones & micro-planes are preserved!
  const skinHighlightFloor = Math.max(skinP28 + 0.09, skinP58 * 0.62 + skinP88 * 0.38);
  const skinShadowAnchor = Math.min(skinHighlightFloor - 0.14, skinP06);
  const skinSpan = Math.max(0.14, skinHighlightFloor - skinShadowAnchor);

  // 4. Clothing Full-Structure Calibration (honors both real garment darkness AND fold/rib contrast!)
  const [clothP10, clothP50, clothP86] = computeWeightedPercentiles(
    detailIllumination,
    regions.clothing,
    [0.10, 0.50, 0.86]
  );
  const clothSpan = Math.max(0.12, clothP86 - clothP10);
  const clothBlur = gaussianBlur(smoothIllumination, width, height, Math.max(4, width * 0.024));

  const skinShade = new Float32Array(n);
  const neckShade = new Float32Array(n);
  const clothShade = new Float32Array(n);
  const hairDarkness = new Float32Array(n);
  const hairSheen = new Float32Array(n);
  const targetDarkness = new Float32Array(n);

  const hairBlurBroad = gaussianBlur(rawLum, width, height, Math.max(2.2, width * 0.009));

  // Is the garment inherently dark (like a navy turtleneck or dark Oxford shirt) vs a light t-shirt?
  // Keep garment base airy (<= 0.17) so dark clothes read as architectural pen sketches with breathing white paper!
  const darkGarmentBase = clamp((0.46 - clothP50) * 0.42, 0, 0.17);

  for (let i = 0; i < n; i++) {
    const fg = regions.foreground[i];
    if (fg < 0.01) continue;
    const catchBlock = 1 - regions.catchlights[i];

    const blendedSkinLum = detailIllumination[i] * 0.62 + smoothIllumination[i] * 0.38;

    // --- SKIN & EAR SHADING (Rich micro-plane fidelity, translucent gray ceiling <= 0.54) ---
    const rawSkinT = clamp((skinHighlightFloor - blendedSkinLum) / skinSpan, 0, 1);
    const curvedSkin =
      Math.pow(rawSkinT, 1.08) * 0.45 +
      smoothstep(0.62, 1.0, rawSkinT) * 0.06 +
      microCrease[i] * 0.36;
    const skinWeight = clamp(regions.skin[i] + regions.ears[i], 0, 1);
    skinShade[i] = clamp(curvedSkin, 0, 0.54) * skinWeight * fg * catchBlock;

    // --- NECK SHADING (Strong anatomical sub-mandibular cast shadow & neck cylinder modeling) ---
    const neckHighlight = skinHighlightFloor * 1.03;
    const rawNeckT = clamp(
      (neckHighlight - blendedSkinLum) / Math.max(0.14, skinSpan * 0.92),
      0,
      1
    );
    const curvedNeck = Math.pow(rawNeckT, 1.04) * 0.58 + microCrease[i] * 0.34;
    neckShade[i] = clamp(curvedNeck, 0, 0.65) * regions.neck[i] * fg;

    // --- CLOTHING SHADING (Grounded, full-structure fold & seam hatching without heavy dark carpets!) ---
    const foldValley = clamp((clothBlur[i] - detailIllumination[i]) * 3.8, 0, 0.36);
    const relClothShade = clamp((clothP86 - detailIllumination[i]) / clothSpan, 0, 1) * 0.24;
    const clothVal = darkGarmentBase + relClothShade + foldValley + microCrease[i] * 0.42;
    clothShade[i] = clamp(clothVal, 0, 0.48) * regions.clothing[i] * fg;

    // --- HAIR DARKNESS & SPECULAR LOCK SHEEN ---
    const hW = regions.hair[i];
    if (hW > 0.02) {
      // Anchor directly to TRUE photographic hair luminance so silver hair stays crisp silver-and-charcoal
      // while dark hair builds rich black lock depth without ever losing lit locks!
      const localRidge = clamp((rawLum[i] - hairBlurBroad[i]) * 5.0, 0, 1);
      const brightHighlight = smoothstep(0.55, 0.88, rawLum[i]);
      const sheen = clamp(Math.max(localRidge * 0.82, brightHighlight * 0.65), 0, 1);
      hairSheen[i] = sheen * hW;

      const truePhotoDark = 1 - rawLum[i];
      // Floor of 0.22 ensures even platinum/silver/lit-brown locks receive crisp fine directional strands!
      hairDarkness[i] =
        clamp(Math.max(0.22, truePhotoDark * 1.08) * (1 - localRidge * 0.35), 0.18, 0.98) *
        smoothstep(0.04, 0.45, hW) *
        fg;
    }

    // --- COMPOSITE TARGET DARKNESS ---
    const featureAnchorBoost =
      (regions.eyes[i] * 0.48 +
        regions.eyebrows[i] * 0.38 +
        regions.lips[i] * 0.28 +
        regions.nose[i] * 0.22) *
      clamp(1 - rawLum[i], 0, 1);
    const beardBoost =
      (regions.facialHair ? regions.facialHair[i] : 0) * clamp((1 - rawLum[i]) * 0.78, 0, 0.72);
    const glassesBoost =
      (regions.accessories ? regions.accessories[i] : 0) * clamp((1 - rawLum[i]) * 0.88, 0, 0.92);

    targetDarkness[i] = clamp(
      Math.max(
        skinShade[i],
        neckShade[i],
        clothShade[i],
        hairDarkness[i],
        featureAnchorBoost,
        beardBoost,
        glassesBoost
      ) * catchBlock,
      0,
      0.98
    );
  }

  const hairFlowField = computeAnisotropicHairFlowField(
    rawLum,
    regions,
    landmarks,
    anatomy,
    width,
    height
  );

  // Garment flow field: blend fabric fold ETF (38%) with artist wrist diagonal (-48 deg, 62%)
  const rawEtf = computeEdgeTangentFlow(detailIllumination, width, height, 2.0, 2);
  const wristRad = (-48 * Math.PI) / 180;
  const wCos2 = Math.cos(2 * wristRad);
  const wSin2 = Math.sin(2 * wristRad);
  const ctxArr = new Float32Array(n);
  const ctyArr = new Float32Array(n);
  const cCoh = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const etfTrust = clamp(rawEtf.coherence[i] * 0.42, 0, 0.45);
    const eCos2 = rawEtf.tx[i] * rawEtf.tx[i] - rawEtf.ty[i] * rawEtf.ty[i];
    const eSin2 = 2 * rawEtf.tx[i] * rawEtf.ty[i];
    const bx = eCos2 * etfTrust + wCos2 * (1 - etfTrust);
    const by = eSin2 * etfTrust + wSin2 * (1 - etfTrust);
    const ang = 0.5 * Math.atan2(by, bx);
    let vx = Math.cos(ang);
    let vy = Math.sin(ang);
    if (vy < 0 || (vy === 0 && vx < 0)) {
      vx = -vx;
      vy = -vy;
    }
    ctxArr[i] = vx;
    ctyArr[i] = vy;
    cCoh[i] = 0.85;
  }
  const clothFlowField: OrientationField = { width, height, tx: ctxArr, ty: ctyArr, coherence: cCoh };

  return {
    detailIllumination,
    smoothIllumination,
    microCrease,
    skinShade,
    neckShade,
    clothShade,
    hairDarkness,
    hairSheen,
    targetDarkness,
    hairFlowField,
    clothFlowField,
  };
}
