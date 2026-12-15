import { fitCubicBezierPath } from './bezier';
import { clamp, sampleField } from './image-ops';
import type { SeededRandom } from './prng';
import {
  computeImageDrivenHairMap,
  extractStructuralContours,
  generateParallelHatchStrokes,
} from './sketch-engine';
import { OccupancyGrid, traceStreamlineRK2, traceXDoGContours } from './strokes';
import { computeTonalFeedback } from './tonal-feedback';
import type {
  FaceLandmarks,
  LayerId,
  OrientationField,
  RegionMasks,
  RenderConfig,
  Vec2,
  VectorStroke,
} from './types';

type LayerContext = {
  width: number;
  height: number;
  targetDarkness: Float32Array;
  xdog: Float32Array;
  etf: OrientationField;
  surface: OrientationField;
  blended: OrientationField;
  regions: RegionMasks;
  landmarks: FaceLandmarks;
  config: RenderConfig;
  rng: SeededRandom;
  strokes: VectorStroke[];
  nextOrder: () => number;
};

function pushStroke(
  ctx: LayerContext,
  layer: LayerId,
  points: Vec2[],
  width: number,
  opacity: number,
  taper: number
): void {
  if (points.length < 2) return;
  const segments = fitCubicBezierPath(points, ctx.config.curveTolerance);
  if (segments.length === 0) return;
  const orderIndex = ctx.nextOrder();
  ctx.strokes.push({
    id: `${layer}-${orderIndex}`,
    layer,
    segments,
    points,
    width: clamp(width * ctx.config.penThickness, 0.24, 2.3),
    opacity: clamp(opacity, 0.08, 0.98),
    taper: clamp(taper, 0, 1),
    orderIndex,
    kind: 'stroke',
  });
}

function getQualityScale(quality: RenderConfig['quality']): {
  gridStep: number;
  maxSeeds: number;
  hatchBaseSpacing: number;
} {
  if (quality === 'draft') {
    return { gridStep: 4, maxSeeds: 1800, hatchBaseSpacing: 5.2 };
  }
  if (quality === 'high') {
    return { gridStep: 2, maxSeeds: 5200, hatchBaseSpacing: 4.2 };
  }
  return { gridStep: 3, maxSeeds: 3400, hatchBaseSpacing: 4.6 };
}

function makeFixedAngleField(width: number, height: number, angleDeg: number): OrientationField {
  const n = width * height;
  const rad = (angleDeg * Math.PI) / 180;
  const tx = new Float32Array(n).fill(Math.cos(rad));
  const ty = new Float32Array(n).fill(Math.sin(rad));
  const coherence = new Float32Array(n).fill(1);
  return { width, height, tx, ty, coherence };
}

/**
 * Assign a contour or hatch stroke to the best semantic SVG layer based on
 * its midpoint (preserving all 12 editable SVG layers and progressive replay order
 * without ever imposing fake geometric shading ovals onto the image).
 */
function classifyContourLayer(
  pts: Vec2[],
  regions: RegionMasks,
  hairMap: Float32Array,
  width: number,
  height: number
): LayerId {
  const mid = pts[Math.floor(pts.length * 0.5)];
  const x = mid.x;
  const y = mid.y;

  if (sampleField(regions.eyes, width, height, x, y) > 0.42) return 'eyes';
  if (sampleField(regions.eyebrows, width, height, x, y) > 0.45) return 'eyebrows';
  if (sampleField(regions.lips, width, height, x, y) > 0.45) return 'lips';
  if (sampleField(regions.nose, width, height, x, y) > 0.48) return 'nose';
  if (sampleField(regions.ears, width, height, x, y) > 0.48) return 'ears';
  if (sampleField(regions.clothing, width, height, x, y) > 0.52) return 'clothing';
  if (sampleField(regions.neck, width, height, x, y) > 0.52) return 'neck';
  if (sampleField(hairMap, width, height, x, y) > 0.58) return 'hair';
  return 'face-contours';
}

function classifyHatchLayer(
  pts: Vec2[],
  regions: RegionMasks,
  width: number,
  height: number,
  isCross: boolean
): LayerId {
  if (isCross) return 'cross-hatching';
  const mid = pts[Math.floor(pts.length * 0.5)];
  if (sampleField(regions.clothing, width, height, mid.x, mid.y) > 0.52) return 'clothing';
  if (sampleField(regions.neck, width, height, mid.x, mid.y) > 0.52) return 'neck';
  return 'primary-hatching';
}

function sampleRegionSeeds(
  width: number,
  height: number,
  darkness: Float32Array,
  regionMask: Float32Array,
  minDarkness: number,
  minRegion: number,
  step: number,
  rng: SeededRandom,
  maxSeeds: number
): Array<{ x: number; y: number; dark: number }> {
  const seeds: Array<{ x: number; y: number; dark: number }> = [];
  for (let y = 3; y < height - 3; y += step) {
    for (let x = 3; x < width - 3; x += step) {
      const jx = clamp(x + rng.range(-step * 0.42, step * 0.42), 2, width - 3);
      const jy = clamp(y + rng.range(-step * 0.42, step * 0.42), 2, height - 3);
      const rW = sampleField(regionMask, width, height, jx, jy);
      if (rW < minRegion) continue;
      const d = sampleField(darkness, width, height, jx, jy);
      if (d < minDarkness) continue;
      if (rng.next() < clamp((d - minDarkness) * 2.4 + 0.28, 0.25, 1)) {
        seeds.push({ x: jx, y: jy, dark: d });
      }
    }
  }
  seeds.sort((a, b) => b.dark - a.dark);
  if (seeds.length > maxSeeds) {
    seeds.length = maxSeeds;
  }
  seeds.sort((a, b) => a.y * 0.55 + a.x * 0.45 - (b.y * 0.55 + b.x * 0.45));
  return seeds;
}

function renderFlowStrokes(
  ctx: LayerContext,
  opts: {
    layer: LayerId;
    field: OrientationField;
    darkness: Float32Array;
    mask: Float32Array;
    minDarkness: number;
    minRegion: number;
    stepSize: number;
    maxSteps: number;
    minSpacing: number;
    maxSpacing: number;
    baseWidth: number;
    baseOpacity: number;
    angleOffsetDeg?: number;
    organicJitter: number;
    taper: number;
    seedStep: number;
    maxSeeds: number;
    occupancy?: OccupancyGrid;
  }
): OccupancyGrid {
  const occupancy = opts.occupancy ?? new OccupancyGrid(ctx.width, ctx.height, 2);
  const seeds = sampleRegionSeeds(
    ctx.width,
    ctx.height,
    opts.darkness,
    opts.mask,
    opts.minDarkness,
    opts.minRegion,
    opts.seedStep,
    ctx.rng,
    opts.maxSeeds
  );
  const angleOffsetRad = ((opts.angleOffsetDeg ?? 0) * Math.PI) / 180;

  for (let i = 0; i < seeds.length; i++) {
    const s = seeds[i];
    const spacing =
      opts.maxSpacing - clamp(s.dark, 0, 1) * (opts.maxSpacing - opts.minSpacing);
    if (occupancy.isBlocked(s.x, s.y, spacing * 0.78, 0.92)) continue;

    const poly = traceStreamlineRK2({
      field: opts.field,
      darknessField: opts.darkness,
      regionMask: opts.mask,
      catchlights: ctx.regions.catchlights,
      occupancy,
      startX: s.x,
      startY: s.y,
      stepSize: opts.stepSize,
      maxSteps: opts.maxSteps,
      minDarkness: opts.minDarkness * 0.72,
      minRegionWeight: opts.minRegion * 0.65,
      angleOffsetRad,
      minSpacingPx: opts.minSpacing,
      maxSpacingPx: opts.maxSpacing,
      organicJitter: opts.organicJitter,
      rng: ctx.rng,
    });

    if (poly.length >= 3) {
      occupancy.markStroke(poly, 1.0);
      const widthMod = opts.baseWidth * (0.76 + s.dark * 0.48);
      const opacityMod = opts.baseOpacity * (0.64 + s.dark * 0.42);
      pushStroke(ctx, opts.layer, poly, widthMod, opacityMod, opts.taper);
    }
  }

  return occupancy;
}

/**
 * Pure Pen-and-Ink Procedural Portrait Renderer (Zero AI Models, Zero Paint Blobs, Zero Fishnet).
 *
 * Synthesizes authentic hand-drawn ballpoint/technical-pen sketches matching professional
 * illustration craft:
 *  1. 1px-thinned NMS + Hysteresis structural pen contours (jawline, eyes, pupils, nostrils,
 *     lip crease, ears, glasses, shirt collar — works on single AND group photos!)
 *  2. 4-tier interleaved strictly-parallel artist wrist-angle (`-50°` `/`) pen hatching
 *     with generous pure white paper highlights and acute-angle (`28°`) deep shadow depth
 *  3. Image-driven feathery tapered ETF pen-flick strokes for hair, eyebrows, beards, and
 *     jet-black ink core accents (pupils, lash roots, nostril cavities)
 *  4. Closed-loop multiscale tonal feedback residual accent refinement
 */
export function runPortraitRenderers(
  width: number,
  height: number,
  rawLum: Float32Array,
  normLum: Float32Array,
  targetDarkness: Float32Array,
  xdog: Float32Array,
  etf: OrientationField,
  surface: OrientationField,
  blended: OrientationField,
  regions: RegionMasks,
  landmarks: FaceLandmarks,
  config: RenderConfig,
  rng: SeededRandom
): {
  strokes: VectorStroke[];
  renderedToneBeforeFeedback: Float32Array;
  renderedToneAfterFeedback: Float32Array;
  residualErrorMap: Float32Array;
  tonalRmseBefore: number;
  tonalRmseAfter: number;
  inkCoveragePercent: number;
} {
  let orderCounter = 0;
  const ctx: LayerContext = {
    width,
    height,
    targetDarkness,
    xdog,
    etf,
    surface,
    blended,
    regions,
    landmarks,
    config,
    rng,
    strokes: [],
    nextOrder: () => orderCounter++,
  };

  const q = getQualityScale(config.quality);
  const density = config.shadowDensity;
  const contourScale = config.contourWeight;

  // --- RESEARCH LAB BASELINE COMPARISON MODES ---
  if (config.algorithmMode === 'xdog-only') {
    const contours = extractStructuralContours(
      normLum,
      regions.foreground,
      regions.catchlights,
      width,
      height,
      {
        highThreshold: clamp(0.24 / Math.max(0.45, contourScale), 0.11, 0.42),
        lowThreshold: clamp(0.11 / Math.max(0.45, contourScale), 0.05, 0.22),
        minLengthPts: 4,
        maxLengthPts: 95,
      }
    );
    for (const c of contours) {
      const w = clamp(0.45 + c.avgStrength * 0.45 + c.avgDarkness * 0.25, 0.42, 1.15);
      const op = clamp(0.48 + c.avgStrength * 0.42, 0.42, 0.94);
      pushStroke(ctx, 'face-contours', c.points, w, op, 0.72);
    }
    const fb = computeTonalFeedback(ctx.strokes, targetDarkness, regions.foreground, width, height);
    return {
      strokes: ctx.strokes,
      renderedToneBeforeFeedback: fb.renderedTone,
      renderedToneAfterFeedback: fb.renderedTone,
      residualErrorMap: fb.residualError,
      tonalRmseBefore: fb.rmse,
      tonalRmseAfter: fb.rmse,
      inkCoveragePercent: fb.inkCoveragePercent,
    };
  }

  if (config.algorithmMode === 'fixed-hatching') {
    const fixedField = makeFixedAngleField(width, height, -50);
    renderFlowStrokes(ctx, {
      layer: 'primary-hatching',
      field: fixedField,
      darkness: targetDarkness,
      mask: regions.foreground,
      minDarkness: clamp(0.18 / density, 0.10, 0.32),
      minRegion: 0.22,
      stepSize: 2.2,
      maxSteps: 28,
      minSpacing: clamp(2.0 / density, 1.3, 4.0),
      maxSpacing: clamp(6.8 / density, 4.2, 11.5),
      baseWidth: 0.44,
      baseOpacity: 0.56,
      organicJitter: 0.015,
      taper: 0.78,
      seedStep: q.gridStep,
      maxSeeds: Math.round(q.maxSeeds * 0.9),
    });
    if (config.crossHatching) {
      renderFlowStrokes(ctx, {
        layer: 'cross-hatching',
        field: fixedField,
        darkness: targetDarkness,
        mask: regions.foreground,
        minDarkness: clamp(0.48 / density, 0.30, 0.68),
        minRegion: 0.25,
        stepSize: 2.2,
        maxSteps: 20,
        minSpacing: clamp(2.8 / density, 1.8, 5.0),
        maxSpacing: clamp(7.8 / density, 4.8, 12.0),
        baseWidth: 0.38,
        baseOpacity: 0.44,
        angleOffsetDeg: config.crossHatchAngle,
        organicJitter: 0.018,
        taper: 0.80,
        seedStep: q.gridStep + 1,
        maxSeeds: Math.round(q.maxSeeds * 0.42),
      });
    }
    const fb = computeTonalFeedback(ctx.strokes, targetDarkness, regions.foreground, width, height);
    return {
      strokes: ctx.strokes,
      renderedToneBeforeFeedback: fb.renderedTone,
      renderedToneAfterFeedback: fb.renderedTone,
      residualErrorMap: fb.residualError,
      tonalRmseBefore: fb.rmse,
      tonalRmseAfter: fb.rmse,
      inkCoveragePercent: fb.inkCoveragePercent,
    };
  }

  if (config.algorithmMode === 'tensor-hatching') {
    const polys = traceXDoGContours(
      xdog,
      etf,
      regions.foreground,
      regions.catchlights,
      0.34,
      3,
      48,
      1.6
    );
    for (const poly of polys) {
      pushStroke(ctx, 'face-contours', poly, 0.56, 0.78, 0.75);
    }
    renderFlowStrokes(ctx, {
      layer: 'primary-hatching',
      field: etf,
      darkness: targetDarkness,
      mask: regions.foreground,
      minDarkness: clamp(0.18 / density, 0.10, 0.32),
      minRegion: 0.22,
      stepSize: 2.0,
      maxSteps: 28,
      minSpacing: clamp(1.9 / density, 1.3, 4.0),
      maxSpacing: clamp(6.8 / density, 4.0, 11.2),
      baseWidth: 0.45,
      baseOpacity: 0.56,
      organicJitter: 0.02,
      taper: 0.80,
      seedStep: q.gridStep,
      maxSeeds: q.maxSeeds,
    });
    const fb = computeTonalFeedback(ctx.strokes, targetDarkness, regions.foreground, width, height);
    return {
      strokes: ctx.strokes,
      renderedToneBeforeFeedback: fb.renderedTone,
      renderedToneAfterFeedback: fb.renderedTone,
      residualErrorMap: fb.residualError,
      tonalRmseBefore: fb.rmse,
      tonalRmseAfter: fb.rmse,
      inkCoveragePercent: fb.inkCoveragePercent,
    };
  }

  // =========================================================================
  // COMPLETE AUTHENTIC PEN-AND-INK PORTRAIT SKETCH ENGINE
  // Zero paint blobs · Zero fishnet · 100% pure crisp cubic Bezier pen strokes
  // =========================================================================

  // Image-driven dark hair/brow/beard/lash fiber map (works on single & group photos!)
  const imageHairMap = computeImageDrivenHairMap(
    rawLum,
    normLum,
    etf,
    regions.foreground,
    width,
    height
  );

  // -------------------------------------------------------------------------
  // STAGE A: RAZOR-SHARP 1px NMS + HYSTERESIS STRUCTURAL PEN CONTOURS
  // Captures jawline, eyelids, pupils, nostrils, lip line, ear helix, glasses,
  // headbands, collar seams, and every face in multi-person photographs!
  // -------------------------------------------------------------------------
  const contourHigh = clamp(0.27 / Math.max(0.45, contourScale), 0.13, 0.46);
  const contourLow = contourHigh * 0.44;
  const structuralContours = extractStructuralContours(
    normLum,
    regions.foreground,
    regions.catchlights,
    width,
    height,
    {
      highThreshold: contourHigh,
      lowThreshold: contourLow,
      minLengthPts: 4,
      maxLengthPts: 96,
    }
  );

  for (let i = 0; i < structuralContours.length; i++) {
    const c = structuralContours[i];
    const layer = classifyContourLayer(c.points, regions, imageHairMap, width, height);
    const isCriticalFeature =
      layer === 'eyes' || layer === 'eyebrows' || layer === 'lips' || layer === 'nose';
    const strengthN = clamp((c.avgStrength - contourLow) / Math.max(0.15, 0.85 - contourLow), 0, 1);

    // Expressive ink weight: punchy black ink on strong dark edges (eyes/lashes/nostrils/jawline),
    // airy whisper-fine line on subtle midtone creases
    const strokeW = clamp(
      (isCriticalFeature ? 0.62 : 0.46) + strengthN * 0.54 + c.avgDarkness * 0.34,
      0.38,
      1.48
    );
    const strokeOp = clamp(
      (isCriticalFeature ? 0.70 : 0.48) + strengthN * 0.36 + c.avgDarkness * 0.22,
      0.38,
      0.98
    );
    pushStroke(ctx, layer, c.points, strokeW, strokeOp, isCriticalFeature ? 0.68 : 0.82);
  }

  // -------------------------------------------------------------------------
  // STAGE B: 4-TIER INTERLEAVED PARALLEL WRIST-ANGLE PEN-SKETCH HATCHING
  // Matches reference image #4: crisp short parallel `/` diagonal pen strokes
  // with pure white paper on highlights, ZERO crossing in light/midtones,
  // and subtle acute-angle (`28°`) secondary depth strictly in deep shadows!
  // -------------------------------------------------------------------------
  const primaryAngleDeg = -50; // Natural right-handed artist `/` wrist stroke angle
  const baseSpacing = clamp(q.hatchBaseSpacing / Math.pow(density, 0.72), 2.8, 7.6);
  const scaleFactor = width / 400; // Maintain visual stroke proportions across Draft/Standard/High
  const scaledSpacing = baseSpacing * clamp(scaleFactor, 0.75, 1.3);

  // Tier 1: Light midtone parallel hatching (Phase 0.0) — generous pure white highlights preserved!
  const tier1 = generateParallelHatchStrokes({
    darkness: targetDarkness,
    mask: regions.foreground,
    catchlights: regions.catchlights,
    excludeMask: imageHairMap,
    width,
    height,
    angleDeg: primaryAngleDeg,
    spacingPx: scaledSpacing,
    phaseOffset: 0.0,
    threshold: clamp(0.19 / Math.pow(density, 0.4), 0.11, 0.30),
    stepPx: 1.9,
    minStrokeLenPx: 5.5,
    maxStrokeLenPx: 26 * scaleFactor,
    warpAmp: 1.45 * scaleFactor,
    rng,
  });
  for (let i = 0; i < tier1.length; i++) {
    const st = tier1[i];
    const layer = classifyHatchLayer(st.points, regions, width, height, false);
    const isCloth = layer === 'clothing';
    const w = (isCloth ? 0.36 : 0.35) + st.avgDarkness * 0.16;
    const op = clamp(0.24 + st.avgDarkness * 0.36, 0.22, 0.52);
    pushStroke(ctx, layer, st.points, w, op, 0.90);
  }

  // Tier 2: Mid-shadow interleaved parallel hatching (Phase 0.5 -> strictly parallel, zero crossing!)
  const tier2 = generateParallelHatchStrokes({
    darkness: targetDarkness,
    mask: regions.foreground,
    catchlights: regions.catchlights,
    excludeMask: imageHairMap,
    width,
    height,
    angleDeg: primaryAngleDeg,
    spacingPx: scaledSpacing,
    phaseOffset: 0.5,
    threshold: clamp(0.35 / Math.pow(density, 0.4), 0.21, 0.48),
    stepPx: 1.85,
    minStrokeLenPx: 5.0,
    maxStrokeLenPx: 22 * scaleFactor,
    warpAmp: 1.45 * scaleFactor,
    rng,
  });
  for (let i = 0; i < tier2.length; i++) {
    const st = tier2[i];
    const layer = classifyHatchLayer(st.points, regions, width, height, false);
    const w = 0.40 + st.avgDarkness * 0.18;
    const op = clamp(0.36 + st.avgDarkness * 0.40, 0.34, 0.68);
    pushStroke(ctx, layer, st.points, w, op, 0.88);
  }

  // Tier 3: Deep-shadow quarter-phase parallel hatching (Phases 0.25 & 0.75 -> dramatic ink depth!)
  for (const phase of [0.25, 0.75]) {
    const tier3 = generateParallelHatchStrokes({
      darkness: targetDarkness,
      mask: regions.foreground,
      catchlights: regions.catchlights,
      excludeMask: imageHairMap,
      width,
      height,
      angleDeg: primaryAngleDeg,
      spacingPx: scaledSpacing,
      phaseOffset: phase,
      threshold: clamp((phase === 0.25 ? 0.50 : 0.64) / Math.pow(density, 0.38), 0.34, 0.76),
      stepPx: 1.75,
      minStrokeLenPx: 4.0,
      maxStrokeLenPx: 17 * scaleFactor,
      warpAmp: 1.35 * scaleFactor,
      rng,
    });
    for (let i = 0; i < tier3.length; i++) {
      const st = tier3[i];
      const layer = classifyHatchLayer(st.points, regions, width, height, false);
      const w = 0.46 + st.avgDarkness * 0.22;
      const op = clamp(0.50 + st.avgDarkness * 0.44, 0.48, 0.88);
      pushStroke(ctx, layer, st.points, w, op, 0.86);
    }
  }

  // Tier 4: Classic Acute-Angle Pen Cross-Hatching strictly in Deep Cast Shadows (NO FISHNET!)
  // Uses user's crossHatchAngle (default 28°) so strokes form delicate diamond shading, never 90° mesh!
  if (config.crossHatching) {
    const acuteOffset = clamp(config.crossHatchAngle, 16, 46);
    const crossAngleDeg = primaryAngleDeg + acuteOffset;
    const tier4 = generateParallelHatchStrokes({
      darkness: targetDarkness,
      mask: regions.foreground,
      catchlights: regions.catchlights,
      excludeMask: imageHairMap,
      width,
      height,
      angleDeg: crossAngleDeg,
      spacingPx: scaledSpacing * 0.78,
      phaseOffset: 0.25,
      threshold: clamp(0.46 / Math.pow(density, 0.42), 0.28, 0.64),
      stepPx: 1.85,
      minStrokeLenPx: 4.2,
      maxStrokeLenPx: 16 * scaleFactor,
      warpAmp: 1.15 * scaleFactor,
      rng,
    });
    for (let i = 0; i < tier4.length; i++) {
      const st = tier4[i];
      const w = 0.40 + st.avgDarkness * 0.20;
      const op = clamp(0.36 + st.avgDarkness * 0.42, 0.32, 0.74);
      pushStroke(ctx, 'cross-hatching', st.points, w, op, 0.88);
    }
  }

  // -------------------------------------------------------------------------
  // STAGE C: RICH JET-BLACK FEATHERY INK HAIR, EYEBROWS, BEARD & PUPIL CORES
  // 3-pass pure directional ETF pen flicks (zero paint blobs!) — achieves the
  // authentic jet-black textured ballpoint hair, crisp brows, and gleaming eyes
  // of reference image #4 while preserving bright white hair highlight slivers!
  // -------------------------------------------------------------------------
  const hairDensity = clamp(config.hairDetail * density, 0.5, 2.2);

  // Pass 1: Primary sweeping directional ETF hair & brow pen strokes
  renderFlowStrokes(ctx, {
    layer: 'hair',
    field: etf,
    darkness: targetDarkness,
    mask: imageHairMap,
    minDarkness: clamp(0.24 / Math.pow(hairDensity, 0.35), 0.14, 0.36),
    minRegion: 0.18,
    stepSize: 1.65,
    maxSteps: 28,
    minSpacing: clamp((0.88 * scaleFactor) / Math.pow(hairDensity, 0.55), 0.65, 1.8),
    maxSpacing: clamp((2.9 * scaleFactor) / Math.pow(hairDensity, 0.5), 1.8, 5.0),
    baseWidth: 0.72,
    baseOpacity: 0.88,
    organicJitter: 0.022,
    taper: 0.96,
    seedStep: Math.max(2, q.gridStep - 1),
    maxSeeds: Math.round(q.maxSeeds * 1.35 * Math.min(1.4, hairDensity)),
  });

  // Pass 2: Deep dark-hair & eyebrow ink volume (+9° natural feathery pen weave)
  const deepHairMask = new Float32Array(width * height);
  for (let i = 0; i < deepHairMask.length; i++) {
    const d = targetDarkness[i];
    deepHairMask[i] =
      d > 0.46 ? clamp((d - 0.42) * 2.6, 0, 1) * Math.max(imageHairMap[i], regions.eyebrows[i]) : 0;
  }
  renderFlowStrokes(ctx, {
    layer: 'hair',
    field: etf,
    darkness: targetDarkness,
    mask: deepHairMask,
    minDarkness: 0.46,
    minRegion: 0.16,
    stepSize: 1.5,
    maxSteps: 22,
    minSpacing: clamp((0.76 * scaleFactor) / Math.pow(hairDensity, 0.5), 0.58, 1.5),
    maxSpacing: clamp((2.1 * scaleFactor) / Math.pow(hairDensity, 0.45), 1.3, 3.6),
    baseWidth: 0.82,
    baseOpacity: 0.94,
    angleOffsetDeg: 9,
    organicJitter: 0.024,
    taper: 0.95,
    seedStep: Math.max(2, q.gridStep - 1),
    maxSeeds: Math.round(q.maxSeeds * 1.15 * Math.min(1.35, hairDensity)),
  });

  // Pass 3: Jet-black ink core flicks (pupils, upper lash roots, nostrils, deepest hair shadow)
  const coreDarkMask = new Float32Array(width * height);
  for (let i = 0; i < coreDarkMask.length; i++) {
    const d = targetDarkness[i];
    // Boost dark eye/pupil/brow/nostril pockets slightly earlier so eyes & pupils pop jet black!
    const featureBoost = (regions.eyes[i] * 0.14 + regions.eyebrows[i] * 0.08 + regions.nose[i] * 0.06);
    const effDark = d + featureBoost;
    coreDarkMask[i] =
      effDark > 0.56 ? clamp((effDark - 0.52) * 3.0, 0, 1) * regions.foreground[i] : 0;
  }
  renderFlowStrokes(ctx, {
    layer: 'eyes',
    field: etf,
    darkness: targetDarkness,
    mask: coreDarkMask,
    minDarkness: 0.48,
    minRegion: 0.16,
    stepSize: 1.35,
    maxSteps: 14,
    minSpacing: clamp(0.72 * scaleFactor, 0.55, 1.4),
    maxSpacing: clamp(1.85 * scaleFactor, 1.2, 3.0),
    baseWidth: 0.86,
    baseOpacity: 0.96,
    angleOffsetDeg: -11,
    organicJitter: 0.02,
    taper: 0.90,
    seedStep: Math.max(2, q.gridStep - 1),
    maxSeeds: Math.round(q.maxSeeds * 0.95),
  });

  // -------------------------------------------------------------------------
  // STAGE D: CLOSED-LOOP MULTISCALE TONAL FEEDBACK & MICRO-ACCENT REFINEMENT
  // Computes perceived rendered ink tone vs target darkness and adds selective
  // parallel micro-strokes ONLY where deep shadows remain genuinely under-inked!
  // -------------------------------------------------------------------------
  const fbBefore = computeTonalFeedback(
    ctx.strokes,
    targetDarkness,
    regions.foreground,
    width,
    height
  );

  if (config.stippling) {
    const deficitField = new Float32Array(width * height);
    for (let i = 0; i < deficitField.length; i++) {
      const err = fbBefore.residualError[i];
      // Strictly target genuinely under-inked shadow zones (> 0.22 deficit) so highlights stay pure white
      deficitField[i] =
        err > 0.22 && targetDarkness[i] > 0.34
          ? clamp((err - 0.16) * 2.0, 0, 1) * (1 - regions.catchlights[i])
          : 0;
    }

    const fineAccents = generateParallelHatchStrokes({
      darkness: deficitField,
      mask: regions.foreground,
      catchlights: regions.catchlights,
      width,
      height,
      angleDeg: primaryAngleDeg - 14, // Delicate subtle feather angle
      spacingPx: scaledSpacing * 0.72,
      phaseOffset: 0.5,
      threshold: 0.26,
      stepPx: 1.7,
      minStrokeLenPx: 3.8,
      maxStrokeLenPx: 14 * scaleFactor,
      warpAmp: 1.0 * scaleFactor,
      rng,
    });

    for (let i = 0; i < fineAccents.length; i++) {
      const st = fineAccents[i];
      pushStroke(
        ctx,
        'fine-details',
        st.points,
        0.36 + st.avgDarkness * 0.16,
        clamp(0.32 + st.avgDarkness * 0.34, 0.28, 0.62),
        0.92
      );
    }
  }

  const fbAfter = computeTonalFeedback(
    ctx.strokes,
    targetDarkness,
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

const yieldMainThread = (): Promise<void> =>
  new Promise((resolve) => {
    if (typeof requestAnimationFrame !== 'undefined') {
      requestAnimationFrame(() => resolve());
    } else {
      setTimeout(resolve, 0);
    }
  });

/**
 * Non-blocking, frame-yielding version of runPortraitRenderers that streams real
 * strokes stage-by-stage as they are computed so the artboard Arrow cursor draws
 * the live SVG sketch in real time instead of showing a static loading spinner.
 * Produces byte-for-byte identical strokes to runPortraitRenderers for identical seeds.
 */
export async function runPortraitRenderersAsync(
  width: number,
  height: number,
  rawLum: Float32Array,
  normLum: Float32Array,
  targetDarkness: Float32Array,
  xdog: Float32Array,
  etf: OrientationField,
  surface: OrientationField,
  blended: OrientationField,
  regions: RegionMasks,
  landmarks: FaceLandmarks,
  config: RenderConfig,
  rng: SeededRandom,
  hooks: {
    shouldCancel?: () => boolean;
    onStrokesBatch?: (strokes: VectorStroke[], stageLabel: string, stageFraction: number) => void;
  }
): Promise<{
  strokes: VectorStroke[];
  renderedToneBeforeFeedback: Float32Array;
  renderedToneAfterFeedback: Float32Array;
  residualErrorMap: Float32Array;
  tonalRmseBefore: number;
  tonalRmseAfter: number;
  inkCoveragePercent: number;
} | null> {
  if (config.algorithmMode !== 'complete') {
    const syncRes = runPortraitRenderers(
      width,
      height,
      rawLum,
      normLum,
      targetDarkness,
      xdog,
      etf,
      surface,
      blended,
      regions,
      landmarks,
      config,
      rng
    );
    hooks.onStrokesBatch?.(syncRes.strokes, 'Finalizing paths', 0.95);
    return syncRes;
  }

  let orderCounter = 0;
  const ctx: LayerContext = {
    width,
    height,
    targetDarkness,
    xdog,
    etf,
    surface,
    blended,
    regions,
    landmarks,
    config,
    rng,
    strokes: [],
    nextOrder: () => orderCounter++,
  };

  const q = getQualityScale(config.quality);
  const density = config.shadowDensity;
  const contourScale = config.contourWeight;

  const imageHairMap = computeImageDrivenHairMap(
    rawLum,
    normLum,
    etf,
    regions.foreground,
    width,
    height
  );
  if (hooks.shouldCancel?.()) return null;

  // STAGE A: Structural NMS + Hysteresis Contours
  const contourHigh = clamp(0.27 / Math.max(0.45, contourScale), 0.13, 0.46);
  const contourLow = contourHigh * 0.44;
  const structuralContours = extractStructuralContours(
    normLum,
    regions.foreground,
    regions.catchlights,
    width,
    height,
    {
      highThreshold: contourHigh,
      lowThreshold: contourLow,
      minLengthPts: 4,
      maxLengthPts: 96,
    }
  );
  for (let i = 0; i < structuralContours.length; i++) {
    const c = structuralContours[i];
    const layer = classifyContourLayer(c.points, regions, imageHairMap, width, height);
    const isCriticalFeature =
      layer === 'eyes' || layer === 'eyebrows' || layer === 'lips' || layer === 'nose';
    const strengthN = clamp((c.avgStrength - contourLow) / Math.max(0.15, 0.85 - contourLow), 0, 1);
    const strokeW = clamp(
      (isCriticalFeature ? 0.62 : 0.46) + strengthN * 0.54 + c.avgDarkness * 0.34,
      0.38,
      1.48
    );
    const strokeOp = clamp(
      (isCriticalFeature ? 0.70 : 0.48) + strengthN * 0.36 + c.avgDarkness * 0.22,
      0.38,
      0.98
    );
    pushStroke(ctx, layer, c.points, strokeW, strokeOp, isCriticalFeature ? 0.68 : 0.82);
  }
  hooks.onStrokesBatch?.(ctx.strokes.slice(), 'Drawing contours', 0.34);
  await yieldMainThread();
  if (hooks.shouldCancel?.()) return null;

  // STAGE B: Tier 1 & Tier 2 Parallel Hatching
  const primaryAngleDeg = -50;
  const baseSpacing = clamp(q.hatchBaseSpacing / Math.pow(density, 0.72), 2.8, 7.6);
  const scaleFactor = width / 400;
  const scaledSpacing = baseSpacing * clamp(scaleFactor, 0.75, 1.3);

  const tier1 = generateParallelHatchStrokes({
    darkness: targetDarkness,
    mask: regions.foreground,
    catchlights: regions.catchlights,
    excludeMask: imageHairMap,
    width,
    height,
    angleDeg: primaryAngleDeg,
    spacingPx: scaledSpacing,
    phaseOffset: 0.0,
    threshold: clamp(0.19 / Math.pow(density, 0.4), 0.11, 0.30),
    stepPx: 1.9,
    minStrokeLenPx: 5.5,
    maxStrokeLenPx: 26 * scaleFactor,
    warpAmp: 1.45 * scaleFactor,
    rng,
  });
  for (let i = 0; i < tier1.length; i++) {
    const st = tier1[i];
    const layer = classifyHatchLayer(st.points, regions, width, height, false);
    const isCloth = layer === 'clothing';
    const w = (isCloth ? 0.36 : 0.35) + st.avgDarkness * 0.16;
    const op = clamp(0.24 + st.avgDarkness * 0.36, 0.22, 0.52);
    pushStroke(ctx, layer, st.points, w, op, 0.90);
  }

  const tier2 = generateParallelHatchStrokes({
    darkness: targetDarkness,
    mask: regions.foreground,
    catchlights: regions.catchlights,
    excludeMask: imageHairMap,
    width,
    height,
    angleDeg: primaryAngleDeg,
    spacingPx: scaledSpacing,
    phaseOffset: 0.5,
    threshold: clamp(0.35 / Math.pow(density, 0.4), 0.21, 0.48),
    stepPx: 1.85,
    minStrokeLenPx: 5.0,
    maxStrokeLenPx: 22 * scaleFactor,
    warpAmp: 1.45 * scaleFactor,
    rng,
  });
  for (let i = 0; i < tier2.length; i++) {
    const st = tier2[i];
    const layer = classifyHatchLayer(st.points, regions, width, height, false);
    const w = 0.40 + st.avgDarkness * 0.18;
    const op = clamp(0.36 + st.avgDarkness * 0.40, 0.34, 0.68);
    pushStroke(ctx, layer, st.points, w, op, 0.88);
  }
  hooks.onStrokesBatch?.(ctx.strokes.slice(), 'Shading midtones', 0.54);
  await yieldMainThread();
  if (hooks.shouldCancel?.()) return null;

  // STAGE B: Tier 3 & Tier 4 Deep Shading & Acute Cross-Hatching
  for (const phase of [0.25, 0.75]) {
    const tier3 = generateParallelHatchStrokes({
      darkness: targetDarkness,
      mask: regions.foreground,
      catchlights: regions.catchlights,
      excludeMask: imageHairMap,
      width,
      height,
      angleDeg: primaryAngleDeg,
      spacingPx: scaledSpacing,
      phaseOffset: phase,
      threshold: clamp((phase === 0.25 ? 0.50 : 0.64) / Math.pow(density, 0.38), 0.34, 0.76),
      stepPx: 1.75,
      minStrokeLenPx: 4.0,
      maxStrokeLenPx: 17 * scaleFactor,
      warpAmp: 1.35 * scaleFactor,
      rng,
    });
    for (let i = 0; i < tier3.length; i++) {
      const st = tier3[i];
      const layer = classifyHatchLayer(st.points, regions, width, height, false);
      const w = 0.46 + st.avgDarkness * 0.22;
      const op = clamp(0.50 + st.avgDarkness * 0.44, 0.48, 0.88);
      pushStroke(ctx, layer, st.points, w, op, 0.86);
    }
  }

  if (config.crossHatching) {
    const acuteOffset = clamp(config.crossHatchAngle, 16, 46);
    const crossAngleDeg = primaryAngleDeg + acuteOffset;
    const tier4 = generateParallelHatchStrokes({
      darkness: targetDarkness,
      mask: regions.foreground,
      catchlights: regions.catchlights,
      excludeMask: imageHairMap,
      width,
      height,
      angleDeg: crossAngleDeg,
      spacingPx: scaledSpacing * 0.78,
      phaseOffset: 0.25,
      threshold: clamp(0.46 / Math.pow(density, 0.42), 0.28, 0.64),
      stepPx: 1.85,
      minStrokeLenPx: 4.2,
      maxStrokeLenPx: 16 * scaleFactor,
      warpAmp: 1.15 * scaleFactor,
      rng,
    });
    for (let i = 0; i < tier4.length; i++) {
      const st = tier4[i];
      const w = 0.40 + st.avgDarkness * 0.20;
      const op = clamp(0.36 + st.avgDarkness * 0.42, 0.32, 0.74);
      pushStroke(ctx, 'cross-hatching', st.points, w, op, 0.88);
    }
  }
  hooks.onStrokesBatch?.(ctx.strokes.slice(), 'Deepening shadows', 0.70);
  await yieldMainThread();
  if (hooks.shouldCancel?.()) return null;

  // STAGE C: Hair, Eyebrows & Jet-Black Pupil Core Ink
  const hairDensity = clamp(config.hairDetail * density, 0.5, 2.2);
  renderFlowStrokes(ctx, {
    layer: 'hair',
    field: etf,
    darkness: targetDarkness,
    mask: imageHairMap,
    minDarkness: clamp(0.24 / Math.pow(hairDensity, 0.35), 0.14, 0.36),
    minRegion: 0.18,
    stepSize: 1.65,
    maxSteps: 28,
    minSpacing: clamp((0.88 * scaleFactor) / Math.pow(hairDensity, 0.55), 0.65, 1.8),
    maxSpacing: clamp((2.9 * scaleFactor) / Math.pow(hairDensity, 0.5), 1.8, 5.0),
    baseWidth: 0.72,
    baseOpacity: 0.88,
    organicJitter: 0.022,
    taper: 0.96,
    seedStep: Math.max(2, q.gridStep - 1),
    maxSeeds: Math.round(q.maxSeeds * 1.35 * Math.min(1.4, hairDensity)),
  });

  const deepHairMask = new Float32Array(width * height);
  for (let i = 0; i < deepHairMask.length; i++) {
    const d = targetDarkness[i];
    deepHairMask[i] =
      d > 0.46 ? clamp((d - 0.42) * 2.6, 0, 1) * Math.max(imageHairMap[i], regions.eyebrows[i]) : 0;
  }
  renderFlowStrokes(ctx, {
    layer: 'hair',
    field: etf,
    darkness: targetDarkness,
    mask: deepHairMask,
    minDarkness: 0.46,
    minRegion: 0.16,
    stepSize: 1.5,
    maxSteps: 22,
    minSpacing: clamp((0.76 * scaleFactor) / Math.pow(hairDensity, 0.5), 0.58, 1.5),
    maxSpacing: clamp((2.1 * scaleFactor) / Math.pow(hairDensity, 0.45), 1.3, 3.6),
    baseWidth: 0.82,
    baseOpacity: 0.94,
    angleOffsetDeg: 9,
    organicJitter: 0.024,
    taper: 0.95,
    seedStep: Math.max(2, q.gridStep - 1),
    maxSeeds: Math.round(q.maxSeeds * 1.15 * Math.min(1.35, hairDensity)),
  });

  const coreDarkMask = new Float32Array(width * height);
  for (let i = 0; i < coreDarkMask.length; i++) {
    const d = targetDarkness[i];
    const featureBoost = regions.eyes[i] * 0.14 + regions.eyebrows[i] * 0.08 + regions.nose[i] * 0.06;
    const effDark = d + featureBoost;
    coreDarkMask[i] =
      effDark > 0.56 ? clamp((effDark - 0.52) * 3.0, 0, 1) * regions.foreground[i] : 0;
  }
  renderFlowStrokes(ctx, {
    layer: 'eyes',
    field: etf,
    darkness: targetDarkness,
    mask: coreDarkMask,
    minDarkness: 0.48,
    minRegion: 0.16,
    stepSize: 1.35,
    maxSteps: 14,
    minSpacing: clamp(0.72 * scaleFactor, 0.55, 1.4),
    maxSpacing: clamp(1.85 * scaleFactor, 1.2, 3.0),
    baseWidth: 0.86,
    baseOpacity: 0.96,
    angleOffsetDeg: -11,
    organicJitter: 0.02,
    taper: 0.90,
    seedStep: Math.max(2, q.gridStep - 1),
    maxSeeds: Math.round(q.maxSeeds * 0.95),
  });
  hooks.onStrokesBatch?.(ctx.strokes.slice(), 'Inking hair & eyes', 0.86);
  await yieldMainThread();
  if (hooks.shouldCancel?.()) return null;

  // STAGE D: Closed-Loop Tonal Feedback & Fine Accents
  const fbBefore = computeTonalFeedback(
    ctx.strokes,
    targetDarkness,
    regions.foreground,
    width,
    height
  );

  if (config.stippling) {
    const deficitField = new Float32Array(width * height);
    for (let i = 0; i < deficitField.length; i++) {
      const err = fbBefore.residualError[i];
      deficitField[i] =
        err > 0.22 && targetDarkness[i] > 0.34
          ? clamp((err - 0.16) * 2.0, 0, 1) * (1 - regions.catchlights[i])
          : 0;
    }

    const fineAccents = generateParallelHatchStrokes({
      darkness: deficitField,
      mask: regions.foreground,
      catchlights: regions.catchlights,
      width,
      height,
      angleDeg: primaryAngleDeg - 14,
      spacingPx: scaledSpacing * 0.72,
      phaseOffset: 0.5,
      threshold: 0.26,
      stepPx: 1.7,
      minStrokeLenPx: 3.8,
      maxStrokeLenPx: 14 * scaleFactor,
      warpAmp: 1.0 * scaleFactor,
      rng,
    });

    for (let i = 0; i < fineAccents.length; i++) {
      const st = fineAccents[i];
      pushStroke(
        ctx,
        'fine-details',
        st.points,
        0.36 + st.avgDarkness * 0.16,
        clamp(0.32 + st.avgDarkness * 0.34, 0.28, 0.62),
        0.92
      );
    }
  }

  const fbAfter = computeTonalFeedback(
    ctx.strokes,
    targetDarkness,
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
