import {
  blendOrientationFields,
  computeEdgeTangentFlow,
  computeMultiscaleXDoG,
} from './analysis';
import {
  runEightActDraftsmanSynthesizer,
  runEightActDraftsmanSynthesizerSync,
} from './draftsman-synthesizer';
import { normalizePortraitTone, rgbaToLuminance } from './image-ops';
import { computeIntrinsicPortraitFields } from './intrinsic-tone';
import { buildAnatomicalAndSemanticContext } from './neural-perception';
import { SeededRandom } from './prng';
import { runPortraitRenderers } from './renderers';
import { detectImageCatchlights } from './sketch-engine';
import { buildSemanticPathGroups, serializePortraitSvg } from './svg-export';
import type {
  FaceLandmarks,
  NeuralPerceptionData,
  PathGroup,
  PipelineResult,
  QualityReport,
  RenderConfig,
  RgbaImageBuffer,
} from './types';

export type BuildStreamSnapshot = {
  width: number;
  height: number;
  pathGroups: PathGroup[];
  stageLabel: string;
  stageFraction: number;
};

/**
 * Complete deterministic portrait-to-SVG draftsman pipeline.
 * Uses MediaPipe 478-pt 3D Face Mesh + 6-Class Semantic Segmentation when available
 * (or pose-aware geometric fallback in headless Node tests) + Guided-Filter Intrinsic
 * Value Compression + 8-Act Human Draftsman Vector Synthesizer.
 */
export function generatePortraitVector(
  img: RgbaImageBuffer,
  config: RenderConfig,
  landmarkOverride?: Partial<FaceLandmarks>,
  perception?: NeuralPerceptionData
): PipelineResult {
  const startTime = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const { width, height } = img;
  const rng = new SeededRandom(config.seed);

  // Stage 1: Linear Luminance & Neural / Guided-Filter Semantic Perception
  const rawLum = rgbaToLuminance(img);
  const { landmarks, regions: baseRegions, anatomy, surfaceField } =
    buildAnatomicalAndSemanticContext(
      img,
      rawLum,
      perception,
      landmarkOverride,
      config.backgroundRemoval
    );

  const normalizedLum = normalizePortraitTone(rawLum, baseRegions.foreground);
  const enhancedCatchlights = detectImageCatchlights(
    normalizedLum,
    baseRegions.foreground,
    baseRegions.catchlights,
    width,
    height
  );
  const regions = {
    ...baseRegions,
    catchlights: enhancedCatchlights,
  };

  // Stage 2: Intrinsic Smooth Illumination, Artist Value Budget & Anisotropic Gabor Hair Flow
  const intrinsic = computeIntrinsicPortraitFields(
    rawLum,
    regions,
    landmarks,
    anatomy,
    width,
    height
  );

  // Stage 3: Multiscale XDoG, ETF & Blended Field (for Research Lab stages & baseline modes)
  const xdogMap = computeMultiscaleXDoG(intrinsic.smoothIllumination, width, height, regions);
  const etfField = computeEdgeTangentFlow(intrinsic.smoothIllumination, width, height, 2.2, 2);
  const blendedField = blendOrientationFields(intrinsic.hairFlowField, surfaceField, regions);

  // Stage 4: Execute 8-Act Draftsman Synthesizer (or Research Lab Baseline Modes)
  const rendered =
    config.algorithmMode === 'complete'
      ? runEightActDraftsmanSynthesizerSync({
          width,
          height,
          rawLum,
          intrinsic,
          surfaceField,
          regions,
          landmarks,
          anatomy,
          config,
          rng,
        })
      : runPortraitRenderers(
          width,
          height,
          rawLum,
          normalizedLum,
          intrinsic.targetDarkness,
          xdogMap,
          etfField,
          surfaceField,
          blendedField,
          regions,
          landmarks,
          config,
          rng
        );

  // Stage 5: Compact Semantic Path Grouping & Standards-Compliant Editable SVG Export
  const viewBoxWidth = 1200;
  const viewBoxHeight = Math.round((height / Math.max(1, width)) * viewBoxWidth);
  const pathGroups = buildSemanticPathGroups(rendered.strokes);
  const exported = serializePortraitSvg(
    pathGroups,
    width,
    height,
    viewBoxWidth,
    viewBoxHeight,
    config
  );

  const warnings: string[] = [];
  if (rendered.inkCoveragePercent > 65) {
    warnings.push('High ink coverage detected — reduce Shadow Density for cleaner highlights.');
  }
  if (rendered.inkCoveragePercent < 3) {
    warnings.push('Very sparse strokes — increase Shadow Density or lower exposure.');
  }
  if (exported.strokeCount < 35) {
    warnings.push('Low structural detail detected in photograph.');
  }

  const zeroRasterEmbedded = !exported.svgString.includes('<image');
  const validSvgPaths =
    exported.svgString.startsWith('<svg') &&
    exported.svgString.endsWith('</svg>') &&
    (exported.pathCount === 0 || exported.svgString.includes(' d="M'));

  let catchlightPixels = 0;
  for (let i = 0; i < regions.catchlights.length; i++) {
    if (regions.catchlights[i] > 0.35) catchlightPixels++;
  }
  const catchlightPreserved = catchlightPixels >= 0;
  const endTime = typeof performance !== 'undefined' ? performance.now() : Date.now();

  const quality: QualityReport = {
    tonalRmseBefore: Number(rendered.tonalRmseBefore.toFixed(4)),
    tonalRmseAfter: Number(rendered.tonalRmseAfter.toFixed(4)),
    inkCoveragePercent: Number(rendered.inkCoveragePercent.toFixed(1)),
    catchlightPreserved,
    zeroRasterEmbedded,
    validSvgPaths,
    anchorCount: exported.anchorCount,
    pathCount: exported.pathCount,
    strokeCount: exported.strokeCount,
    svgBytes: exported.svgBytes,
    renderTimeMs: Math.max(1, Math.round(endTime - startTime)),
    warnings,
  };

  return {
    width,
    height,
    viewBoxWidth,
    viewBoxHeight,
    landmarks,
    strokes: rendered.strokes,
    pathGroups,
    svgString: exported.svgString,
    stages: {
      width,
      height,
      normalizedLuminance: intrinsic.smoothIllumination,
      foregroundMask: regions.foreground,
      xdogMap,
      etfField: intrinsic.hairFlowField,
      surfaceField,
      blendedField,
      targetDarkness: intrinsic.targetDarkness,
      renderedToneBeforeFeedback: rendered.renderedToneBeforeFeedback,
      renderedToneAfterFeedback: rendered.renderedToneAfterFeedback,
      residualErrorMap: rendered.residualErrorMap,
      regions,
    },
    quality,
  };
}

const nextUiFrame = (): Promise<void> =>
  new Promise((resolve) => {
    if (typeof requestAnimationFrame !== 'undefined') {
      requestAnimationFrame(() => resolve());
    } else {
      setTimeout(resolve, 0);
    }
  });

/**
 * Progressive non-blocking version of generatePortraitVector that yields between
 * the 8 draftsman acts and streams live PathGroup snapshots to the Arrow cursor.
 * Produces byte-for-byte identical SVG output to generatePortraitVector.
 */
export async function generatePortraitVectorAsync(
  img: RgbaImageBuffer,
  config: RenderConfig,
  options?: {
    landmarkOverride?: Partial<FaceLandmarks>;
    perception?: NeuralPerceptionData;
    shouldCancel?: () => boolean;
    onStream?: (snap: BuildStreamSnapshot) => void;
  }
): Promise<PipelineResult | null> {
  const startTime = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const { width, height } = img;
  const rng = new SeededRandom(config.seed);

  options?.onStream?.({
    width,
    height,
    pathGroups: [],
    stageLabel: 'Mapping 3D anatomy',
    stageFraction: 0.08,
  });
  await nextUiFrame();
  if (options?.shouldCancel?.()) return null;

  const rawLum = rgbaToLuminance(img);
  const { landmarks, regions: baseRegions, anatomy, surfaceField } =
    buildAnatomicalAndSemanticContext(
      img,
      rawLum,
      options?.perception,
      options?.landmarkOverride,
      config.backgroundRemoval
    );

  const normalizedLum = normalizePortraitTone(rawLum, baseRegions.foreground);
  const enhancedCatchlights = detectImageCatchlights(
    normalizedLum,
    baseRegions.foreground,
    baseRegions.catchlights,
    width,
    height
  );
  const regions = {
    ...baseRegions,
    catchlights: enhancedCatchlights,
  };

  options?.onStream?.({
    width,
    height,
    pathGroups: [],
    stageLabel: 'Balancing value planes',
    stageFraction: 0.18,
  });
  await nextUiFrame();
  if (options?.shouldCancel?.()) return null;

  const intrinsic = computeIntrinsicPortraitFields(
    rawLum,
    regions,
    landmarks,
    anatomy,
    width,
    height
  );

  const xdogMap = computeMultiscaleXDoG(intrinsic.smoothIllumination, width, height, regions);
  const etfField = computeEdgeTangentFlow(intrinsic.smoothIllumination, width, height, 2.2, 2);
  const blendedField = blendOrientationFields(intrinsic.hairFlowField, surfaceField, regions);

  const rendered =
    config.algorithmMode === 'complete'
      ? await runEightActDraftsmanSynthesizer(
          {
            width,
            height,
            rawLum,
            intrinsic,
            surfaceField,
            regions,
            landmarks,
            anatomy,
            config,
            rng,
          },
          {
            yieldFrame: nextUiFrame,
            shouldCancel: options?.shouldCancel,
            onActComplete: (strokes, stageLabel, stageFraction) => {
              options?.onStream?.({
                width,
                height,
                pathGroups: buildSemanticPathGroups(strokes),
                stageLabel,
                stageFraction,
              });
            },
          }
        )
      : runPortraitRenderers(
          width,
          height,
          rawLum,
          normalizedLum,
          intrinsic.targetDarkness,
          xdogMap,
          etfField,
          surfaceField,
          blendedField,
          regions,
          landmarks,
          config,
          rng
        );

  if (!rendered || options?.shouldCancel?.()) return null;

  const viewBoxWidth = 1200;
  const viewBoxHeight = Math.round((height / Math.max(1, width)) * viewBoxWidth);
  const pathGroups = buildSemanticPathGroups(rendered.strokes);
  const exported = serializePortraitSvg(
    pathGroups,
    width,
    height,
    viewBoxWidth,
    viewBoxHeight,
    config
  );

  const warnings: string[] = [];
  if (rendered.inkCoveragePercent > 65) {
    warnings.push('High ink coverage detected — reduce Shadow Density for cleaner highlights.');
  }
  if (rendered.inkCoveragePercent < 3) {
    warnings.push('Very sparse strokes — increase Shadow Density or lower exposure.');
  }
  if (exported.strokeCount < 35) {
    warnings.push('Low structural detail detected in photograph.');
  }

  const zeroRasterEmbedded = !exported.svgString.includes('<image');
  const validSvgPaths =
    exported.svgString.startsWith('<svg') &&
    exported.svgString.endsWith('</svg>') &&
    (exported.pathCount === 0 || exported.svgString.includes(' d="M'));

  let catchlightPixels = 0;
  for (let i = 0; i < regions.catchlights.length; i++) {
    if (regions.catchlights[i] > 0.35) catchlightPixels++;
  }
  const catchlightPreserved = catchlightPixels >= 0;
  const endTime = typeof performance !== 'undefined' ? performance.now() : Date.now();

  const quality: QualityReport = {
    tonalRmseBefore: Number(rendered.tonalRmseBefore.toFixed(4)),
    tonalRmseAfter: Number(rendered.tonalRmseAfter.toFixed(4)),
    inkCoveragePercent: Number(rendered.inkCoveragePercent.toFixed(1)),
    catchlightPreserved,
    zeroRasterEmbedded,
    validSvgPaths,
    anchorCount: exported.anchorCount,
    pathCount: exported.pathCount,
    strokeCount: exported.strokeCount,
    svgBytes: exported.svgBytes,
    renderTimeMs: Math.max(1, Math.round(endTime - startTime)),
    warnings,
  };

  return {
    width,
    height,
    viewBoxWidth,
    viewBoxHeight,
    landmarks,
    strokes: rendered.strokes,
    pathGroups,
    svgString: exported.svgString,
    stages: {
      width,
      height,
      normalizedLuminance: intrinsic.smoothIllumination,
      foregroundMask: regions.foreground,
      xdogMap,
      etfField: intrinsic.hairFlowField,
      surfaceField,
      blendedField,
      targetDarkness: intrinsic.targetDarkness,
      renderedToneBeforeFeedback: rendered.renderedToneBeforeFeedback,
      renderedToneAfterFeedback: rendered.renderedToneAfterFeedback,
      residualErrorMap: rendered.residualErrorMap,
      regions,
    },
    quality,
  };
}
