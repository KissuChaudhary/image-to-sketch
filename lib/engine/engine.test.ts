import test from 'node:test';
import assert from 'node:assert/strict';
import { SeededRandom } from './prng';
import {
  fitCubicBezierPath,
  evalCubicBezier,
  bezierSegmentsToSvgD,
  buildTaperedRibbonSvgD,
} from './bezier';
import { computeEdgeTangentFlow, blendOrientationFields } from './analysis';
import { computeFacialSurfaceField } from './face-geometry';
import { boxFilter, guidedFilter } from './neural-perception';
import { extractStructuralContours, generateParallelHatchStrokes } from './sketch-engine';
import { generatePortraitVector, generatePortraitVectorAsync } from './pipeline';
import type { BuildStreamSnapshot } from './pipeline';
import { DEFAULT_RENDER_CONFIG, LAYER_ORDER } from './types';
import type { RgbaImageBuffer } from './types';

/**
 * Create a realistic synthetic studio headshot RGBA buffer on a white background:
 * sculpted oval head with directional side lighting, dark hair crown, two eyes
 * with bright specular catchlights, eyebrows, nose shadow, lips, neck, and shoulders.
 */
function makeSyntheticPortrait(width = 160, height = 200): RgbaImageBuffer {
  const data = new Uint8ClampedArray(width * height * 4);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const nx = x / width;
      const ny = y / height;

      // Pure white studio backdrop
      let r = 248;
      let g = 248;
      let b = 248;

      // Shoulders / crew-neck shirt
      const shDx = (nx - 0.5) / 0.44;
      const shDy = (ny - 0.96) / 0.25;
      if (shDx * shDx + shDy * shDy < 1) {
        const fold = Math.sin((nx - 0.5) * 28) * 14;
        const shade = 192 - (nx - 0.5) * 40 + fold;
        r = shade;
        g = shade;
        b = shade + 3;
      }

      // Neck cylinder with cast shadow under jaw
      if (ny > 0.58 && ny < 0.80 && Math.abs(nx - 0.5) < 0.12) {
        const sideShadow = (nx - 0.44) * 180;
        const castShadow = ny < 0.67 ? -42 : 0;
        r = Math.max(45, Math.min(235, 205 - sideShadow + castShadow));
        g = Math.max(35, Math.min(220, 170 - sideShadow + castShadow));
        b = Math.max(30, Math.min(205, 148 - sideShadow + castShadow));
      }

      // Head ellipsoid with Rembrandt-style lighting (bright left, shaded right)
      const hx = (nx - 0.5) / 0.23;
      const hy = (ny - 0.42) / 0.25;
      const hd = hx * hx + hy * hy;
      if (hd < 1) {
        const z = Math.sqrt(Math.max(0, 1 - hd));
        const light = Math.max(0.22, Math.min(1.0, z * 0.78 - hx * 0.38 - hy * 0.12 + 0.18));
        r = Math.round(238 * light);
        g = Math.round(196 * light);
        b = Math.round(168 * light);
      }

      // Dark textured hair crown
      const hairDx = (nx - 0.5) / 0.245;
      const hairDy = (ny - 0.28) / 0.15;
      if (hairDx * hairDx + hairDy * hairDy < 1 && ny < 0.34 + Math.sin(nx * 40) * 0.015) {
        const strand = Math.sin(nx * 95 + ny * 30) * 18;
        r = Math.max(18, Math.min(95, 42 + strand));
        g = Math.max(16, Math.min(85, 36 + strand));
        b = Math.max(16, Math.min(82, 34 + strand));
      }

      // Left and right eyebrows
      const inLeftBrow = Math.abs(nx - 0.41) < 0.055 && Math.abs(ny - 0.355) < 0.012;
      const inRightBrow = Math.abs(nx - 0.59) < 0.055 && Math.abs(ny - 0.355) < 0.012;
      if (inLeftBrow || inRightBrow) {
        r = 46;
        g = 38;
        b = 34;
      }

      // Left and right eyes + dark pupils + bright white specular catchlights
      const checkEye = (ex: number, ey: number) => {
        const dx = (nx - ex) / 0.042;
        const dy = (ny - ey) / 0.022;
        if (dx * dx + dy * dy < 1) {
          r = 225;
          g = 222;
          b = 220;
          const irisD = Math.hypot((nx - ex) / 0.02, (ny - ey) / 0.018);
          if (irisD < 1) {
            r = 40;
            g = 34;
            b = 30;
          }
          // Specular catchlight glint
          const glintD = Math.hypot((nx - (ex - 0.007)) / 0.007, (ny - (ey - 0.005)) / 0.006);
          if (glintD < 1) {
            r = 252;
            g = 252;
            b = 252;
          }
        }
      };
      checkEye(0.415, 0.395);
      checkEye(0.585, 0.395);

      // Subtle nose underside shadow & nostrils
      const noseD = Math.hypot((nx - 0.5) / 0.036, (ny - 0.495) / 0.016);
      if (noseD < 1) {
        r = Math.round(r * 0.62);
        g = Math.round(g * 0.58);
        b = Math.round(b * 0.56);
      }

      // Lips & parting line
      const lipDx = (nx - 0.5) / 0.075;
      const lipDy = (ny - 0.565) / 0.02;
      if (lipDx * lipDx + lipDy * lipDy < 1) {
        r = 165;
        g = 102;
        b = 98;
        if (Math.abs(ny - 0.565) < 0.005) {
          r = 68;
          g = 42;
          b = 42;
        }
      }

      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
  }

  return { width, height, data };
}

test('SeededRandom is strictly deterministic for identical seeds', () => {
  const a = new SeededRandom(12345);
  const b = new SeededRandom(12345);
  const c = new SeededRandom(54321);

  const seqA = Array.from({ length: 12 }, () => a.next());
  const seqB = Array.from({ length: 12 }, () => b.next());
  const seqC = Array.from({ length: 12 }, () => c.next());

  assert.deepEqual(seqA, seqB);
  assert.notDeepEqual(seqA, seqC);
});

test('Philip J. Schneider cubic Bezier fitter approximates smooth curves within tolerance', () => {
  const arcPts = Array.from({ length: 30 }, (_, i) => {
    const t = (i / 29) * Math.PI * 0.75;
    return { x: 50 + Math.cos(t) * 40, y: 50 + Math.sin(t) * 40 };
  });

  const segments = fitCubicBezierPath(arcPts, 1.0);
  assert.ok(segments.length >= 1 && segments.length <= 6, `expected compact segments, got ${segments.length}`);

  // Start and end points match exactly
  assert.ok(Math.hypot(segments[0].p0.x - arcPts[0].x, segments[0].p0.y - arcPts[0].y) < 1e-4);
  const lastSeg = segments[segments.length - 1];
  const lastPt = arcPts[arcPts.length - 1];
  assert.ok(Math.hypot(lastSeg.p1.x - lastPt.x, lastSeg.p1.y - lastPt.y) < 1e-4);

  // Midpoint lies close to true circle radius 40
  const mid = evalCubicBezier(segments[0], 0.5);
  const midRadius = Math.hypot(mid.x - 50, mid.y - 50);
  assert.ok(Math.abs(midRadius - 40) < 1.5, `midpoint radius drift too large: ${midRadius}`);

  const d = bezierSegmentsToSvgD(segments, 2);
  assert.ok(d.startsWith('M') && d.includes(' C'));
});

test('ETF and 3D facial surface orientation fields output unit finite vectors', () => {
  const w = 48;
  const h = 64;
  const lum = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      lum[y * w + x] = Math.sin(x * 0.25 + y * 0.15) * 0.4 + 0.5;
    }
  }

  const etf = computeEdgeTangentFlow(lum, w, h, 1.8, 2);
  const surf = computeFacialSurfaceField(w, h, {
    headCenter: { x: 0.5, y: 0.42 },
    headRx: 0.22,
    headRy: 0.25,
    leftEye: { x: 0.41, y: 0.39 },
    rightEye: { x: 0.59, y: 0.39 },
    noseTip: { x: 0.5, y: 0.49 },
    mouthCenter: { x: 0.5, y: 0.56 },
    mouthWidth: 0.14,
    chin: { x: 0.5, y: 0.65 },
    autoDetected: true,
  });

  const dummyMask = new Float32Array(w * h).fill(0.5);
  const blended = blendOrientationFields(etf, surf, {
    width: w,
    height: h,
    foreground: dummyMask,
    skin: dummyMask,
    hair: new Float32Array(w * h),
    eyes: new Float32Array(w * h),
    catchlights: new Float32Array(w * h),
    eyebrows: new Float32Array(w * h),
    nose: new Float32Array(w * h),
    lips: new Float32Array(w * h),
    ears: new Float32Array(w * h),
    neck: new Float32Array(w * h),
    clothing: new Float32Array(w * h),
  });

  for (let i = 0; i < w * h; i += 7) {
    const lenE = Math.hypot(etf.tx[i], etf.ty[i]);
    const lenS = Math.hypot(surf.tx[i], surf.ty[i]);
    const lenB = Math.hypot(blended.tx[i], blended.ty[i]);
    assert.ok(Number.isFinite(lenE) && Math.abs(lenE - 1) < 1e-3);
    assert.ok(Number.isFinite(lenS) && Math.abs(lenS - 1) < 1e-3);
    assert.ok(Number.isFinite(lenB) && Math.abs(lenB - 1) < 1e-3);
  }
});

test('Full procedural SVG portrait pipeline generates genuine layered deterministic SVG with zero rasters', () => {
  const img = makeSyntheticPortrait(160, 200);
  const config = { ...DEFAULT_RENDER_CONFIG, quality: 'draft' as const, seed: 77 };

  const res1 = generatePortraitVector(img, config);
  const res2 = generatePortraitVector(img, config);

  // 100% deterministic reproducibility
  assert.equal(res1.svgString, res2.svgString);
  assert.equal(res1.quality.anchorCount, res2.quality.anchorCount);
  assert.equal(res1.quality.pathCount, res2.quality.pathCount);

  // Genuine SVG vector constraints
  assert.equal(res1.quality.zeroRasterEmbedded, true);
  assert.equal(res1.quality.validSvgPaths, true);
  assert.ok(!res1.svgString.includes('<image'), 'SVG must never embed raster <image> elements');
  assert.ok(res1.strokes.length > 80, `expected >80 strokes, got ${res1.strokes.length}`);
  assert.ok(res1.quality.anchorCount > 250, `expected >250 anchors, got ${res1.quality.anchorCount}`);
  assert.ok(res1.quality.pathCount >= 6, `expected >=6 semantic paths, got ${res1.quality.pathCount}`);

  // Semantic layer groups exist in SVG output
  const presentLayers = new Set(res1.strokes.map((s) => s.layer));
  assert.ok(presentLayers.has('hair') || presentLayers.has('primary-hatching'));
  for (const layer of presentLayers) {
    assert.ok(LAYER_ORDER.includes(layer));
    assert.ok(res1.svgString.includes(`<g id="${layer}"`), `missing SVG layer group ${layer}`);
  }

  // Pure pen-and-ink strokes only — zero flat polygon paint blobs in both tapered & centerline modes
  assert.ok(
    !res1.svgString.includes('fill-rule="evenodd"'),
    'expected pure pen strokes without filled paint blobs'
  );
  assert.ok(
    res1.strokes.every((s) => s.kind !== 'fill'),
    'expected 100% pure pen strokes with zero kind="fill" flat tonal blobs'
  );
  assert.ok(res1.svgString.includes(' Z"'), 'default tapered ribbon mode should emit closed ink ribbons');

  // Centerline stroke mode also exports clean open cubic Bezier paths
  const centerlineRes = generatePortraitVector(img, { ...config, penStyle: 'centerline' });
  assert.equal(centerlineRes.quality.zeroRasterEmbedded, true);
  assert.equal(centerlineRes.quality.validSvgPaths, true);
  assert.ok(centerlineRes.svgString.includes('stroke-linecap="round"'));

  // Baseline modes run cleanly
  for (const mode of ['xdog-only', 'fixed-hatching', 'tensor-hatching'] as const) {
    const baseRes = generatePortraitVector(img, { ...config, algorithmMode: mode });
    assert.equal(baseRes.quality.validSvgPaths, true);
    assert.ok(baseRes.strokes.length > 10, `baseline ${mode} produced too few strokes`);
  }
});

test('Guided Image Filter preserves sharp guidance step edges while smoothing flat plateaus', () => {
  const w = 32;
  const h = 32;
  const guide = new Float32Array(w * h);
  const noisyMask = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const isRight = x >= 16;
      guide[i] = isRight ? 0.9 : 0.1;
      // Coarse blurred mask transition across x = 13..18
      noisyMask[i] = x < 13 ? 0 : x > 18 ? 1 : (x - 13) / 5;
    }
  }

  const boxed = boxFilter(guide, w, h, 3);
  assert.ok(Math.abs(boxed[16 * w + 2] - 0.1) < 1e-5, 'boxFilter preserves constant plateau');

  const refined = guidedFilter(guide, noisyMask, w, h, 4, 1e-4);
  // Left of true step (x=15) should snap sharply low; right of true step (x=16) should snap sharply high!
  const leftEdgeVal = refined[16 * w + 15];
  const rightEdgeVal = refined[16 * w + 16];
  assert.ok(
    rightEdgeVal - leftEdgeVal > 0.65,
    `expected sharp guided step transition, got ${leftEdgeVal} -> ${rightEdgeVal}`
  );
});

test('buildTaperedRibbonSvgD produces compact drift-free closed ribbons with variable pointWidths', () => {
  const pts = Array.from({ length: 18 }, (_, i) => ({
    x: 10 + i * 4.5,
    y: 25 + Math.sin(i * 0.35) * 6,
  }));
  const widths = pts.map((_, i) => 0.35 + (i / 17) * 0.85);
  const d = buildTaperedRibbonSvgD(pts, 0.7, 0.9, 2.5, widths);
  assert.ok(d.startsWith('M') && d.endsWith(' Z'), `expected closed ribbon path, got ${d}`);
  assert.ok(d.includes('q'), 'expected compact relative quadratic spline segments');
});

test('extractStructuralContours traces crisp 1px NMS chains and parallel hatching preserves white highlights', () => {
  const w = 80;
  const h = 80;
  const lum = new Float32Array(w * h).fill(0.95);
  const fg = new Float32Array(w * h).fill(1);
  const catchlights = new Float32Array(w * h);

  // Dark circle on bright white paper
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const d = Math.hypot(x - 40, y - 40);
      if (d < 20) lum[y * w + x] = 0.25;
    }
  }

  const contours = extractStructuralContours(lum, fg, catchlights, w, h, {
    highThreshold: 0.22,
    lowThreshold: 0.1,
    minLengthPts: 4,
    maxLengthPts: 90,
  });
  assert.ok(contours.length >= 1, 'expected crisp structural contours around dark circle');

  // Darkness field: only inside the circle is dark (0.75); outside is pure white (0.05)
  const darkness = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) darkness[i] = 1 - lum[i];

  const hatches = generateParallelHatchStrokes({
    darkness,
    mask: fg,
    catchlights,
    width: w,
    height: h,
    angleDeg: -50,
    spacingPx: 4.5,
    phaseOffset: 0,
    threshold: 0.25,
    rng: new SeededRandom(99),
  });
  assert.ok(hatches.length >= 4, `expected parallel hatch strokes inside dark circle, got ${hatches.length}`);

  // Verify every hatch stroke point stays inside the dark region (pure white paper outside stays clean)
  for (const st of hatches) {
    for (const pt of st.points) {
      assert.ok(
        Math.hypot(pt.x - 40, pt.y - 40) < 24,
        `hatch stroke leaked onto pure white paper at (${pt.x}, ${pt.y})`
      );
    }
  }
});

test('generatePortraitVectorAsync streams live pathGroups batches and matches sync SVG byte-for-byte', async () => {
  const img = makeSyntheticPortrait(160, 200);
  const config = { ...DEFAULT_RENDER_CONFIG, quality: 'draft' as const, seed: 77 };

  const syncRes = generatePortraitVector(img, config);
  const snapshots: BuildStreamSnapshot[] = [];

  const asyncRes = await generatePortraitVectorAsync(img, config, {
    onStream: (snap) => snapshots.push(snap),
  });

  assert.ok(asyncRes, 'expected non-null async result');
  assert.equal(asyncRes.svgString, syncRes.svgString);
  assert.equal(asyncRes.quality.anchorCount, syncRes.quality.anchorCount);
  assert.equal(asyncRes.quality.pathCount, syncRes.quality.pathCount);
  assert.ok(snapshots.length >= 4, `expected progressive streaming updates, got ${snapshots.length}`);
  assert.ok(
    snapshots.some((s) => s.pathGroups.length > 0),
    'expected at least one streaming snapshot with real vector pathGroups for live cursor drawing'
  );
  // Stage fractions should be monotonically non-decreasing
  for (let i = 1; i < snapshots.length; i++) {
    assert.ok(
      snapshots[i].stageFraction >= snapshots[i - 1].stageFraction,
      `stageFraction regressed at index ${i}`
    );
  }
});

