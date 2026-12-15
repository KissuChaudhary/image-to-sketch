import { bezierSegmentsToSvgD, buildTaperedRibbonSvgD } from './bezier';
import { LAYER_LABELS, LAYER_ORDER } from './types';
import type { LayerId, PathGroup, RenderConfig, VectorStroke } from './types';

export function countStrokeAnchors(stroke: VectorStroke): number {
  if (stroke.kind === 'fill' && stroke.compoundRings && stroke.compoundRings.length > 0) {
    let total = 0;
    for (const ring of stroke.compoundRings) {
      total += ring.length;
    }
    return total;
  }
  return stroke.segments.length + 1;
}

/**
 * Group individual Bezier strokes into coherent semantic PathGroups (~55-90 compound paths
 * matching studio reference topology and powering the 8-Act progressive Arrow replay).
 *
 * Preserves per-stratum ink weight and opacity (via `stratumKey`) so delicate halftone lines
 * are never averaged together with heavy core accents, while closed tonal fill layers
 * (`kind === 'fill'`) each keep their own dedicated even-odd PathGroup.
 */
export function buildSemanticPathGroups(strokes: VectorStroke[]): PathGroup[] {
  const byLayer = new Map<LayerId, VectorStroke[]>();
  for (const layer of LAYER_ORDER) {
    byLayer.set(layer, []);
  }
  for (const s of strokes) {
    const bucket = byLayer.get(s.layer);
    if (bucket) bucket.push(s);
  }

  const groups: PathGroup[] = [];
  let pathIdx = 0;

  for (const layer of LAYER_ORDER) {
    const list = byLayer.get(layer) ?? [];
    if (list.length === 0) continue;

    // Compact studio path budget (~90-210 paths total across all 12 layers, preserving stratum opacity)
    const maxStrokesPerStratumPath =
      layer === 'hair'
        ? 680
        : layer === 'primary-hatching' || layer === 'cross-hatching'
          ? 560
          : layer === 'eyebrows' || layer === 'clothing'
            ? 260
            : 96;

    let openBatch: VectorStroke[] = [];
    let currentStratum: string | undefined = undefined;

    const flushOpenBatch = () => {
      if (openBatch.length === 0) return;
      for (let i = 0; i < openBatch.length; i += maxStrokesPerStratumPath) {
        const slice = openBatch.slice(i, i + maxStrokesPerStratumPath);
        let anchorCount = 0;
        let avgWidth = 0;
        let avgOpacity = 0;
        for (const s of slice) {
          anchorCount += countStrokeAnchors(s);
          avgWidth += s.width;
          avgOpacity += s.opacity;
        }
        avgWidth /= slice.length;
        avgOpacity /= slice.length;

        groups.push({
          id: `path-${++pathIdx}-${layer}`,
          layer,
          label: LAYER_LABELS[layer],
          strokes: slice,
          anchorCount,
          width: avgWidth,
          opacity: avgOpacity,
        });
      }
      openBatch = [];
      currentStratum = undefined;
    };

    for (const s of list) {
      if (s.kind === 'fill') {
        flushOpenBatch();
        groups.push({
          id: `path-${++pathIdx}-${layer}-tone`,
          layer,
          label: LAYER_LABELS[layer],
          strokes: [s],
          anchorCount: countStrokeAnchors(s),
          width: s.width,
          opacity: s.opacity,
        });
      } else {
        const key = s.stratumKey ?? 'default';
        if (currentStratum !== undefined && currentStratum !== key) {
          flushOpenBatch();
        }
        currentStratum = key;
        openBatch.push(s);
      }
    }
    flushOpenBatch();
  }

  return groups;
}

/**
 * Serialize vector portrait into 100% genuine, editable, standards-compliant SVG
 * with semantic <g id="..."> layer groups (Section 7 of the specification),
 * zero embedded raster images, and zero external dependencies.
 */
export function serializePortraitSvg(
  pathGroups: PathGroup[],
  analysisWidth: number,
  analysisHeight: number,
  viewBoxWidth: number,
  viewBoxHeight: number,
  config: RenderConfig,
  visibleLayers?: Set<LayerId>
): {
  svgString: string;
  anchorCount: number;
  pathCount: number;
  strokeCount: number;
  svgBytes: number;
} {
  const scaleFactor = viewBoxWidth / analysisWidth;
  const fmt = (n: number) => (Math.round(n * 100) / 100).toString();

  const byLayer = new Map<LayerId, PathGroup[]>();
  for (const layer of LAYER_ORDER) {
    byLayer.set(layer, []);
  }
  for (const g of pathGroups) {
    if (visibleLayers && !visibleLayers.has(g.layer)) continue;
    byLayer.get(g.layer)?.push(g);
  }

  const lines: string[] = [];
  lines.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${viewBoxWidth} ${viewBoxHeight}" width="${viewBoxWidth}" height="${viewBoxHeight}" role="img" aria-label="Procedural Pen-and-Ink Portrait">`
  );
  lines.push(`  <title>Plume Procedural Pen Portrait</title>`);

  if (config.background === 'white') {
    lines.push(`  <rect width="${viewBoxWidth}" height="${viewBoxHeight}" fill="#FFFFFF"/>`);
  } else if (config.background === 'paper') {
    lines.push(`  <rect width="${viewBoxWidth}" height="${viewBoxHeight}" fill="#FBF9F4"/>`);
  }

  let totalAnchors = 0;
  let totalPaths = 0;
  let totalStrokes = 0;

  for (const layer of LAYER_ORDER) {
    const groups = byLayer.get(layer) ?? [];
    if (groups.length === 0) continue;

    lines.push(`  <g id="${layer}" data-layer="${LAYER_LABELS[layer]}">`);

    for (const group of groups) {
      totalPaths++;
      totalAnchors += group.anchorCount;
      totalStrokes += group.strokes.length;

      const isFillGroup = group.strokes.length > 0 && group.strokes[0].kind === 'fill';

      if (isFillGroup) {
        const ringParts: string[] = [];
        for (const stroke of group.strokes) {
          const rings =
            stroke.compoundRings && stroke.compoundRings.length > 0
              ? stroke.compoundRings
              : [stroke.segments];
          for (const ring of rings) {
            const d = bezierSegmentsToSvgD(ring, scaleFactor);
            if (d) ringParts.push(`${d} Z`);
          }
        }
        if (ringParts.length > 0) {
          lines.push(
            `    <path id="${group.id}" d="${ringParts.join(' ')}" fill="${config.inkColor}" fill-opacity="${fmt(group.opacity)}" fill-rule="evenodd" stroke="none"/>`
          );
        }
      } else if (config.penStyle === 'tapered') {
        const ribbonParts: string[] = [];
        for (const stroke of group.strokes) {
          const d = buildTaperedRibbonSvgD(
            stroke.points,
            stroke.width,
            stroke.taper,
            scaleFactor,
            stroke.pointWidths
          );
          if (d) ribbonParts.push(d);
        }
        if (ribbonParts.length > 0) {
          lines.push(
            `    <path id="${group.id}" d="${ribbonParts.join(' ')}" fill="${config.inkColor}" fill-opacity="${fmt(group.opacity)}" stroke="none"/>`
          );
        }
      } else {
        const dParts: string[] = [];
        for (const stroke of group.strokes) {
          const d = bezierSegmentsToSvgD(stroke.segments, scaleFactor);
          if (d) dParts.push(d);
        }
        if (dParts.length > 0) {
          const sw = Math.max(0.26, group.width * scaleFactor * 0.72);
          lines.push(
            `    <path id="${group.id}" d="${dParts.join(' ')}" fill="none" stroke="${config.inkColor}" stroke-width="${fmt(sw)}" stroke-opacity="${fmt(group.opacity)}" stroke-linecap="round" stroke-linejoin="round"/>`
          );
        }
      }
    }

    lines.push(`  </g>`);
  }

  lines.push(`</svg>`);

  const svgString = lines.join('\n');
  const svgBytes = new TextEncoder().encode(svgString).length;

  return {
    svgString,
    anchorCount: totalAnchors,
    pathCount: totalPaths,
    strokeCount: totalStrokes,
    svgBytes,
  };
}
