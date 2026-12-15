import { sampleAxialField } from './analysis';
import { clamp, sampleField } from './image-ops';
import type { SeededRandom } from './prng';
import type { OrientationField, Vec2 } from './types';

/**
 * Spatial occupancy grid preventing excessive overlapping ink strokes while
 * allowing denser spacing in dark shadows and wider breathing room in midtones.
 */
export class OccupancyGrid {
  readonly width: number;
  readonly height: number;
  readonly cellSize: number;
  readonly cols: number;
  readonly rows: number;
  readonly density: Float32Array;

  constructor(width: number, height: number, cellSize = 2) {
    this.width = width;
    this.height = height;
    this.cellSize = cellSize;
    this.cols = Math.ceil(width / cellSize);
    this.rows = Math.ceil(height / cellSize);
    this.density = new Float32Array(this.cols * this.rows);
  }

  sample(x: number, y: number): number {
    const cx = clamp(Math.floor(x / this.cellSize), 0, this.cols - 1);
    const cy = clamp(Math.floor(y / this.cellSize), 0, this.rows - 1);
    return this.density[cy * this.cols + cx];
  }

  isBlocked(x: number, y: number, radiusPx: number, maxDensity = 0.85): boolean {
    const rCells = Math.max(0, Math.ceil(radiusPx / this.cellSize));
    const cx = Math.floor(x / this.cellSize);
    const cy = Math.floor(y / this.cellSize);
    const r2 = radiusPx * radiusPx;

    for (let dy = -rCells; dy <= rCells; dy++) {
      const ny = cy + dy;
      if (ny < 0 || ny >= this.rows) continue;
      for (let dx = -rCells; dx <= rCells; dx++) {
        const nx = cx + dx;
        if (nx < 0 || nx >= this.cols) continue;
        if (dx * dx * this.cellSize * this.cellSize + dy * dy * this.cellSize * this.cellSize <= r2) {
          if (this.density[ny * this.cols + nx] >= maxDensity) {
            return true;
          }
        }
      }
    }
    return false;
  }

  markStroke(points: Vec2[], weight = 1.0): void {
    for (let i = 0; i < points.length; i++) {
      const cx = clamp(Math.floor(points[i].x / this.cellSize), 0, this.cols - 1);
      const cy = clamp(Math.floor(points[i].y / this.cellSize), 0, this.rows - 1);
      this.density[cy * this.cols + cx] += weight;
    }
  }
}

export type StreamlineOptions = {
  field: OrientationField;
  darknessField: Float32Array;
  regionMask: Float32Array;
  catchlights: Float32Array;
  occupancy: OccupancyGrid;
  startX: number;
  startY: number;
  stepSize: number;
  maxSteps: number;
  minDarkness: number;
  minRegionWeight: number;
  angleOffsetRad?: number;
  minSpacingPx: number;
  maxSpacingPx: number;
  organicJitter: number;
  rng: SeededRandom;
};

/**
 * Second-order Runge-Kutta (RK2) bidirectional streamline integrator along an
 * axial orientation field. Respects tonal bounds, region masks, eye catchlights,
 * curvature limits, and adaptive spacing occupancy.
 */
export function traceStreamlineRK2(opts: StreamlineOptions): Vec2[] {
  const {
    field,
    darknessField,
    regionMask,
    catchlights,
    occupancy,
    startX,
    startY,
    stepSize,
    maxSteps,
    minDarkness,
    minRegionWeight,
    angleOffsetRad = 0,
    minSpacingPx,
    maxSpacingPx,
    organicJitter,
    rng,
  } = opts;

  const { width, height } = field;
  const initDir = sampleAxialField(field, startX, startY, undefined, undefined, angleOffsetRad);

  const integrateDir = (sign: 1 | -1): Vec2[] => {
    const pts: Vec2[] = [];
    let x = startX;
    let y = startY;
    let prevDx = initDir.dx * sign;
    let prevDy = initDir.dy * sign;
    const halfSteps = Math.max(2, Math.floor(maxSteps * 0.5));

    for (let s = 0; s < halfSteps; s++) {
      // RK2 midpoint evaluation
      const k1 = sampleAxialField(field, x, y, prevDx, prevDy, angleOffsetRad);
      const midX = x + k1.dx * stepSize * 0.5;
      const midY = y + k1.dy * stepSize * 0.5;
      if (midX < 2 || midX >= width - 2 || midY < 2 || midY >= height - 2) break;

      const k2 = sampleAxialField(field, midX, midY, k1.dx, k1.dy, angleOffsetRad);

      // Subtle bounded organic hand-drawn wobble perpendicular to stroke
      const jitterAngle = rng.signed() * organicJitter;
      const cosJ = Math.cos(jitterAngle);
      const sinJ = Math.sin(jitterAngle);
      const dx = k2.dx * cosJ - k2.dy * sinJ;
      const dy = k2.dx * sinJ + k2.dy * cosJ;

      // Curvature limit: stop if field twists sharply (> 55 deg per step)
      if (dx * prevDx + dy * prevDy < 0.55) break;

      const nx = x + dx * stepSize;
      const ny = y + dy * stepSize;
      if (nx < 2 || nx >= width - 2 || ny < 2 || ny >= height - 2) break;

      // Never draw across protected white eye catchlights
      if (sampleField(catchlights, width, height, nx, ny) > 0.25) break;

      const regionW = sampleField(regionMask, width, height, nx, ny);
      if (regionW < minRegionWeight) break;

      const dark = sampleField(darknessField, width, height, nx, ny);
      if (dark < minDarkness) break;

      // Adaptive spacing: tighter in deep shadow, wider in light midtones
      const targetSpacing = maxSpacingPx - clamp(dark, 0, 1) * (maxSpacingPx - minSpacingPx);
      if (s > 1 && occupancy.isBlocked(nx, ny, targetSpacing * 0.72, 0.95)) {
        break;
      }

      pts.push({ x: nx, y: ny });
      x = nx;
      y = ny;
      prevDx = dx;
      prevDy = dy;
    }

    return pts;
  };

  const back = integrateDir(-1).reverse();
  const fwd = integrateDir(1);
  return [...back, { x: startX, y: startY }, ...fwd];
}

/**
 * Trace clean vector ridge polylines directly from the multiscale XDoG response
 * using local maximum seeding + tangent-guided chain linking.
 * Produces crisp, unbroken facial contours without bitmap-tracing blobs.
 */
export function traceXDoGContours(
  xdog: Float32Array,
  etf: OrientationField,
  regionMask: Float32Array,
  catchlights: Float32Array,
  threshold: number,
  minLengthPts: number,
  maxLengthPts: number,
  stepSize = 1.6
): Vec2[][] {
  const { width, height } = etf;
  const visited = new Uint8Array(width * height);
  const candidates: Array<{ x: number; y: number; v: number }> = [];

  for (let y = 2; y < height - 2; y++) {
    const row = y * width;
    for (let x = 2; x < width - 2; x++) {
      const idx = row + x;
      const v = xdog[idx];
      if (v < threshold || regionMask[idx] < 0.2 || catchlights[idx] > 0.2) continue;

      // Simple directional non-maximum suppression perpendicular to tangent
      const nx = -etf.ty[idx];
      const ny = etf.tx[idx];
      const p1 = sampleField(xdog, width, height, x + nx, y + ny);
      const p2 = sampleField(xdog, width, height, x - nx, y - ny);
      if (v >= p1 * 0.96 && v >= p2 * 0.96) {
        candidates.push({ x, y, v });
      }
    }
  }

  // Start from strongest contours first so primary facial lines stay long and unbroken
  candidates.sort((a, b) => b.v - a.v);

  const markVisited = (px: number, py: number, radius = 1) => {
    const ix = Math.round(px);
    const iy = Math.round(py);
    for (let dy = -radius; dy <= radius; dy++) {
      const ny = iy + dy;
      if (ny < 0 || ny >= height) continue;
      for (let dx = -radius; dx <= radius; dx++) {
        const nx = ix + dx;
        if (nx < 0 || nx >= width) continue;
        visited[ny * width + nx] = 1;
      }
    }
  };

  const polylines: Vec2[][] = [];
  const followThreshold = threshold * 0.56;

  for (let c = 0; c < candidates.length; c++) {
    const seed = candidates[c];
    if (visited[seed.y * width + seed.x]) continue;

    const initDir = sampleAxialField(etf, seed.x, seed.y);

    const walk = (sign: 1 | -1): Vec2[] => {
      const pts: Vec2[] = [];
      let x = seed.x;
      let y = seed.y;
      let prevDx = initDir.dx * sign;
      let prevDy = initDir.dy * sign;
      const halfLimit = Math.floor(maxLengthPts * 0.5);

      for (let step = 0; step < halfLimit; step++) {
        const dir = sampleAxialField(etf, x, y, prevDx, prevDy);
        let bestX = x + dir.dx * stepSize;
        let bestY = y + dir.dy * stepSize;
        let bestScore = -1;

        // Probe slight fan (-24 deg, 0, +24 deg) to stay locked onto exact ridge crest
        const angles = [-0.42, -0.2, 0, 0.2, 0.42];
        for (let a = 0; a < angles.length; a++) {
          const ca = Math.cos(angles[a]);
          const sa = Math.sin(angles[a]);
          const rdx = dir.dx * ca - dir.dy * sa;
          const rdy = dir.dx * sa + dir.dy * ca;
          const px = x + rdx * stepSize;
          const py = y + rdy * stepSize;
          if (px < 2 || px >= width - 2 || py < 2 || py >= height - 2) continue;
          const val = sampleField(xdog, width, height, px, py);
          const alignBonus = 1 - Math.abs(angles[a]) * 0.25;
          const score = val * alignBonus;
          if (score > bestScore) {
            bestScore = score;
            bestX = px;
            bestY = py;
          }
        }

        if (bestScore < followThreshold) break;
        if (sampleField(catchlights, width, height, bestX, bestY) > 0.22) break;
        if (sampleField(regionMask, width, height, bestX, bestY) < 0.14) break;
        const ix = clamp(Math.round(bestX), 0, width - 1);
        const iy = clamp(Math.round(bestY), 0, height - 1);
        if (step > 1 && visited[iy * width + ix]) break;

        pts.push({ x: bestX, y: bestY });
        markVisited(bestX, bestY, 1);

        const ndx = bestX - x;
        const ndy = bestY - y;
        const nlen = Math.hypot(ndx, ndy) || 1;
        prevDx = ndx / nlen;
        prevDy = ndy / nlen;
        x = bestX;
        y = bestY;
      }

      return pts;
    };

    markVisited(seed.x, seed.y, 1);
    const back = walk(-1).reverse();
    const fwd = walk(1);
    const poly = [...back, { x: seed.x, y: seed.y }, ...fwd];
    if (poly.length >= minLengthPts) {
      polylines.push(poly);
    }
  }

  return polylines;
}
