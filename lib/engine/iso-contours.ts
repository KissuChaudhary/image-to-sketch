import { fitCubicBezierPath } from './bezier';
import { clamp } from './image-ops';
import type { CubicBezierSegment, Vec2 } from './types';

export type VectorToneShape = {
  id: string;
  outerRing: CubicBezierSegment[];
  holes: CubicBezierSegment[][];
  rawRing: Vec2[];
  opacity: number;
  anchorCount: number;
};

/**
 * Ramer-Douglas-Peucker polyline simplification keeping key sculptural corners
 * while removing pixel-staircase jitter before Chaikin & cubic Bezier fitting.
 */
function simplifyClosedRing(pts: Vec2[], epsilon: number): Vec2[] {
  if (pts.length <= 6) return pts;
  const epsSq = epsilon * epsilon;

  const perpDistSq = (p: Vec2, a: Vec2, b: Vec2): number => {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const lenSq = dx * dx + dy * dy;
    if (lenSq < 1e-8) {
      const ex = p.x - a.x;
      const ey = p.y - a.y;
      return ex * ex + ey * ey;
    }
    const t = clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq, 0, 1);
    const px = a.x + t * dx;
    const py = a.y + t * dy;
    const ex = p.x - px;
    const ey = p.y - py;
    return ex * ex + ey * ey;
  };

  const rdp = (arr: Vec2[], start: number, end: number, out: Vec2[]) => {
    let maxD = 0;
    let idx = start;
    for (let i = start + 1; i < end; i++) {
      const d = perpDistSq(arr[i], arr[start], arr[end]);
      if (d > maxD) {
        maxD = d;
        idx = i;
      }
    }
    if (maxD > epsSq && idx !== start && idx !== end) {
      rdp(arr, start, idx, out);
      rdp(arr, idx, end, out);
    } else {
      out.push(arr[start]);
    }
  };

  const mid = Math.floor(pts.length / 2);
  const out: Vec2[] = [];
  rdp(pts, 0, mid, out);
  rdp(pts, mid, pts.length - 1, out);
  return out;
}

/**
 * Two-pass Chaikin corner-cutting subdivision on a closed polygon so pixel-grid
 * Marching Squares rings become organic, silky hand-shaded graphite contours.
 */
function smoothClosedRing(pts: Vec2[], iterations = 2): Vec2[] {
  let cur = pts;
  for (let it = 0; it < iterations; it++) {
    const n = cur.length;
    if (n < 3) break;
    const next: Vec2[] = new Array(n * 2);
    for (let i = 0; i < n; i++) {
      const a = cur[i];
      const b = cur[(i + 1) % n];
      next[i * 2] = { x: a.x * 0.75 + b.x * 0.25, y: a.y * 0.75 + b.y * 0.25 };
      next[i * 2 + 1] = { x: a.x * 0.25 + b.x * 0.75, y: a.y * 0.25 + b.y * 0.75 };
    }
    cur = next;
  }
  return cur;
}

/**
 * Signed polygon area (Shoelace formula) — used to prune tiny dust speckles
 * and distinguish outer contours from inner highlight cutouts (holes).
 */
export function polygonArea(pts: Vec2[]): number {
  let area = 0;
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    area += a.x * b.y - b.x * a.y;
  }
  return area * 0.5;
}

/**
 * Extract smooth, closed Marching Squares iso-contour rings where `field >= threshold`,
 * stitch edges into continuous loops, prune sub-pixel noise, smooth with Chaikin,
 * and fit compact Philip J. Schneider cubic Bezier curves.
 *
 * Produces 100% pure resolution-independent vector `<path>` geometry (zero rasters)
 * that delivers lifelike soft graphite/ink tonal volume!
 */
export function extractIsoContourPaths(
  field: Float32Array,
  width: number,
  height: number,
  threshold: number,
  options?: {
    minAreaPx?: number;
    simplifyEpsilon?: number;
    bezierTolerance?: number;
    stride?: number;
  }
): Array<{ segments: CubicBezierSegment[]; rawRing: Vec2[]; area: number }> {
  const minArea = options?.minAreaPx ?? 10;
  const simplifyEps = options?.simplifyEpsilon ?? 1.1;
  const bezierTol = options?.bezierTolerance ?? 1.35;
  const stride = options?.stride ?? 1;

  const cols = Math.floor((width - 1) / stride);
  const rows = Math.floor((height - 1) / stride);
  if (cols < 2 || rows < 2) return [];

  // Quantized edge vertex key to stitch adjacent cell segments cleanly in O(N)
  const keyOf = (x: number, y: number): string =>
    `${Math.round(x * 8)},${Math.round(y * 8)}`;

  type Edge = { a: Vec2; b: Vec2; ak: string; bk: string; used: boolean };
  const edges: Edge[] = [];
  const adj = new Map<string, number[]>();

  const addSeg = (ax: number, ay: number, bx: number, by: number) => {
    if (Math.hypot(bx - ax, by - ay) < 1e-4) return;
    const ak = keyOf(ax, ay);
    const bk = keyOf(bx, by);
    if (ak === bk) return;
    const idx = edges.length;
    edges.push({ a: { x: ax, y: ay }, b: { x: bx, y: by }, ak, bk, used: false });
    let listA = adj.get(ak);
    if (!listA) {
      listA = [];
      adj.set(ak, listA);
    }
    listA.push(idx);
    let listB = adj.get(bk);
    if (!listB) {
      listB = [];
      adj.set(bk, listB);
    }
    listB.push(idx);
  };

  const interp = (v0: number, v1: number): number => {
    const d = v1 - v0;
    if (Math.abs(d) < 1e-6) return 0.5;
    return clamp((threshold - v0) / d, 0.02, 0.98);
  };

  // Sample helper with 1-cell zero padding outside image boundary so contours close cleanly
  const samplePadded = (gx: number, gy: number): number => {
    if (gx <= 0 || gy <= 0 || gx >= cols || gy >= rows) return 0;
    const px = Math.min(width - 1, gx * stride);
    const py = Math.min(height - 1, gy * stride);
    return field[py * width + px];
  };

  // Standard Marching Squares 16-case lookup with oriented CCW winding
  for (let gy = 0; gy < rows; gy++) {
    const y0 = gy * stride;
    const y1 = y0 + stride;
    for (let gx = 0; gx < cols; gx++) {
      const x0 = gx * stride;
      const x1 = x0 + stride;

      const tl = samplePadded(gx, gy);
      const tr = samplePadded(gx + 1, gy);
      const br = samplePadded(gx + 1, gy + 1);
      const bl = samplePadded(gx, gy + 1);

      let mask = 0;
      if (tl >= threshold) mask |= 8;
      if (tr >= threshold) mask |= 4;
      if (br >= threshold) mask |= 2;
      if (bl >= threshold) mask |= 1;

      if (mask === 0 || mask === 15) continue;

      // Edge midpoint coordinates:
      // top (T), right (R), bottom (B), left (L)
      const tx = x0 + interp(tl, tr) * stride;
      const ty = y0;
      const rx = x1;
      const ry = y0 + interp(tr, br) * stride;
      const bx = x0 + interp(bl, br) * stride;
      const by = y1;
      const lx = x0;
      const ly = y0 + interp(tl, bl) * stride;

      switch (mask) {
        case 1:
          addSeg(lx, ly, bx, by);
          break;
        case 2:
          addSeg(bx, by, rx, ry);
          break;
        case 3:
          addSeg(lx, ly, rx, ry);
          break;
        case 4:
          addSeg(rx, ry, tx, ty);
          break;
        case 5: {
          const avg = (tl + tr + br + bl) * 0.25;
          if (avg >= threshold) {
            addSeg(lx, ly, tx, ty);
            addSeg(rx, ry, bx, by);
          } else {
            addSeg(lx, ly, bx, by);
            addSeg(rx, ry, tx, ty);
          }
          break;
        }
        case 6:
          addSeg(bx, by, tx, ty);
          break;
        case 7:
          addSeg(lx, ly, tx, ty);
          break;
        case 8:
          addSeg(tx, ty, lx, ly);
          break;
        case 9:
          addSeg(tx, ty, bx, by);
          break;
        case 10: {
          const avg = (tl + tr + br + bl) * 0.25;
          if (avg >= threshold) {
            addSeg(tx, ty, rx, ry);
            addSeg(bx, by, lx, ly);
          } else {
            addSeg(tx, ty, lx, ly);
            addSeg(bx, by, rx, ry);
          }
          break;
        }
        case 11:
          addSeg(tx, ty, rx, ry);
          break;
        case 12:
          addSeg(rx, ry, lx, ly);
          break;
        case 13:
          addSeg(rx, ry, bx, by);
          break;
        case 14:
          addSeg(bx, by, lx, ly);
          break;
      }
    }
  }

  // Stitch edge segments into closed contour rings
  const rings: Array<{ segments: CubicBezierSegment[]; rawRing: Vec2[]; area: number }> = [];

  for (let i = 0; i < edges.length; i++) {
    if (edges[i].used) continue;
    edges[i].used = true;

    const ring: Vec2[] = [edges[i].a, edges[i].b];
    const startKey = edges[i].ak;
    let curKey = edges[i].bk;

    let guard = 0;
    while (curKey !== startKey && guard < 20000) {
      guard++;
      const list = adj.get(curKey);
      if (!list) break;
      let nextIdx = -1;
      for (let k = 0; k < list.length; k++) {
        if (!edges[list[k]].used) {
          nextIdx = list[k];
          break;
        }
      }
      if (nextIdx < 0) break;
      const e = edges[nextIdx];
      e.used = true;
      if (e.ak === curKey) {
        ring.push(e.b);
        curKey = e.bk;
      } else {
        ring.push(e.a);
        curKey = e.ak;
      }
    }

    if (ring.length < 4) continue;
    const area = Math.abs(polygonArea(ring));
    if (area < minArea) continue;

    // Simplify staircase then Chaikin-smooth into soft organic pencil/graphite contour
    const simplified = simplifyClosedRing(ring, simplifyEps);
    if (simplified.length < 3) continue;
    const smoothed = smoothClosedRing(simplified, 2);
    const closedPts = [...smoothed, smoothed[0]];
    const segments = fitCubicBezierPath(closedPts, bezierTol);
    if (segments.length >= 2) {
      rings.push({ segments, rawRing: smoothed, area });
    }
  }

  return rings;
}
