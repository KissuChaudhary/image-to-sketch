import type { CubicBezierSegment, Vec2 } from './types';

function distSq(a: Vec2, b: Vec2): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy;
}

function dist(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function add(a: Vec2, b: Vec2): Vec2 {
  return { x: a.x + b.x, y: a.y + b.y };
}

function sub(a: Vec2, b: Vec2): Vec2 {
  return { x: a.x - b.x, y: a.y - b.y };
}

function scale(v: Vec2, s: number): Vec2 {
  return { x: v.x * s, y: v.y * s };
}

function dot(a: Vec2, b: Vec2): number {
  return a.x * b.x + a.y * b.y;
}

function normalize(v: Vec2): Vec2 {
  const len = Math.hypot(v.x, v.y);
  return len > 1e-7 ? { x: v.x / len, y: v.y / len } : { x: 1, y: 0 };
}

export function evalCubicBezier(seg: CubicBezierSegment, t: number): Vec2 {
  const mt = 1 - t;
  const mt2 = mt * mt;
  const t2 = t * t;
  const a = mt2 * mt;
  const b = 3 * mt2 * t;
  const c = 3 * mt * t2;
  const d = t2 * t;
  return {
    x: a * seg.p0.x + b * seg.c1.x + c * seg.c2.x + d * seg.p1.x,
    y: a * seg.p0.y + b * seg.c1.y + c * seg.c2.y + d * seg.p1.y,
  };
}

function evalCubicDeriv(seg: CubicBezierSegment, t: number): Vec2 {
  const mt = 1 - t;
  return {
    x:
      3 * mt * mt * (seg.c1.x - seg.p0.x) +
      6 * mt * t * (seg.c2.x - seg.c1.x) +
      3 * t * t * (seg.p1.x - seg.c2.x),
    y:
      3 * mt * mt * (seg.c1.y - seg.p0.y) +
      6 * mt * t * (seg.c2.y - seg.c1.y) +
      3 * t * t * (seg.p1.y - seg.c2.y),
  };
}

function evalCubicSecondDeriv(seg: CubicBezierSegment, t: number): Vec2 {
  const mt = 1 - t;
  return {
    x: 6 * mt * (seg.c2.x - 2 * seg.c1.x + seg.p0.x) + 6 * t * (seg.p1.x - 2 * seg.c2.x + seg.c1.x),
    y: 6 * mt * (seg.c2.y - 2 * seg.c1.y + seg.p0.y) + 6 * t * (seg.p1.y - 2 * seg.c2.y + seg.c1.y),
  };
}

/**
 * Remove duplicate consecutive points before curve fitting.
 */
function dedupePoints(points: Vec2[], minStep = 0.35): Vec2[] {
  if (points.length <= 2) return points;
  const out: Vec2[] = [points[0]];
  const minSq = minStep * minStep;
  for (let i = 1; i < points.length - 1; i++) {
    if (distSq(points[i], out[out.length - 1]) >= minSq) {
      out.push(points[i]);
    }
  }
  const last = points[points.length - 1];
  if (distSq(last, out[out.length - 1]) > 1e-6) {
    out.push(last);
  }
  return out;
}

/**
 * Chord-length parameterization of a point sequence in [0, 1].
 */
function chordLengthParameterize(points: Vec2[], first: number, last: number): number[] {
  const u: number[] = [0];
  for (let i = first + 1; i <= last; i++) {
    u.push(u[u.length - 1] + dist(points[i], points[i - 1]));
  }
  const total = u[u.length - 1] || 1;
  for (let i = 1; i < u.length; i++) {
    u[i] /= total;
  }
  return u;
}

/**
 * Generate least-squares cubic Bezier given endpoints, end tangents, and parameters u.
 * Implements Philip J. Schneider's algorithm from Graphics Gems (1990).
 */
function generateBezier(
  points: Vec2[],
  first: number,
  last: number,
  uPrime: number[],
  tHat1: Vec2,
  tHat2: Vec2
): CubicBezierSegment {
  const p0 = points[first];
  const p3 = points[last];
  const nPts = last - first + 1;

  const A1: Vec2[] = new Array(nPts);
  const A2: Vec2[] = new Array(nPts);
  for (let i = 0; i < nPts; i++) {
    const u = uPrime[i];
    const mu = 1 - u;
    A1[i] = scale(tHat1, 3 * mu * mu * u);
    A2[i] = scale(tHat2, 3 * mu * u * u);
  }

  let c00 = 0;
  let c01 = 0;
  let c11 = 0;
  let x0 = 0;
  let x1 = 0;

  for (let i = 0; i < nPts; i++) {
    const u = uPrime[i];
    const mu = 1 - u;
    const b0 = mu * mu * mu;
    const b1 = 3 * mu * mu * u;
    const b2 = 3 * mu * u * u;
    const b3 = u * u * u;

    c00 += dot(A1[i], A1[i]);
    c01 += dot(A1[i], A2[i]);
    c11 += dot(A2[i], A2[i]);

    const tmp = sub(
      points[first + i],
      add(scale(p0, b0 + b1), scale(p3, b2 + b3))
    );
    x0 += dot(A1[i], tmp);
    x1 += dot(A2[i], tmp);
  }

  const detC0C1 = c00 * c11 - c01 * c01;
  const detC0X = c00 * x1 - c01 * x0;
  const detXC1 = x0 * c11 - x1 * c01;

  let alphaL = Math.abs(detC0C1) > 1e-7 ? detXC1 / detC0C1 : 0;
  let alphaR = Math.abs(detC0C1) > 1e-7 ? detC0X / detC0C1 : 0;

  const segLength = dist(p0, p3);
  const eps = 1e-6 * segLength;
  if (alphaL < eps || alphaR < eps || alphaL > segLength * 1.6 || alphaR > segLength * 1.6) {
    const fallback = segLength / 3;
    alphaL = fallback;
    alphaR = fallback;
  }

  return {
    p0,
    c1: add(p0, scale(tHat1, alphaL)),
    c2: add(p3, scale(tHat2, alphaR)),
    p1: p3,
  };
}

function computeMaxError(
  points: Vec2[],
  first: number,
  last: number,
  seg: CubicBezierSegment,
  u: number[]
): { maxErrorSq: number; splitPoint: number } {
  let maxErrorSq = 0;
  let splitPoint = Math.floor((last - first + 1) / 2) + first;
  for (let i = first + 1; i < last; i++) {
    const p = evalCubicBezier(seg, u[i - first]);
    const errSq = distSq(p, points[i]);
    if (errSq >= maxErrorSq) {
      maxErrorSq = errSq;
      splitPoint = i;
    }
  }
  return { maxErrorSq, splitPoint };
}

function newtonRaphsonRootFind(seg: CubicBezierSegment, pt: Vec2, u: number): number {
  const q = evalCubicBezier(seg, u);
  const q1 = evalCubicDeriv(seg, u);
  const q2 = evalCubicSecondDeriv(seg, u);
  const diff = sub(q, pt);
  const numerator = diff.x * q1.x + diff.y * q1.y;
  const denominator = q1.x * q1.x + q1.y * q1.y + diff.x * q2.x + diff.y * q2.y;
  if (Math.abs(denominator) < 1e-7) return u;
  const next = u - numerator / denominator;
  return next < 0 ? 0 : next > 1 ? 1 : next;
}

function reparameterize(
  points: Vec2[],
  first: number,
  last: number,
  u: number[],
  seg: CubicBezierSegment
): number[] {
  const uPrime = new Array<number>(last - first + 1);
  for (let i = first; i <= last; i++) {
    uPrime[i - first] = newtonRaphsonRootFind(seg, points[i], u[i - first]);
  }
  return uPrime;
}

function fitCubicRecursive(
  points: Vec2[],
  first: number,
  last: number,
  tHat1: Vec2,
  tHat2: Vec2,
  errorSq: number,
  out: CubicBezierSegment[],
  depth: number
): void {
  const nPts = last - first + 1;
  if (nPts === 2) {
    const d = dist(points[first], points[last]) / 3;
    out.push({
      p0: points[first],
      c1: add(points[first], scale(tHat1, d)),
      c2: add(points[last], scale(tHat2, d)),
      p1: points[last],
    });
    return;
  }

  let u = chordLengthParameterize(points, first, last);
  let bez = generateBezier(points, first, last, u, tHat1, tHat2);
  let { maxErrorSq, splitPoint } = computeMaxError(points, first, last, bez, u);

  if (maxErrorSq < errorSq || depth > 8) {
    out.push(bez);
    return;
  }

  // Try up to 3 Newton-Raphson reparameterization iterations before splitting
  if (maxErrorSq < errorSq * 4.0) {
    for (let i = 0; i < 3; i++) {
      u = reparameterize(points, first, last, u, bez);
      bez = generateBezier(points, first, last, u, tHat1, tHat2);
      const res = computeMaxError(points, first, last, bez, u);
      maxErrorSq = res.maxErrorSq;
      splitPoint = res.splitPoint;
      if (maxErrorSq < errorSq) {
        out.push(bez);
        return;
      }
    }
  }

  // Split at point of maximum error
  const tCenter = normalize(sub(points[splitPoint - 1], points[splitPoint + 1]));
  fitCubicRecursive(points, first, splitPoint, tHat1, tCenter, errorSq, out, depth + 1);
  fitCubicRecursive(
    points,
    splitPoint,
    last,
    { x: -tCenter.x, y: -tCenter.y },
    tHat2,
    errorSq,
    out,
    depth + 1
  );
}

/**
 * Fit an ordered polyline into smooth Cubic Bezier segments using Philip J. Schneider's
 * Graphics Gems algorithm within `tolerancePx` geometric error.
 */
export function fitCubicBezierPath(rawPoints: Vec2[], tolerancePx = 1.15): CubicBezierSegment[] {
  const points = dedupePoints(rawPoints);
  if (points.length < 2) return [];
  if (points.length === 2) {
    const dir = normalize(sub(points[1], points[0]));
    const d = dist(points[0], points[1]) / 3;
    return [
      {
        p0: points[0],
        c1: add(points[0], scale(dir, d)),
        c2: sub(points[1], scale(dir, d)),
        p1: points[1],
      },
    ];
  }

  const tHat1 = normalize(sub(points[1], points[0]));
  const tHat2 = normalize(sub(points[points.length - 2], points[points.length - 1]));
  const out: CubicBezierSegment[] = [];
  fitCubicRecursive(points, 0, points.length - 1, tHat1, tHat2, tolerancePx * tolerancePx, out, 0);
  return out;
}

/**
 * Format cubic Bezier segments as a compact SVG path `d` string.
 */
export function bezierSegmentsToSvgD(segments: CubicBezierSegment[], scaleFactor = 1): string {
  if (segments.length === 0) return '';
  const fmt = (n: number) => (Math.round(n * scaleFactor * 10) / 10).toString();
  let d = `M${fmt(segments[0].p0.x)} ${fmt(segments[0].p0.y)}`;
  for (let i = 0; i < segments.length; i++) {
    const s = segments[i];
    d += ` C${fmt(s.c1.x)} ${fmt(s.c1.y)} ${fmt(s.c2.x)} ${fmt(s.c2.y)} ${fmt(s.p1.x)} ${fmt(s.p1.y)}`;
  }
  return d;
}

/**
 * Resample a stroke polyline + synchronized widths to an efficient control-point spacing
 * (~3.6px in analysis space, preserving sharp turnaround corners & exact endpoints) so
 * variable-width tapered SVG ribbons stay silky-smooth and ~5x smaller in byte size!
 */
function decimateRibbonControlPoints(
  points: Vec2[],
  pointWidths?: number[],
  minStep = 3.5
): { pts: Vec2[]; widths?: number[] } {
  const n = points.length;
  if (n <= 4) return { pts: points, widths: pointWidths };
  const hasW = Boolean(pointWidths && pointWidths.length === n);
  const outPts: Vec2[] = [points[0]];
  const outW: number[] | undefined = hasW ? [pointWidths![0]] : undefined;

  for (let i = 1; i < n - 1; i++) {
    const prev = outPts[outPts.length - 1];
    const cur = points[i];
    const next = points[i + 1];
    const d = dist(cur, prev);

    // Always preserve sharp zig-zag turnaround vertices (cos < 0.35)
    const v1 = normalize(sub(cur, prev));
    const v2 = normalize(sub(next, cur));
    const isCorner = dot(v1, v2) < 0.35;

    if (isCorner || d >= minStep) {
      outPts.push(cur);
      if (outW) outW.push(pointWidths![i]);
    }
  }

  outPts.push(points[n - 1]);
  if (outW) outW.push(pointWidths![n - 1]);
  return { pts: outPts, widths: outW };
}

/**
 * Generate a smooth quadratic-spline tapered variable-width filled ink ribbon SVG path
 * around a stroke centerline, supporting per-point image-driven pressure modulation
 * (`pointWidths`) and needle-sharp entry/exit tips in compact SVG format.
 */
export function buildTaperedRibbonSvgD(
  rawPoints: Vec2[],
  baseWidth: number,
  taper: number,
  scaleFactor = 1,
  rawPointWidths?: number[]
): string {
  if (rawPoints.length < 2) return '';
  const { pts: points, widths: pointWidths } = decimateRibbonControlPoints(
    rawPoints,
    rawPointWidths,
    5.2
  );
  const toQ = (n: number) => Math.round(n * scaleFactor * 10);
  const qStr = (q: number) => (q / 10).toString();

  const leftEdge: Vec2[] = [];
  const rightEdge: Vec2[] = [];
  const n = points.length;

  for (let i = 0; i < n; i++) {
    const pPrev = points[Math.max(0, i - 1)];
    const pNext = points[Math.min(n - 1, i + 1)];
    const tangent = normalize(sub(pNext, pPrev));
    const nx = -tangent.y;
    const ny = tangent.x;

    const t = i / (n - 1);
    const envelope = Math.sin(Math.PI * t);
    const tipPressure = (1 - taper) + taper * Math.pow(Math.max(0.008, envelope), 0.76);
    const localW = pointWidths && pointWidths.length === n ? pointWidths[i] : baseWidth;
    const halfW = Math.max(0.025, localW * 0.46 * tipPressure);

    leftEdge.push({ x: points[i].x + nx * halfW, y: points[i].y + ny * halfW });
    rightEdge.push({ x: points[i].x - nx * halfW, y: points[i].y - ny * halfW });
  }

  // Exact quantized relative SVG quadratic/line path encoding (zero cumulative drift!)
  const rightRev = [...rightEdge].reverse();
  let curQX = toQ(leftEdge[0].x);
  let curQY = toQ(leftEdge[0].y);
  let d = `M${qStr(curQX)} ${qStr(curQY)}`;

  const appendRelSmooth = (pts: Vec2[], linkFirst: boolean) => {
    if (linkFirst) {
      const p0X = toQ(pts[0].x);
      const p0Y = toQ(pts[0].y);
      d += `l${qStr(p0X - curQX)} ${qStr(p0Y - curQY)}`;
      curQX = p0X;
      curQY = p0Y;
    }
    if (pts.length === 2) {
      const p1X = toQ(pts[1].x);
      const p1Y = toQ(pts[1].y);
      d += `l${qStr(p1X - curQX)} ${qStr(p1Y - curQY)}`;
      curQX = p1X;
      curQY = p1Y;
      return;
    }
    for (let i = 1; i < pts.length - 1; i++) {
      const cQX = toQ(pts[i].x);
      const cQY = toQ(pts[i].y);
      const mQX = toQ((pts[i].x + pts[i + 1].x) * 0.5);
      const mQY = toQ((pts[i].y + pts[i + 1].y) * 0.5);
      d += `q${qStr(cQX - curQX)} ${qStr(cQY - curQY)} ${qStr(mQX - curQX)} ${qStr(mQY - curQY)}`;
      curQX = mQX;
      curQY = mQY;
    }
    const lastX = toQ(pts[pts.length - 1].x);
    const lastY = toQ(pts[pts.length - 1].y);
    d += `l${qStr(lastX - curQX)} ${qStr(lastY - curQY)}`;
    curQX = lastX;
    curQY = lastY;
  };

  appendRelSmooth(leftEdge, false);
  appendRelSmooth(rightRev, true);
  return `${d} Z`;
}
