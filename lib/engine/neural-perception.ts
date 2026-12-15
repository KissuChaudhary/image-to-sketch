import { clamp, computeForegroundMask, gaussianBlur, sampleField, smoothstep } from './image-ops';
import { buildRegionMasks, computeSkinProbability, detectFaceLandmarks } from './face-geometry';
import type {
  AnatomicalMeshFeatures,
  FaceLandmarks,
  NeuralPerceptionData,
  OrientationField,
  RegionMasks,
  RgbaImageBuffer,
  Vec2,
  Vec3,
} from './types';

// Canonical MediaPipe 478-vertex Face Mesh anatomical chains (verified against @mediapipe/tasks-vision 1.4.0)
const MP_FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];

// Lower-face jawline sweep from viewer-left temple/ear (234) around chin (152) to viewer-right temple/ear (454)
const MP_JAW_CONTOUR = [
  234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
];

// Viewer-left eye (MediaPipe RIGHT_EYE): outer corner 33 -> inner corner 133
const MP_VLEFT_EYE_UPPER = [33, 246, 161, 160, 159, 158, 157, 173, 133];
const MP_VLEFT_EYE_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133];
const MP_VLEFT_EYE_FOLD = [247, 30, 29, 27, 28, 56, 190];
const MP_VLEFT_IRIS_CENTER = 468;
const MP_VLEFT_IRIS_RIM = [469, 470, 471, 472];

// Viewer-right eye (MediaPipe LEFT_EYE): inner corner 362 -> outer corner 263
const MP_VRIGHT_EYE_UPPER = [362, 398, 384, 385, 386, 387, 388, 466, 263];
const MP_VRIGHT_EYE_LOWER = [362, 382, 381, 380, 374, 373, 390, 249, 263];
const MP_VRIGHT_EYE_FOLD = [414, 286, 258, 257, 259, 260, 467];
const MP_VRIGHT_IRIS_CENTER = 473;
const MP_VRIGHT_IRIS_RIM = [474, 475, 476, 477];

// Eyebrows ordered medial -> lateral
const MP_VLEFT_BROW_UPPER = [107, 66, 105, 63, 70];
const MP_VLEFT_BROW_LOWER = [55, 65, 52, 53, 46];
const MP_VRIGHT_BROW_UPPER = [336, 296, 334, 293, 300];
const MP_VRIGHT_BROW_LOWER = [285, 295, 282, 283, 276];

// Nasal dorsum, side-walls, underside & alar wings
const MP_NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1, 2];
const MP_NOSE_LEFT_WALL = [168, 193, 122, 196, 3, 51, 45, 4, 5, 195, 197, 6];
const MP_NOSE_RIGHT_WALL = [168, 417, 351, 419, 248, 281, 275, 4, 5, 195, 197, 6];
const MP_NOSE_UNDERTIP = [129, 49, 131, 45, 4, 275, 360, 279, 358, 327, 326, 2, 97, 98];
const MP_VLEFT_NOSTRIL = [79, 238, 20, 242, 98];
const MP_VRIGHT_NOSTRIL = [309, 458, 250, 462, 327];
const MP_VLEFT_ALAR = [102, 49, 129, 98];
const MP_VRIGHT_ALAR = [331, 279, 358, 327];

// Lips & mentolabial sulcus
const MP_LIP_COMMISSURE_UPPER = [61, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 291];
const MP_LIP_COMMISSURE_LOWER = [61, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 291];
const MP_LIP_OUTER_UPPER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291];
const MP_LIP_OUTER_LOWER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291];
const MP_MENTOLABIAL = [57, 43, 106, 182, 83, 18, 313, 406, 335, 273, 287];

const LOCAL_WASM_DIR = '/mediapipe/wasm';
const CDN_WASM_DIR = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm';
const LOCAL_FACE_MODEL = '/mediapipe/models/face_landmarker.task';
const CDN_FACE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const LOCAL_SEG_MODEL = '/mediapipe/models/selfie_multiclass_256x256.tflite';
const CDN_SEG_MODEL =
  'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';

type VisionBundle = {
  faceLandmarker: import('@mediapipe/tasks-vision').FaceLandmarker;
  imageSegmenter: import('@mediapipe/tasks-vision').ImageSegmenter;
};

let visionBundlePromise: Promise<VisionBundle | null> | null = null;
const perceptionCache = new Map<string, NeuralPerceptionData>();

async function initMediaPipeBundle(): Promise<VisionBundle | null> {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return null;
  }

  try {
    // MediaPipe WASM prints informational TFLite XNNPACK startup messages via console.error;
    // route strictly "INFO: Created TensorFlow Lite" lines to console.info so dev overlays stay clean.
    const origConsoleError = console.error;
    console.error = (...args: unknown[]) => {
      if (typeof args[0] === 'string' && args[0].includes('INFO: Created TensorFlow Lite')) {
        return;
      }
      origConsoleError.apply(console, args);
    };

    const mp = await import('@mediapipe/tasks-vision');
    let wasmFileset: Awaited<ReturnType<typeof mp.FilesetResolver.forVisionTasks>>;
    try {
      wasmFileset = await mp.FilesetResolver.forVisionTasks(LOCAL_WASM_DIR);
    } catch {
      wasmFileset = await mp.FilesetResolver.forVisionTasks(CDN_WASM_DIR);
    }

    const createFace = async (modelPath: string, delegate: 'GPU' | 'CPU') =>
      mp.FaceLandmarker.createFromOptions(wasmFileset, {
        baseOptions: { modelAssetPath: modelPath, delegate },
        runningMode: 'IMAGE',
        numFaces: 1,
        minFaceDetectionConfidence: 0.35,
        minFacePresenceConfidence: 0.35,
      });

    const createSeg = async (modelPath: string, delegate: 'GPU' | 'CPU') =>
      mp.ImageSegmenter.createFromOptions(wasmFileset, {
        baseOptions: { modelAssetPath: modelPath, delegate },
        runningMode: 'IMAGE',
        outputConfidenceMasks: true,
        outputCategoryMask: false,
      });

    let faceLandmarker: import('@mediapipe/tasks-vision').FaceLandmarker;
    try {
      faceLandmarker = await createFace(LOCAL_FACE_MODEL, 'GPU');
    } catch {
      try {
        faceLandmarker = await createFace(LOCAL_FACE_MODEL, 'CPU');
      } catch {
        faceLandmarker = await createFace(CDN_FACE_MODEL, 'CPU');
      }
    }

    let imageSegmenter: import('@mediapipe/tasks-vision').ImageSegmenter;
    try {
      imageSegmenter = await createSeg(LOCAL_SEG_MODEL, 'GPU');
    } catch {
      try {
        imageSegmenter = await createSeg(LOCAL_SEG_MODEL, 'CPU');
      } catch {
        imageSegmenter = await createSeg(CDN_SEG_MODEL, 'CPU');
      }
    }

    return { faceLandmarker, imageSegmenter };
  } catch (err) {
    console.warn('[Plume] MediaPipe WASM fallback to classical perception:', err);
    return null;
  }
}

function getVisionBundle(): Promise<VisionBundle | null> {
  if (!visionBundlePromise) {
    visionBundlePromise = initMediaPipeBundle();
  }
  return visionBundlePromise;
}

/**
 * Run 100% browser-local MediaPipe WASM perception (478-pt 3D Face Mesh + 6-class Portrait
 * Semantic Segmentation) on a cropped portrait canvas. Cached by `cacheKey` so tweaking
 * artistic sliders re-renders strokes immediately without repeating neural inference.
 */
export async function runBrowserNeuralPerception(
  sourceCanvas: HTMLCanvasElement,
  cacheKey?: string
): Promise<NeuralPerceptionData | null> {
  if (cacheKey && perceptionCache.has(cacheKey)) {
    return perceptionCache.get(cacheKey)!;
  }

  const bundle = await getVisionBundle();
  if (!bundle) return null;

  try {
    // Downsample to ~512px wide canvas for fast, crisp WASM inference (~15-30ms)
    const maxW = 512;
    const scale = sourceCanvas.width > maxW ? maxW / sourceCanvas.width : 1;
    const infW = Math.max(64, Math.round(sourceCanvas.width * scale));
    const infH = Math.max(64, Math.round(sourceCanvas.height * scale));

    const infCanvas = document.createElement('canvas');
    infCanvas.width = infW;
    infCanvas.height = infH;
    const ictx = infCanvas.getContext('2d', { willReadFrequently: true });
    if (!ictx) return null;
    ictx.fillStyle = '#FFFFFF';
    ictx.fillRect(0, 0, infW, infH);
    ictx.drawImage(sourceCanvas, 0, 0, infW, infH);

    const faceRes = bundle.faceLandmarker.detect(infCanvas);
    let mesh3d: Vec3[] | null = null;
    if (faceRes.faceLandmarks && faceRes.faceLandmarks.length > 0) {
      const lm = faceRes.faceLandmarks[0];
      if (lm.length >= 468) {
        mesh3d = lm.map((p) => ({ x: p.x, y: p.y, z: p.z }));
      }
    }

    // Extract 6-class selfie_multiclass_256x256 confidence masks:
    // 0: background, 1: hair, 2: body-skin, 3: face-skin, 4: clothes, 5: accessories/others
    let segWidth = infW;
    let segHeight = infH;
    let backgroundProb = new Float32Array(0);
    let hairProb = new Float32Array(0);
    let bodySkinProb = new Float32Array(0);
    let faceSkinProb = new Float32Array(0);
    let clothesProb = new Float32Array(0);
    let accessoriesProb = new Float32Array(0);

    bundle.imageSegmenter.segment(infCanvas, (res) => {
      const masks = res.confidenceMasks;
      if (masks && masks.length >= 6) {
        segWidth = masks[0].width;
        segHeight = masks[0].height;
        // Deep-copy Float32Array buffers before MediaPipe frees native WASM heap masks
        backgroundProb = new Float32Array(masks[0].getAsFloat32Array());
        hairProb = new Float32Array(masks[1].getAsFloat32Array());
        bodySkinProb = new Float32Array(masks[2].getAsFloat32Array());
        faceSkinProb = new Float32Array(masks[3].getAsFloat32Array());
        clothesProb = new Float32Array(masks[4].getAsFloat32Array());
        accessoriesProb = new Float32Array(masks[5].getAsFloat32Array());
      }
    });

    if (backgroundProb.length === 0) {
      return null;
    }

    const result: NeuralPerceptionData = {
      mesh3d,
      segWidth,
      segHeight,
      backgroundProb,
      hairProb,
      bodySkinProb,
      faceSkinProb,
      clothesProb,
      accessoriesProb,
      source: 'mediapipe-wasm',
    };

    if (cacheKey) {
      if (perceptionCache.size >= 8) {
        const oldest = perceptionCache.keys().next().value;
        if (oldest) perceptionCache.delete(oldest);
      }
      perceptionCache.set(cacheKey, result);
    }

    return result;
  } catch (err) {
    console.warn('[Plume] Neural perception inference error, falling back:', err);
    return null;
  }
}

/**
 * Fast O(N) separable box filter used by the linear-time Guided Image Filter.
 */
export function boxFilter(
  src: Float32Array,
  width: number,
  height: number,
  radius: number
): Float32Array {
  if (radius <= 0) return new Float32Array(src);
  const r = Math.min(Math.floor(radius), Math.floor(Math.min(width, height) / 2) - 1);
  if (r <= 0) return new Float32Array(src);

  const tmp = new Float32Array(width * height);
  const dst = new Float32Array(width * height);
  const invW = 1 / (2 * r + 1);

  // Horizontal sliding window
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0;
    for (let k = -r; k <= r; k++) {
      sum += src[row + clamp(k, 0, width - 1)];
    }
    tmp[row] = sum * invW;
    for (let x = 1; x < width; x++) {
      const addIdx = clamp(x + r, 0, width - 1);
      const subIdx = clamp(x - r - 1, 0, width - 1);
      sum += src[row + addIdx] - src[row + subIdx];
      tmp[row + x] = sum * invW;
    }
  }

  // Vertical sliding window
  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let k = -r; k <= r; k++) {
      sum += tmp[clamp(k, 0, height - 1) * width + x];
    }
    dst[x] = sum * invW;
    for (let y = 1; y < height; y++) {
      const addIdx = clamp(y + r, 0, height - 1);
      const subIdx = clamp(y - r - 1, 0, height - 1);
      sum += tmp[addIdx * width + x] - tmp[subIdx * width + x];
      dst[y * width + x] = sum * invW;
    }
  }

  return dst;
}

/**
 * Fast O(N) Edge-Preserving Guided Image Filter (He, Sun & Tang, ECCV 2010).
 * Snaps coarse segmentation masks onto razor-sharp hair strands, spiky tufts, jawlines,
 * and collar seams using the full-resolution luminance field as guidance `I`.
 */
export function guidedFilter(
  guide: Float32Array,
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
  eps: number
): Float32Array {
  const n = width * height;
  const meanI = boxFilter(guide, width, height, radius);
  const meanP = boxFilter(src, width, height, radius);

  const ip = new Float32Array(n);
  const ii = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    ip[i] = guide[i] * src[i];
    ii[i] = guide[i] * guide[i];
  }

  const meanIp = boxFilter(ip, width, height, radius);
  const meanIi = boxFilter(ii, width, height, radius);

  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const covIp = meanIp[i] - meanI[i] * meanP[i];
    const varI = Math.max(0, meanIi[i] - meanI[i] * meanI[i]);
    const ai = covIp / (varI + eps);
    a[i] = ai;
    b[i] = meanP[i] - ai * meanI[i];
  }

  const meanA = boxFilter(a, width, height, radius);
  const meanB = boxFilter(b, width, height, radius);

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = clamp(meanA[i] * guide[i] + meanB[i], 0, 1);
  }
  return out;
}

function upsampleBilinear(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Float32Array {
  if (srcW === dstW && srcH === dstH) return new Float32Array(src);
  const out = new Float32Array(dstW * dstH);
  const sx = (srcW - 1) / Math.max(1, dstW - 1);
  const sy = (srcH - 1) / Math.max(1, dstH - 1);
  for (let y = 0; y < dstH; y++) {
    const fy = y * sy;
    const row = y * dstW;
    for (let x = 0; x < dstW; x++) {
      out[row + x] = sampleField(src, srcW, srcH, x * sx, fy);
    }
  }
  return out;
}

/**
 * Rasterize a closed polygon onto a soft mask buffer in [0..1].
 */
export function fillPolygonMask(
  poly: Vec2[],
  mask: Float32Array,
  width: number,
  height: number,
  value = 1
): void {
  if (poly.length < 3) return;
  let minY = height;
  let maxY = 0;
  for (let i = 0; i < poly.length; i++) {
    if (poly[i].y < minY) minY = poly[i].y;
    if (poly[i].y > maxY) maxY = poly[i].y;
  }
  const y0 = Math.max(0, Math.floor(minY));
  const y1 = Math.min(height - 1, Math.ceil(maxY));
  const xs: number[] = [];

  for (let y = y0; y <= y1; y++) {
    const sy = y + 0.5;
    xs.length = 0;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const yi = poly[i].y;
      const yj = poly[j].y;
      if ((yi > sy) !== (yj > sy)) {
        xs.push(poly[i].x + ((sy - yi) * (poly[j].x - poly[i].x)) / (yj - yi));
      }
    }
    if (xs.length < 2) continue;
    xs.sort((a, b) => a - b);
    const row = y * width;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const xStart = Math.max(0, Math.ceil(xs[k]));
      const xEnd = Math.min(width - 1, Math.floor(xs[k + 1]));
      for (let x = xStart; x <= xEnd; x++) {
        mask[row + x] = Math.max(mask[row + x], value);
      }
    }
  }
}

function applyBustEllipticalVignette(
  mask: Float32Array,
  width: number,
  height: number,
  chin: Vec2,
  headRx: number
): void {
  // Preserve FULL collar, turtleneck, buttons, shoulders, and upper chest structure so the
  // portrait NEVER looks like a floating/hanging head; apply only a soft artist-sketch margin
  // fade along the very bottom 12% and extreme 3% side borders.
  const cx = clamp(chin.x, 0.30, 0.70) * width;
  const fadeStartY = Math.max(chin.y * height + headRx * width * 1.15, height * 0.855);
  const fadeSpanY = Math.max(18, height * 0.985 - fadeStartY);
  const halfSpanX = width * 0.485;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    const bottomT = y > fadeStartY ? (y - fadeStartY) / fadeSpanY : 0;
    for (let x = 0; x < width; x++) {
      const sideDist = Math.abs(x - cx) / Math.max(1, halfSpanX);
      // Slight gentle curve at bottom corners while keeping full shoulder width intact
      const cornerCurve = bottomT > 0 ? sideDist * sideDist * 0.18 : 0;
      const bottomFade = bottomT > 0 ? 1 - smoothstep(0.0, 1.0, bottomT + cornerCurve) : 1;
      const sideEdge = Math.min(x, width - 1 - x) / Math.max(1, width * 0.028);
      const sideFade = smoothstep(0.0, 1.0, clamp(sideEdge, 0, 1));
      mask[row + x] *= bottomFade * sideFade;
    }
  }
}

/**
 * Reconstruct a smooth, facet-free 3D surface normal field (normalX, normalY, normalZ)
 * and cross-contour 3D plane orientation field directly from the 478-vertex 3D Face Mesh!
 */
function build3DMeshNormalsAndAnatomy(
  mesh3d: Vec3[] | null,
  landmarks: FaceLandmarks,
  width: number,
  height: number
): { anatomy: AnatomicalMeshFeatures; surfaceField: OrientationField } {
  const n = width * height;
  const normalX = new Float32Array(n);
  const normalY = new Float32Array(n);
  const normalZ = new Float32Array(n).fill(1);

  if (mesh3d && mesh3d.length >= 468) {
    const pt = (idx: number): Vec2 => ({
      x: mesh3d[idx].x * width,
      y: mesh3d[idx].y * height,
    });
    const chain = (indices: number[]): Vec2[] => indices.map(pt);

    const hasIris = mesh3d.length >= 478;
    const leftIrisCenter = hasIris
      ? pt(MP_VLEFT_IRIS_CENTER)
      : {
          x: (pt(33).x + pt(133).x) * 0.5,
          y: (pt(159).y + pt(145).y) * 0.5,
        };
    const rightIrisCenter = hasIris
      ? pt(MP_VRIGHT_IRIS_CENTER)
      : {
          x: (pt(362).x + pt(263).x) * 0.5,
          y: (pt(386).y + pt(374).y) * 0.5,
        };

    const irisRadiusFromRim = (center: Vec2, rimIndices: number[], fallbackEyeW: number): number => {
      if (!hasIris) return fallbackEyeW * 0.21;
      let sum = 0;
      for (const idx of rimIndices) {
        const p = pt(idx);
        sum += Math.hypot(p.x - center.x, p.y - center.y);
      }
      return clamp(sum / rimIndices.length, fallbackEyeW * 0.14, fallbackEyeW * 0.30);
    };

    const leftEyeW = Math.hypot(pt(133).x - pt(33).x, pt(133).y - pt(33).y);
    const rightEyeW = Math.hypot(pt(263).x - pt(362).x, pt(263).y - pt(362).y);
    const leftIrisRadius = irisRadiusFromRim(leftIrisCenter, MP_VLEFT_IRIS_RIM, leftEyeW);
    const rightIrisRadius = irisRadiusFromRim(rightIrisCenter, MP_VRIGHT_IRIS_RIM, rightEyeW);

    const centroid = (indices: number[]): Vec2 => {
      let sx = 0;
      let sy = 0;
      for (const idx of indices) {
        sx += mesh3d[idx].x * width;
        sy += mesh3d[idx].y * height;
      }
      return { x: sx / indices.length, y: sy / indices.length };
    };

    const leftCheekX = pt(234).x;
    const rightCheekX = pt(454).x;
    const noseBridgeX = pt(4).x;
    const faceSpan = Math.max(10, rightCheekX - leftCheekX);
    const headYaw = clamp(((noseBridgeX - leftCheekX) / faceSpan - 0.5) * 2.2, -1, 1);
    const iod = Math.max(14, Math.hypot(rightIrisCenter.x - leftIrisCenter.x, rightIrisCenter.y - leftIrisCenter.y));

    // Smooth 3D elevation reconstruction on 1/4-scale grid from all 468 3D mesh vertices
    const qw = Math.max(32, Math.round(width * 0.25));
    const qh = Math.max(32, Math.round(height * 0.25));
    const qScaleX = qw / width;
    const qScaleY = qh / height;

    const numBroad = new Float32Array(qw * qh);
    const denBroad = new Float32Array(qw * qh);
    for (let i = 0; i < 468; i++) {
      const gx = clamp(Math.round(mesh3d[i].x * (qw - 1)), 0, qw - 1);
      const gy = clamp(Math.round(mesh3d[i].y * (qh - 1)), 0, qh - 1);
      // MediaPipe z < 0 means closer to camera (higher elevation)
      const elev = -mesh3d[i].z * qw * 1.15;
      const qIdx = gy * qw + gx;
      numBroad[qIdx] += elev;
      denBroad[qIdx] += 1;
    }

    const bNum1 = gaussianBlur(numBroad, qw, qh, 4.2);
    const bDen1 = gaussianBlur(denBroad, qw, qh, 4.2);
    const bNum2 = gaussianBlur(numBroad, qw, qh, 1.8);
    const bDen2 = gaussianBlur(denBroad, qw, qh, 1.8);

    const elevQ = new Float32Array(qw * qh);
    for (let i = 0; i < elevQ.length; i++) {
      const coarse = bDen1[i] > 1e-5 ? bNum1[i] / bDen1[i] : 0;
      const fine = bDen2[i] > 1e-4 ? bNum2[i] / bDen2[i] : coarse;
      const fineTrust = clamp(bDen2[i] * 8, 0, 1);
      elevQ[i] = coarse * (1 - 0.55 * fineTrust) + fine * (0.55 * fineTrust);
    }

    // Differentiate smooth 3D elevation map to obtain continuous 3D surface normals
    const nxQ = new Float32Array(qw * qh);
    const nyQ = new Float32Array(qw * qh);
    const nzQ = new Float32Array(qw * qh).fill(1);
    for (let y = 1; y < qh - 1; y++) {
      const r = y * qw;
      for (let x = 1; x < qw - 1; x++) {
        const dzdx = (elevQ[r + x + 1] - elevQ[r + x - 1]) * 0.5;
        const dzdy = (elevQ[r + qw + x] - elevQ[r - qw + x]) * 0.5;
        const len = Math.hypot(dzdx, dzdy, 1) || 1;
        nxQ[r + x] = -dzdx / len;
        nyQ[r + x] = -dzdy / len;
        nzQ[r + x] = 1 / len;
      }
    }

    for (let y = 0; y < height; y++) {
      const qy = y * qScaleY;
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const qx = x * qScaleX;
        const vx = sampleField(nxQ, qw, qh, qx, qy);
        const vy = sampleField(nyQ, qw, qh, qx, qy);
        const vz = sampleField(nzQ, qw, qh, qx, qy);
        const l = Math.hypot(vx, vy, vz) || 1;
        normalX[row + x] = vx / l;
        normalY[row + x] = vy / l;
        normalZ[row + x] = vz / l;
      }
    }

    // Build 3D-plane-inflected artist hatching orientation field:
    // Dominant right-handed wrist cadence (-48 deg `/`) gently modulated (~20%) by 3D facial plane tilt
    const tx = new Float32Array(n);
    const ty = new Float32Array(n);
    const coherence = new Float32Array(n);
    const wristRad = (-48 * Math.PI) / 180;
    const wx = Math.cos(wristRad);
    const wy = Math.sin(wristRad);

    for (let i = 0; i < n; i++) {
      // Cross-contour tangent perpendicular to surface normal projection
      const pnx = normalX[i];
      const pny = normalY[i];
      const tiltMag = clamp(Math.hypot(pnx, pny), 0, 0.85);
      // Cross-contour vector (-pny, pnx) aligned to wrist hemisphere
      let cx = -pny;
      let cy = pnx;
      const clen = Math.hypot(cx, cy);
      if (clen > 1e-4) {
        cx /= clen;
        cy /= clen;
        if (cx * wx + cy * wy < 0) {
          cx = -cx;
          cy = -cy;
        }
      } else {
        cx = wx;
        cy = wy;
      }
      const planeInflection = 0.20 * tiltMag;
      let vx = wx * (1 - planeInflection) + cx * planeInflection;
      let vy = wy * (1 - planeInflection) + cy * planeInflection;
      const vlen = Math.hypot(vx, vy) || 1;
      vx /= vlen;
      vy /= vlen;
      if (vy < 0 || (vy === 0 && vx < 0)) {
        vx = -vx;
        vy = -vy;
      }
      tx[i] = vx;
      ty[i] = vy;
      coherence[i] = 0.88;
    }

    const anatomy: AnatomicalMeshFeatures = {
      hasMesh: true,
      headYaw,
      faceOval: chain(MP_FACE_OVAL),
      jawContour: chain(MP_JAW_CONTOUR),
      leftEyeUpper: chain(MP_VLEFT_EYE_UPPER),
      leftEyeLower: chain(MP_VLEFT_EYE_LOWER),
      leftEyeFold: chain(MP_VLEFT_EYE_FOLD),
      leftIrisCenter,
      leftIrisRadius,
      rightEyeUpper: chain(MP_VRIGHT_EYE_UPPER),
      rightEyeLower: chain(MP_VRIGHT_EYE_LOWER),
      rightEyeFold: chain(MP_VRIGHT_EYE_FOLD),
      rightIrisCenter,
      rightIrisRadius,
      leftBrowUpper: chain(MP_VLEFT_BROW_UPPER),
      leftBrowLower: chain(MP_VLEFT_BROW_LOWER),
      rightBrowUpper: chain(MP_VRIGHT_BROW_UPPER),
      rightBrowLower: chain(MP_VRIGHT_BROW_LOWER),
      noseBridge: chain(MP_NOSE_BRIDGE),
      noseLeftWall: chain(MP_NOSE_LEFT_WALL),
      noseRightWall: chain(MP_NOSE_RIGHT_WALL),
      noseUnderTip: chain(MP_NOSE_UNDERTIP),
      leftNostrilCenter: centroid(MP_VLEFT_NOSTRIL),
      rightNostrilCenter: centroid(MP_VRIGHT_NOSTRIL),
      nostrilRadius: clamp(iod * 0.068, 2.2, 16),
      leftAlarWing: chain(MP_VLEFT_ALAR),
      rightAlarWing: chain(MP_VRIGHT_ALAR),
      lipCommissureUpper: chain(MP_LIP_COMMISSURE_UPPER),
      lipCommissureLower: chain(MP_LIP_COMMISSURE_LOWER),
      lipOuterUpper: chain(MP_LIP_OUTER_UPPER),
      lipOuterLower: chain(MP_LIP_OUTER_LOWER),
      mentolabialCurve: chain(MP_MENTOLABIAL),
      normalX,
      normalY,
      normalZ,
    };

    return {
      anatomy,
      surfaceField: { width, height, tx, ty, coherence },
    };
  }

  // Pose-aware parametric fallback anatomy for headless Node unit tests
  const cx = landmarks.headCenter.x * width;
  const cy = landmarks.headCenter.y * height;
  const rx = landmarks.headRx * width;
  const ry = landmarks.headRy * height;
  const lex = landmarks.leftEye.x * width;
  const ley = landmarks.leftEye.y * height;
  const rex = landmarks.rightEye.x * width;
  const rey = landmarks.rightEye.y * height;
  const iod = Math.max(12, Math.hypot(rex - lex, rey - ley));
  const nx = landmarks.noseTip.x * width;
  const ny = landmarks.noseTip.y * height;
  const mx = landmarks.mouthCenter.x * width;
  const my = landmarks.mouthCenter.y * height;
  const mw = landmarks.mouthWidth * width * 0.5;
  const chinX = landmarks.chin.x * width;
  const chinY = landmarks.chin.y * height;

  const headYaw = clamp(((nx - cx) / Math.max(1, rx)) * 1.4, -1, 1);

  const faceOval: Vec2[] = [];
  for (let i = 0; i < 28; i++) {
    const a = (i / 28) * Math.PI * 2;
    faceOval.push({ x: cx + Math.cos(a) * rx, y: cy + Math.sin(a) * ry });
  }

  const jawContour: Vec2[] = [];
  for (let i = 0; i <= 16; i++) {
    const t = i / 16;
    const a = Math.PI - t * Math.PI; // left temple (pi) -> bottom chin (pi/2) -> right temple (0)
    const jx = cx + Math.cos(a) * rx * (1 - 0.08 * Math.sin(t * Math.PI));
    const jy = cy + Math.sin(a) * (chinY - cy);
    jawContour.push({ x: jx, y: jy });
  }

  const makeEyeArc = (ex: number, ey: number, signY: number, scaleY: number): Vec2[] => {
    const ew = iod * 0.22;
    const eh = iod * scaleY;
    return [-1, -0.6, -0.2, 0.2, 0.6, 1].map((u) => ({
      x: ex + u * ew,
      y: ey + signY * (1 - u * u) * eh,
    }));
  };

  const makeBrow = (ex: number, ey: number, dir: -1 | 1, dyOffset: number): Vec2[] => {
    const bw = iod * 0.26;
    return [0, 0.25, 0.55, 0.8, 1].map((t) => ({
      x: ex + dir * (t * 1.45 - 0.35) * bw,
      y: ey - iod * 0.19 + dyOffset - Math.sin(t * Math.PI * 0.82) * iod * 0.045,
    }));
  };

  const eyeMidX = (lex + rex) * 0.5;
  const eyeMidY = (ley + rey) * 0.5;

  const tx = new Float32Array(n);
  const ty = new Float32Array(n);
  const coherence = new Float32Array(n).fill(0.85);
  const rad = (-48 * Math.PI) / 180;
  tx.fill(Math.cos(rad));
  ty.fill(Math.sin(rad));

  for (let y = 0; y < height; y++) {
    const v = clamp((y - cy) / Math.max(1, ry), -1, 1);
    for (let x = 0; x < width; x++) {
      const u = clamp((x - cx) / Math.max(1, rx), -1, 1);
      const r2 = u * u + v * v;
      if (r2 < 1) {
        const z = Math.sqrt(Math.max(0.05, 1 - r2));
        const l = Math.hypot(u, v, z) || 1;
        const idx = y * width + x;
        normalX[idx] = u / l;
        normalY[idx] = v / l;
        normalZ[idx] = z / l;
      }
    }
  }

  const lipComm = [-1, -0.6, -0.25, 0, 0.25, 0.6, 1].map((u) => ({
    x: mx + u * mw,
    y: my + Math.sin(u * Math.PI) * iod * 0.008,
  }));

  const anatomy: AnatomicalMeshFeatures = {
    hasMesh: false,
    headYaw,
    faceOval,
    jawContour,
    leftEyeUpper: makeEyeArc(lex, ley, -1, 0.085),
    leftEyeLower: makeEyeArc(lex, ley, 1, 0.065),
    leftEyeFold: makeEyeArc(lex, ley - iod * 0.045, -1, 0.085),
    leftIrisCenter: { x: lex, y: ley },
    leftIrisRadius: iod * 0.085,
    rightEyeUpper: makeEyeArc(rex, rey, -1, 0.085),
    rightEyeLower: makeEyeArc(rex, rey, 1, 0.065),
    rightEyeFold: makeEyeArc(rex, rey - iod * 0.045, -1, 0.085),
    rightIrisCenter: { x: rex, y: rey },
    rightIrisRadius: iod * 0.085,
    leftBrowUpper: makeBrow(lex, ley, -1, -iod * 0.028),
    leftBrowLower: makeBrow(lex, ley, -1, iod * 0.018),
    rightBrowUpper: makeBrow(rex, rey, 1, -iod * 0.028),
    rightBrowLower: makeBrow(rex, rey, 1, iod * 0.018),
    noseBridge: [
      { x: eyeMidX, y: eyeMidY },
      { x: (eyeMidX + nx) * 0.5, y: (eyeMidY + ny) * 0.5 },
      { x: nx, y: ny },
      { x: nx, y: ny + iod * 0.07 },
    ],
    noseLeftWall: [
      { x: eyeMidX - iod * 0.09, y: eyeMidY + iod * 0.04 },
      { x: nx - iod * 0.14, y: ny - iod * 0.02 },
      { x: nx, y: ny },
      { x: eyeMidX, y: eyeMidY },
    ],
    noseRightWall: [
      { x: eyeMidX + iod * 0.09, y: eyeMidY + iod * 0.04 },
      { x: nx + iod * 0.14, y: ny - iod * 0.02 },
      { x: nx, y: ny },
      { x: eyeMidX, y: eyeMidY },
    ],
    noseUnderTip: [
      { x: nx - iod * 0.14, y: ny + iod * 0.02 },
      { x: nx, y: ny },
      { x: nx + iod * 0.14, y: ny + iod * 0.02 },
      { x: nx, y: ny + iod * 0.09 },
    ],
    leftNostrilCenter: { x: nx - iod * 0.075, y: ny + iod * 0.045 },
    rightNostrilCenter: { x: nx + iod * 0.075, y: ny + iod * 0.045 },
    nostrilRadius: clamp(iod * 0.06, 2, 12),
    leftAlarWing: [
      { x: nx - iod * 0.15, y: ny - iod * 0.01 },
      { x: nx - iod * 0.17, y: ny + iod * 0.04 },
      { x: nx - iod * 0.11, y: ny + iod * 0.07 },
    ],
    rightAlarWing: [
      { x: nx + iod * 0.15, y: ny - iod * 0.01 },
      { x: nx + iod * 0.17, y: ny + iod * 0.04 },
      { x: nx + iod * 0.11, y: ny + iod * 0.07 },
    ],
    lipCommissureUpper: lipComm,
    lipCommissureLower: lipComm,
    lipOuterUpper: [-1, -0.5, -0.18, 0, 0.18, 0.5, 1].map((u) => ({
      x: mx + u * mw,
      y: my - (1 - u * u * 0.85) * iod * 0.07 + (Math.abs(u) < 0.05 ? iod * 0.014 : 0),
    })),
    lipOuterLower: [-1, -0.5, 0, 0.5, 1].map((u) => ({
      x: mx + u * mw,
      y: my + (1 - u * u) * iod * 0.095,
    })),
    mentolabialCurve: [-0.7, -0.35, 0, 0.35, 0.7].map((u) => ({
      x: mx + u * mw,
      y: my + iod * 0.13 + u * u * iod * 0.02,
    })),
    normalX,
    normalY,
    normalZ,
  };

  return {
    anatomy,
    surfaceField: { width, height, tx, ty, coherence },
  };
}

/**
 * Derive FaceLandmarks from MediaPipe 478-point 3D mesh (if available) or fallback detector,
 * respecting user manual landmark overrides from the Crop & Landmarks panel.
 */
function resolveLandmarks(
  img: RgbaImageBuffer,
  normLum: Float32Array,
  fgMask: Float32Array,
  mesh3d: Vec3[] | null,
  override?: Partial<FaceLandmarks>
): FaceLandmarks {
  if (!mesh3d || mesh3d.length < 468) {
    return detectFaceLandmarks(img, normLum, fgMask, override);
  }

  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;
  for (const idx of MP_FACE_OVAL) {
    const p = mesh3d[idx];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const hasIris = mesh3d.length >= 478;
  const leftEye = hasIris
    ? { x: mesh3d[MP_VLEFT_IRIS_CENTER].x, y: mesh3d[MP_VLEFT_IRIS_CENTER].y }
    : {
        x: (mesh3d[33].x + mesh3d[133].x) * 0.5,
        y: (mesh3d[159].y + mesh3d[145].y) * 0.5,
      };
  const rightEye = hasIris
    ? { x: mesh3d[MP_VRIGHT_IRIS_CENTER].x, y: mesh3d[MP_VRIGHT_IRIS_CENTER].y }
    : {
        x: (mesh3d[362].x + mesh3d[263].x) * 0.5,
        y: (mesh3d[386].y + mesh3d[374].y) * 0.5,
      };

  const noseTip = { x: mesh3d[4].x, y: mesh3d[4].y };
  const mouthCenter = {
    x: (mesh3d[13].x + mesh3d[14].x) * 0.5,
    y: (mesh3d[13].y + mesh3d[14].y) * 0.5,
  };
  const mouthWidth = Math.hypot(mesh3d[291].x - mesh3d[61].x, mesh3d[291].y - mesh3d[61].y);
  const chin = { x: mesh3d[152].x, y: mesh3d[152].y };

  const base: FaceLandmarks = {
    headCenter: { x: (minX + maxX) * 0.5, y: (minY + maxY) * 0.5 },
    headRx: clamp((maxX - minX) * 0.5, 0.12, 0.38),
    headRy: clamp((maxY - minY) * 0.5, 0.14, 0.42),
    leftEye,
    rightEye,
    noseTip,
    mouthCenter,
    mouthWidth: clamp(mouthWidth, 0.06, 0.34),
    chin,
    autoDetected: true,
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
 * Refine neural or fallback perception at full working resolution using linear-time Guided
 * Image Filtering so hair tufts, jawlines, irises, catchlights, collars, and glasses lock
 * onto exact pixel boundaries — with ZERO possibility of skin shadows leaking into hair!
 */
export function buildAnatomicalAndSemanticContext(
  img: RgbaImageBuffer,
  rawLum: Float32Array,
  perception: NeuralPerceptionData | undefined,
  landmarkOverride: Partial<FaceLandmarks> | undefined,
  backgroundRemoval: boolean
): {
  landmarks: FaceLandmarks;
  regions: RegionMasks;
  anatomy: AnatomicalMeshFeatures;
  surfaceField: OrientationField;
} {
  const { width, height } = img;
  const n = width * height;
  const guideRadius = Math.max(3, Math.round(width * 0.008));

  if (!perception || perception.backgroundProb.length === 0) {
    // Headless / fallback path
    const fgMask = computeForegroundMask(img, backgroundRemoval);
    const landmarks = resolveLandmarks(img, rawLum, fgMask, perception?.mesh3d ?? null, landmarkOverride);
    applyBustEllipticalVignette(fgMask, width, height, landmarks.chin, landmarks.headRx);
    const baseRegions = buildRegionMasks(img, rawLum, fgMask, landmarks);
    const { anatomy, surfaceField } = build3DMeshNormalsAndAnatomy(
      perception?.mesh3d ?? null,
      landmarks,
      width,
      height
    );
    return { landmarks, regions: baseRegions, anatomy, surfaceField };
  }

  const { segWidth, segHeight, mesh3d } = perception;

  // Upsample & edge-snap all 6 neural class confidence maps to full analysis resolution via Guided Filter
  const bgUp = upsampleBilinear(perception.backgroundProb, segWidth, segHeight, width, height);
  const hairUp = upsampleBilinear(perception.hairProb, segWidth, segHeight, width, height);
  const bodySkinUp = upsampleBilinear(perception.bodySkinProb, segWidth, segHeight, width, height);
  const faceSkinUp = upsampleBilinear(perception.faceSkinProb, segWidth, segHeight, width, height);
  const clothesUp = upsampleBilinear(perception.clothesProb, segWidth, segHeight, width, height);
  const accUp = upsampleBilinear(perception.accessoriesProb, segWidth, segHeight, width, height);

  const hairRef = guidedFilter(rawLum, hairUp, width, height, guideRadius, 0.0018);
  const faceSkinRef = guidedFilter(rawLum, faceSkinUp, width, height, guideRadius, 0.0025);
  const bodySkinRef = guidedFilter(rawLum, bodySkinUp, width, height, guideRadius, 0.0025);
  const clothesRef = guidedFilter(rawLum, clothesUp, width, height, guideRadius, 0.0025);
  const accRef = guidedFilter(rawLum, accUp, width, height, Math.max(2, guideRadius - 1), 0.0015);
  const bgRef = guidedFilter(rawLum, bgUp, width, height, guideRadius, 0.0025);

  const fgMask = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const rawFg = backgroundRemoval ? clamp(1 - bgRef[i], 0, 1) : 1;
    // Soft alpha transition preserving spiky outer hair wisps while cleaning background haze
    fgMask[i] = smoothstep(0.14, 0.72, rawFg);
  }

  const landmarks = resolveLandmarks(img, rawLum, fgMask, mesh3d, landmarkOverride);
  applyBustEllipticalVignette(fgMask, width, height, landmarks.chin, landmarks.headRx);

  const { anatomy, surfaceField } = build3DMeshNormalsAndAnatomy(mesh3d, landmarks, width, height);

  // Build precise anatomical feature sub-masks from 3D Face Mesh polygons
  const eyes = new Float32Array(n);
  const eyebrows = new Float32Array(n);
  const nose = new Float32Array(n);
  const lips = new Float32Array(n);
  const ears = new Float32Array(n);
  const catchlights = new Float32Array(n);

  if (anatomy.hasMesh) {
    fillPolygonMask(
      [...anatomy.leftEyeUpper, ...[...anatomy.leftEyeLower].reverse()],
      eyes,
      width,
      height,
      1
    );
    fillPolygonMask(
      [...anatomy.rightEyeUpper, ...[...anatomy.rightEyeLower].reverse()],
      eyes,
      width,
      height,
      1
    );
    fillPolygonMask(
      [...anatomy.leftBrowUpper, ...[...anatomy.leftBrowLower].reverse()],
      eyebrows,
      width,
      height,
      1
    );
    fillPolygonMask(
      [...anatomy.rightBrowUpper, ...[...anatomy.rightBrowLower].reverse()],
      eyebrows,
      width,
      height,
      1
    );
    fillPolygonMask(anatomy.noseLeftWall, nose, width, height, 1);
    fillPolygonMask(anatomy.noseRightWall, nose, width, height, 1);
    fillPolygonMask(anatomy.noseUnderTip, nose, width, height, 1);
    fillPolygonMask(
      [...anatomy.lipOuterUpper, ...[...anatomy.lipOuterLower].reverse()],
      lips,
      width,
      height,
      1
    );
  } else {
    const fallback = buildRegionMasks(img, rawLum, fgMask, landmarks);
    eyes.set(fallback.eyes);
    eyebrows.set(fallback.eyebrows);
    nose.set(fallback.nose);
    lips.set(fallback.lips);
  }

  const eyesSoft = gaussianBlur(eyes, width, height, Math.max(1.2, width * 0.003));
  const browsSoft = gaussianBlur(eyebrows, width, height, Math.max(1.2, width * 0.003));
  const noseSoft = gaussianBlur(nose, width, height, Math.max(1.4, width * 0.004));
  const lipsSoft = gaussianBlur(lips, width, height, Math.max(1.2, width * 0.003));

  // Ear localization: body/face skin flanking outside the 3D face oval jaw corners (234 & 454)
  const faceInterior = new Float32Array(n);
  fillPolygonMask(anatomy.faceOval, faceInterior, width, height, 1);
  const faceInteriorSoft = gaussianBlur(faceInterior, width, height, Math.max(2, width * 0.006));

  const leftTemple = anatomy.jawContour[0];
  const rightTemple = anatomy.jawContour[anatomy.jawContour.length - 1];
  const earRx = Math.max(8, landmarks.headRx * width * 0.28);
  const earRy = Math.max(12, landmarks.headRy * height * 0.34);
  const earOffsetY = landmarks.headRy * height * 0.10;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      const dl = Math.hypot((x - (leftTemple.x - earRx * 0.32)) / earRx, (y - (leftTemple.y + earOffsetY)) / earRy);
      const dr = Math.hypot((x - (rightTemple.x + earRx * 0.32)) / earRx, (y - (rightTemple.y + earOffsetY)) / earRy);
      const earZone = 1 - smoothstep(0.62, 1.15, Math.min(dl, dr));
      const skinAny = clamp(faceSkinRef[idx] + bodySkinRef[idx], 0, 1);
      ears[idx] = clamp(earZone * (1 - faceInteriorSoft[idx] * 0.85) * skinAny * fgMask[idx], 0, 1);
    }
  }

  // Detect bright specular catchlights strictly inside the two irises (never clip eye glints!)
  for (const iris of [
    { c: anatomy.leftIrisCenter, r: anatomy.leftIrisRadius },
    { c: anatomy.rightIrisCenter, r: anatomy.rightIrisRadius },
  ]) {
    const x0 = Math.max(2, Math.floor(iris.c.x - iris.r * 1.15));
    const x1 = Math.min(width - 3, Math.ceil(iris.c.x + iris.r * 1.15));
    const y0 = Math.max(2, Math.floor(iris.c.y - iris.r * 1.15));
    const y1 = Math.min(height - 3, Math.ceil(iris.c.y + iris.r * 1.15));
    let maxIrisLum = 0;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (Math.hypot(x - iris.c.x, y - iris.c.y) <= iris.r) {
          const v = rawLum[y * width + x];
          if (v > maxIrisLum) maxIrisLum = v;
        }
      }
    }
    const thresh = Math.max(0.42, maxIrisLum * 0.76);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const d = Math.hypot(x - iris.c.x, y - iris.c.y);
        if (d <= iris.r * 1.02) {
          const idx = y * width + x;
          const v = rawLum[idx];
          if (v >= thresh) {
            catchlights[idx] = Math.max(catchlights[idx], smoothstep(thresh - 0.05, thresh + 0.08, v));
          }
        }
      }
    }
  }

  // Detect genuine lower-face beard / mustache texture (e.g., Character sample) vs smooth skin shadow
  const skinChroma = computeSkinProbability(img);
  const smoothLum = gaussianBlur(rawLum, width, height, Math.max(1.8, width * 0.004));
  const hiFreq = new Float32Array(n);
  for (let i = 0; i < n; i++) hiFreq[i] = Math.abs(rawLum[i] - smoothLum[i]);
  const texEnergy = gaussianBlur(hiFreq, width, height, Math.max(2.0, width * 0.005));

  const hair = new Float32Array(n);
  const skin = new Float32Array(n);
  const neck = new Float32Array(n);
  const clothing = new Float32Array(n);
  const accessories = new Float32Array(n);
  const facialHair = new Float32Array(n);

  const noseY = landmarks.noseTip.y * height;
  const chinY = landmarks.chin.y * height;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    const inBeardBand =
      smoothstep(noseY - height * 0.015, noseY + height * 0.025, y) *
      (1 - smoothstep(chinY + height * 0.03, chinY + height * 0.09, y));
    const belowJaw = smoothstep(chinY - height * 0.05, chinY + height * 0.03, y);

    for (let x = 0; x < width; x++) {
      const idx = row + x;
      const fg = fgMask[idx];
      if (fg < 0.01) continue;

      const hP = hairRef[idx];
      const fsP = faceSkinRef[idx];
      const bsP = bodySkinRef[idx];
      const clP = clothesRef[idx];
      const acP = accRef[idx];

      // STRICT EXCLUSIVITY: Smooth face skin & neck skin & clothing NEVER become crown hair!
      const hairDominance = clamp((hP - Math.max(fsP * 0.85, bsP * 0.9, clP * 0.9)) * 1.45 + hP * 0.35, 0, 1);
      hair[idx] = clamp(hairDominance * (1 - clP * 0.92) * (1 - eyesSoft[idx]) * fg, 0, 1);

      clothing[idx] = clamp(clP * (1 - fsP * 0.9) * fg, 0, 1);
      accessories[idx] = clamp(acP * fg, 0, 1);

      // Neck is body-skin (plus lower jaw border) outside face oval and above clothes
      const neckSignal = Math.max(bsP, fsP * belowJaw * (1 - faceInteriorSoft[idx] * 0.75));
      neck[idx] = clamp(neckSignal * (1 - clothing[idx] * 0.88) * (1 - hair[idx] * 0.85) * (1 - ears[idx] * 0.7) * fg, 0, 1);

      skin[idx] = clamp(
        fsP * (1 - hair[idx] * 0.88) * (1 - clothing[idx]) * (1 - eyesSoft[idx] * 0.92) * fg,
        0,
        1
      );

      // Beard / mustache detection inside lower face: strong strand texture + low warm-skin saturation
      const desatBeard = 1 - smoothstep(0.32, 0.74, skinChroma[idx]);
      const beardTex = smoothstep(0.022, 0.062, texEnergy[idx]);
      facialHair[idx] = clamp(
        inBeardBand *
          faceInteriorSoft[idx] *
          (1 - lipsSoft[idx] * 0.92) *
          (1 - noseSoft[idx] * 0.75) *
          beardTex *
          (0.35 + 0.65 * desatBeard) *
          fg,
        0,
        1
      );
    }
  }

  return {
    landmarks,
    regions: {
      width,
      height,
      foreground: fgMask,
      skin,
      hair,
      eyes: eyesSoft,
      catchlights,
      eyebrows: browsSoft,
      nose: noseSoft,
      lips: lipsSoft,
      ears,
      neck,
      clothing,
      accessories,
      facialHair,
    },
    anatomy,
    surfaceField,
  };
}
