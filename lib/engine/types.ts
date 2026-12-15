export type Vec2 = {
  x: number;
  y: number;
};

export type Vec3 = {
  x: number;
  y: number;
  z: number;
};

export type CubicBezierSegment = {
  p0: Vec2;
  c1: Vec2;
  c2: Vec2;
  p1: Vec2;
};

export type LayerId =
  | 'clothing'
  | 'neck'
  | 'face-contours'
  | 'hair'
  | 'ears'
  | 'primary-hatching'
  | 'cross-hatching'
  | 'nose'
  | 'lips'
  | 'eyebrows'
  | 'eyes'
  | 'fine-details';

/**
 * Human draftsman 8-Act progressive construction order matching authentic
 * studio pen portraiture and live Arrow anchor replay:
 * Act 1: Clothing & Collar -> Act 2: Neck Scribble-Oscillation ->
 * Act 3: Perimeter Face Plane Ribbons -> Act 4: 4-Tier Hair Sculpture ->
 * Act 5: Jawline & Ear Anatomy -> Act 6: Multi-Stratum Halftone Hatching ->
 * Act 7: Surgical Nose, Lips, Brows, Eyes -> Act 8: Whisper Core-Shadow Glazes.
 */
export const LAYER_ORDER: LayerId[] = [
  'clothing',
  'neck',
  'face-contours',
  'hair',
  'ears',
  'primary-hatching',
  'cross-hatching',
  'nose',
  'lips',
  'eyebrows',
  'eyes',
  'fine-details',
];

export const LAYER_LABELS: Record<LayerId, string> = {
  clothing: 'Clothing & Collar',
  neck: 'Neck & Jaw Shadow',
  'face-contours': 'Facial Plane Contours',
  hair: 'Hair & Crown Strands',
  ears: 'Jawline & Ear Anatomy',
  'primary-hatching': 'Primary Halftone Hatching',
  'cross-hatching': 'Core Shadow Hatching',
  nose: 'Nose Planes & Nostrils',
  lips: 'Lip Commissure & Shading',
  eyebrows: 'Eyebrows',
  eyes: 'Eyes & Catchlights',
  'fine-details': 'Tonal Glaze & Accents',
};

export type NeuralPerceptionData = {
  /** Normalized [0..1] 478-vertex 3D MediaPipe Face Mesh (including 10 iris points) */
  mesh3d: Vec3[] | null;
  /** Raw segmentation confidence grid dimensions */
  segWidth: number;
  segHeight: number;
  backgroundProb: Float32Array;
  hairProb: Float32Array;
  bodySkinProb: Float32Array;
  faceSkinProb: Float32Array;
  clothesProb: Float32Array;
  accessoriesProb: Float32Array;
  source: 'mediapipe-wasm' | 'geometric-fallback';
};

export type AnatomicalMeshFeatures = {
  hasMesh: boolean;
  headYaw: number;
  faceOval: Vec2[];
  jawContour: Vec2[];
  leftEyeUpper: Vec2[];
  leftEyeLower: Vec2[];
  leftEyeFold: Vec2[];
  leftIrisCenter: Vec2;
  leftIrisRadius: number;
  rightEyeUpper: Vec2[];
  rightEyeLower: Vec2[];
  rightEyeFold: Vec2[];
  rightIrisCenter: Vec2;
  rightIrisRadius: number;
  leftBrowUpper: Vec2[];
  leftBrowLower: Vec2[];
  rightBrowUpper: Vec2[];
  rightBrowLower: Vec2[];
  noseBridge: Vec2[];
  noseLeftWall: Vec2[];
  noseRightWall: Vec2[];
  noseUnderTip: Vec2[];
  leftNostrilCenter: Vec2;
  rightNostrilCenter: Vec2;
  nostrilRadius: number;
  leftAlarWing: Vec2[];
  rightAlarWing: Vec2[];
  lipCommissureUpper: Vec2[];
  lipCommissureLower: Vec2[];
  lipOuterUpper: Vec2[];
  lipOuterLower: Vec2[];
  mentolabialCurve: Vec2[];
  normalX: Float32Array;
  normalY: Float32Array;
  normalZ: Float32Array;
};

export type VectorStroke = {
  id: string;
  layer: LayerId;
  segments: CubicBezierSegment[];
  points: Vec2[];
  width: number;
  opacity: number;
  taper: number; // 0 = uniform, 1 = full tip taper
  orderIndex: number;
  /** 'stroke' = open pen line; 'fill' = closed translucent tonal shading contour (evenodd) */
  kind?: 'stroke' | 'fill';
  /** Optional compound closed contour rings (for even-odd highlight cutouts in a single fill path) */
  compoundRings?: CubicBezierSegment[][];
  /** Optional stratum key grouping strokes of identical ink weight/opacity into one compact semantic SVG path */
  stratumKey?: string;
  /** Optional per-point local pressure widths (in analysis-grid px) for continuous image-driven shading swell & needle taper */
  pointWidths?: number[];
};

export type PathGroup = {
  id: string;
  layer: LayerId;
  label: string;
  strokes: VectorStroke[];
  anchorCount: number;
  width: number;
  opacity: number;
};

export type QualityPreset = 'draft' | 'standard' | 'high';
export type PenStyle = 'centerline' | 'tapered';
export type BackgroundStyle = 'white' | 'paper' | 'transparent';
export type AlgorithmMode = 'complete' | 'xdog-only' | 'fixed-hatching' | 'tensor-hatching';

export type CropRegion = {
  /** Normalized 0..1 coordinates within source image */
  x: number;
  y: number;
  width: number;
  height: number;
};

export type FaceLandmarks = {
  /** All coordinates normalized 0..1 within the cropped portrait frame */
  headCenter: Vec2;
  headRx: number;
  headRy: number;
  leftEye: Vec2;
  rightEye: Vec2;
  noseTip: Vec2;
  mouthCenter: Vec2;
  mouthWidth: number;
  chin: Vec2;
  autoDetected: boolean;
};

export type RenderConfig = {
  quality: QualityPreset;
  penStyle: PenStyle;
  penThickness: number; // 0.5 to 2.0
  shadowDensity: number; // 0.3 to 1.6
  contourWeight: number; // 0.2 to 1.6
  hairDetail: number; // 0.3 to 1.6
  crossHatching: boolean;
  crossHatchAngle: number; // degrees, e.g. 48
  stippling: boolean;
  backgroundRemoval: boolean;
  background: BackgroundStyle;
  inkColor: string;
  seed: number;
  algorithmMode: AlgorithmMode;
  curveTolerance: number; // px tolerance for Schneider Bezier fit
};

export const DEFAULT_RENDER_CONFIG: RenderConfig = {
  quality: 'standard',
  penStyle: 'tapered',
  penThickness: 0.9,
  shadowDensity: 1.0,
  contourWeight: 1.0,
  hairDetail: 1.2,
  crossHatching: true,
  crossHatchAngle: 28,
  stippling: true,
  backgroundRemoval: true,
  background: 'white',
  inkColor: '#161618',
  seed: 42,
  algorithmMode: 'complete',
  curveTolerance: 1.05,
};

export type RegionMasks = {
  width: number;
  height: number;
  foreground: Float32Array;
  skin: Float32Array;
  hair: Float32Array;
  eyes: Float32Array;
  catchlights: Float32Array;
  eyebrows: Float32Array;
  nose: Float32Array;
  lips: Float32Array;
  ears: Float32Array;
  neck: Float32Array;
  clothing: Float32Array;
  accessories?: Float32Array;
  facialHair?: Float32Array;
};

export type OrientationField = {
  width: number;
  height: number;
  /** Unit tangent x component (axial, angle in [0, pi)) */
  tx: Float32Array;
  /** Unit tangent y component */
  ty: Float32Array;
  /** Anisotropy / coherence in [0, 1] */
  coherence: Float32Array;
};

export type StageVisualData = {
  width: number;
  height: number;
  normalizedLuminance: Float32Array;
  foregroundMask: Float32Array;
  xdogMap: Float32Array;
  etfField: OrientationField;
  surfaceField: OrientationField;
  blendedField: OrientationField;
  targetDarkness: Float32Array;
  renderedToneBeforeFeedback: Float32Array;
  renderedToneAfterFeedback: Float32Array;
  residualErrorMap: Float32Array;
  regions: RegionMasks;
};

export type QualityReport = {
  tonalRmseBefore: number;
  tonalRmseAfter: number;
  inkCoveragePercent: number;
  catchlightPreserved: boolean;
  zeroRasterEmbedded: boolean;
  validSvgPaths: boolean;
  anchorCount: number;
  pathCount: number;
  strokeCount: number;
  svgBytes: number;
  renderTimeMs: number;
  warnings: string[];
};

export type PipelineResult = {
  width: number;
  height: number;
  viewBoxWidth: number;
  viewBoxHeight: number;
  landmarks: FaceLandmarks;
  strokes: VectorStroke[];
  pathGroups: PathGroup[];
  svgString: string;
  stages: StageVisualData;
  quality: QualityReport;
};

export type RgbaImageBuffer = {
  width: number;
  height: number;
  data: Uint8ClampedArray;
};

export type PortraitSample = {
  id: string;
  name: string;
  subtitle: string;
  src: string;
  defaultLandmarks?: Partial<FaceLandmarks>;
};
