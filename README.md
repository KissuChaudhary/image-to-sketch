# Plume — Procedural Pen-and-Ink SVG Portrait Studio

**Plume** transforms portrait photographs into authentic, hand-drawn technical/ballpoint pen-and-ink **vector SVGs** (`<path>` geometry only — zero embedded raster `<image>` tags and zero posterized polygon blobs), complete with live stroke-by-stroke anchor replay and high-resolution 2400px PNG export.

Built to run **100% client-side in the browser** with **zero backend servers and zero API keys**, making it free to host at scale on **Vercel** or **Cloudflare Pages**.

---

## Key Capabilities

- **100% In-Browser Neural Perception (`@mediapipe/tasks-vision` WASM)**
  - Self-hosted 478-vertex 3D Face Mesh (`face_landmarker.task`) + 6-class Portrait Semantic Segmentation (`selfie_multiclass_256x256.tflite`) refined to full analysis resolution via an $O(N)$ Edge-Preserving Guided Image Filter.
- **Intrinsic Tone & Anisotropic Strand Flow Decomposition**
  - Multi-scale Guided-Filter illumination decomposition separates fine facial micro-relief (`r = 2px`) from macro form lighting while reserving lit paper highlights and computing silhouette-neutralized hair strand flow fields.
- **8-Act Zero-Blob Master Draftsman Vector Synthesizer (Web Worker)**
  1. **Bust & Garment Architecture**: Grounded shoulder silhouettes, collar seams, buttons, and airy directional drapery hatching.
  2. **Neck Cast Shadow**: Continuous diagonal back-and-forth oscillation ribbons (`/\/\/\`) under the jaw and sternocleidomastoid planes.
  3. **Expression Linework & Eyeglasses**: Sub-pixel 1px NMS dark-valley tracing that captures eyeglasses and expression creases without drawing harsh outlines along smooth cheek shadow terminators.
  4. **Multi-Pass Fibrous Hair & Beard Synthesis**: Spatially shuffled variable-pressure lock strands, tangent-swept crown wisps, organic forehead fringe, barbershop temple fades, and directional beard fibers.
  5. **Lost-and-Found Jawline & Ear Anatomy**: Variable-weight mandibular contour, form-turning chin ticks, and inner ear folds.
  6. **4-Stratum Parallel & Form-Inflected Halftone Hatching**: Progressive `-48°` and `-20°` cross-hatched tonal planes with per-vertex pressure swell.
  7. **Surgical Facial Features**: Smudge-free nasal planes and nostril cores, natural lip commissure and volumetric lip hatching, image-guided directional eyebrow hairs, and shaded irises with protected white specular catchlights.
  8. **Core Form Accents**: Deep crease and cast-shadow contrast reinforcement.
- **Editable Semantic Layered SVG & 2400px PNG Export**
  - Cleanly organized into 12 semantic `<g id="...">` groups (`#clothing`, `#neck`, `#face-contours`, `#hair`, `#ears`, `#primary-hatching`, `#cross-hatching`, `#nose`, `#lips`, `#eyebrows`, `#eyes`, `#accent-strokes`) ready for Adobe Illustrator, Figma, Inkscape, or pen plotters.

---

## Local Development

**Prerequisites:** Node.js 20+

```bash
npm install
npm run dev
```

Open `http://localhost:3000` in your browser. No `.env` variables or API keys are required.

---

## Deploy to Vercel (Recommended)

1. Push or import [`KissuChaudhary/image-to-sketch`](https://github.com/KissuChaudhary/image-to-sketch) in Vercel.
2. Keep the default **Next.js** framework preset (`npm run build`).
3. Deploy — **no environment variables required**.

## Deploy to Cloudflare Pages (Static Export)

All bundled MediaPipe WASM binaries and TFLite models in `public/mediapipe/` are individually under 16 MB (well within Cloudflare Pages' 25 MB per-file limit):

- **Build command:** `CF_PAGES=1 npm run build`
- **Build output directory:** `out`
