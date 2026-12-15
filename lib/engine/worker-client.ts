import { generatePortraitVectorAsync } from './pipeline';
import type { BuildStreamSnapshot } from './pipeline';
import type { WorkerRequestMessage, WorkerResponseMessage } from './portrait.worker';
import type {
  FaceLandmarks,
  NeuralPerceptionData,
  PipelineResult,
  RenderConfig,
  RgbaImageBuffer,
} from './types';

let sharedWorker: Worker | null = null;
let workerFailed = false;
let jobCounter = 0;

function getOrCreateWorker(): Worker | null {
  if (workerFailed || typeof window === 'undefined' || typeof Worker === 'undefined') {
    return null;
  }
  if (sharedWorker) return sharedWorker;
  try {
    sharedWorker = new Worker(new URL('./portrait.worker.ts', import.meta.url));
    return sharedWorker;
  } catch {
    workerFailed = true;
    return null;
  }
}

/**
 * Run high-resolution 8-Act portrait vector synthesis off the main UI thread inside
 * a dedicated Web Worker (with automatic main-thread async fallback if unavailable).
 */
export function synthesizePortraitWithWorker(
  buffer: RgbaImageBuffer,
  config: RenderConfig,
  options: {
    landmarkOverride?: Partial<FaceLandmarks>;
    perception?: NeuralPerceptionData;
    shouldCancel?: () => boolean;
    onStream?: (snap: BuildStreamSnapshot) => void;
  }
): Promise<PipelineResult | null> {
  const worker = getOrCreateWorker();
  if (!worker) {
    return generatePortraitVectorAsync(buffer, config, options);
  }

  const jobId = ++jobCounter;

  return new Promise<PipelineResult | null>((resolve, reject) => {
    const cleanup = () => {
      worker.removeEventListener('message', onMessage);
      worker.removeEventListener('error', onError);
    };

    const onMessage = (e: MessageEvent<WorkerResponseMessage>) => {
      const data = e.data;
      if (!data || data.jobId !== jobId) return;

      if (options.shouldCancel?.()) {
        const cancelMsg: WorkerRequestMessage = { type: 'CANCEL', jobId };
        worker.postMessage(cancelMsg);
        cleanup();
        resolve(null);
        return;
      }

      if (data.type === 'STREAM') {
        options.onStream?.(data.snapshot);
      } else if (data.type === 'COMPLETE') {
        cleanup();
        resolve(data.result);
      } else if (data.type === 'ERROR') {
        cleanup();
        reject(new Error(data.message));
      }
    };

    const onError = () => {
      cleanup();
      workerFailed = true;
      sharedWorker = null;
      generatePortraitVectorAsync(buffer, config, options).then(resolve).catch(reject);
    };

    worker.addEventListener('message', onMessage);
    worker.addEventListener('error', onError);

    const req: WorkerRequestMessage = {
      type: 'RENDER',
      jobId,
      buffer,
      config,
      landmarkOverride: options.landmarkOverride,
      perception: options.perception,
    };
    worker.postMessage(req);
  });
}
