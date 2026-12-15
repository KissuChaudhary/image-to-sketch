/// <reference lib="webworker" />

import { generatePortraitVectorAsync } from './pipeline';
import type { BuildStreamSnapshot } from './pipeline';
import type {
  FaceLandmarks,
  NeuralPerceptionData,
  PipelineResult,
  RenderConfig,
  RgbaImageBuffer,
} from './types';

export type WorkerRequestMessage =
  | {
      type: 'RENDER';
      jobId: number;
      buffer: RgbaImageBuffer;
      config: RenderConfig;
      landmarkOverride?: Partial<FaceLandmarks>;
      perception?: NeuralPerceptionData;
    }
  | {
      type: 'CANCEL';
      jobId: number;
    };

export type WorkerResponseMessage =
  | {
      type: 'STREAM';
      jobId: number;
      snapshot: BuildStreamSnapshot;
    }
  | {
      type: 'COMPLETE';
      jobId: number;
      result: PipelineResult;
    }
  | {
      type: 'ERROR';
      jobId: number;
      message: string;
    };

let activeJobId = 0;

self.onmessage = async (event: MessageEvent<WorkerRequestMessage>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'CANCEL') {
    if (msg.jobId >= activeJobId) {
      activeJobId = msg.jobId + 1;
    }
    return;
  }

  if (msg.type === 'RENDER') {
    activeJobId = msg.jobId;
    const myJobId = msg.jobId;

    try {
      const result = await generatePortraitVectorAsync(msg.buffer, msg.config, {
        landmarkOverride: msg.landmarkOverride,
        perception: msg.perception,
        shouldCancel: () => activeJobId !== myJobId,
        onStream: (snapshot) => {
          if (activeJobId === myJobId) {
            const resp: WorkerResponseMessage = { type: 'STREAM', jobId: myJobId, snapshot };
            self.postMessage(resp);
          }
        },
      });

      if (!result || activeJobId !== myJobId) return;
      const doneResp: WorkerResponseMessage = { type: 'COMPLETE', jobId: myJobId, result };
      self.postMessage(doneResp);
    } catch (err) {
      if (activeJobId !== myJobId) return;
      const errResp: WorkerResponseMessage = {
        type: 'ERROR',
        jobId: myJobId,
        message: err instanceof Error ? err.message : 'Worker portrait synthesis failed.',
      };
      self.postMessage(errResp);
    }
  }
};
