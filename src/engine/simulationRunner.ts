import type { SimulationPreset } from '../utils/gpuTier';
import {
  computeSolverParamsFromFlow,
  CpuLbmSolver,
  DEFAULT_FLOW_PARAMETERS,
  WebGLLbmSolver,
  type FlowField,
  type FlowParameters,
  type LbmSolver,
  type SolverOptions,
  type WindDirection,
} from './lbmSolver';
import type { NormalizedMeshData } from './stepLoader';
import {
  rotatePositionsByEuler,
  voxelizeExternalMesh,
  type VoxelGrid,
} from './voxelizer';

export interface SimulationResult {
  voxelGrid: VoxelGrid;
  flowField: FlowField;
  direction: WindDirection;
}

const MODEL_SCALE_FRACTION = 0.35;

/**
 * Orients `[L, T, T]` wind-tunnel grid dimensions so the longest axis `L`
 * aligns with the chosen flow `direction`.
 */
export function orientGridDims(
  gridDims: readonly [number, number, number],
  direction: WindDirection
): [number, number, number] {
  const [longAxis, transA, transB] = gridDims;
  if (direction === '+y' || direction === '-y') {
    return [transA, longAxis, transB];
  }
  if (direction === '+z' || direction === '-z') {
    return [transA, transB, longAxis];
  }
  return [longAxis, transA, transB];
}

function createAbortError(): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException('Simulation aborted.', 'AbortError');
  }
  const err = new Error('Simulation aborted.');
  err.name = 'AbortError';
  return err;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw createAbortError();
  }
}

function waitForNextFrame(signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(createAbortError());
  }

  return new Promise<void>((resolve, reject) => {
    let settled = false;
    const onAbort = () => {
      if (settled) return;
      settled = true;
      reject(createAbortError());
    };

    signal?.addEventListener('abort', onAbort, { once: true });

    const done = () => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', onAbort);
      resolve();
    };

    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => done());
    } else {
      setTimeout(done, 0);
    }
  });
}

function releaseOffscreenWebGLContext(canvas: HTMLCanvasElement, gl: WebGL2RenderingContext): void {
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  canvas.width = 0;
  canvas.height = 0;
}

function createSolver(voxelGrid: VoxelGrid, solverOptions: SolverOptions): {
  solver: LbmSolver;
  dispose: () => void;
} {
  if (typeof document !== 'undefined') {
    let canvas: HTMLCanvasElement | null = null;
    let gl: WebGL2RenderingContext | null = null;
    try {
      canvas = document.createElement('canvas');
      canvas.width = 1;
      canvas.height = 1;
      gl = canvas.getContext('webgl2', {
        antialias: false,
        depth: false,
        stencil: false,
        alpha: false,
        preserveDrawingBuffer: false,
        powerPreference: 'high-performance',
      });
      if (gl) {
        const activeCanvas = canvas;
        const activeGl = gl;
        const webglSolver = new WebGLLbmSolver(activeGl, voxelGrid, solverOptions);
        return {
          solver: webglSolver,
          dispose: () => {
            webglSolver.dispose();
            releaseOffscreenWebGLContext(activeCanvas, activeGl);
          },
        };
      }
    } catch {
      if (canvas && gl) {
        releaseOffscreenWebGLContext(canvas, gl);
      }
      // Fall back to CPU solver when WebGL2 float/MRT extensions or caps are unavailable.
    }
  }

  return {
    solver: new CpuLbmSolver(voxelGrid, solverOptions),
    dispose: () => {},
  };
}

/**
 * Voxelizes the normalized mesh along the wind axis and runs the D3Q19 LBM solver
 * in frame-paced batches so the UI stays responsive and avoids GPU TDR timeouts.
 */
export async function runSteadyStateSimulation(
  mesh: NormalizedMeshData,
  direction: WindDirection,
  preset: SimulationPreset,
  onProgress: (fraction: number) => void,
  signal?: AbortSignal,
  flowParams: FlowParameters = DEFAULT_FLOW_PARAMETERS,
  modelRotation: readonly [number, number, number] = [0, 0, 0]
): Promise<SimulationResult> {
  throwIfAborted(signal);
  onProgress(0);

  const dims = orientGridDims(preset.gridDims, direction);
  const rawDomainScale = flowParams.domainScale ?? 1.0;
  const domainScale = Number.isFinite(rawDomainScale)
    ? Math.min(3.0, Math.max(1.0, rawDomainScale))
    : 1.0;
  const rotatedPositions = rotatePositionsByEuler(mesh.positions, modelRotation);
  const voxelGrid = voxelizeExternalMesh(
    rotatedPositions,
    mesh.indices,
    dims,
    MODEL_SCALE_FRACTION,
    domainScale,
    direction
  );

  throwIfAborted(signal);
  await waitForNextFrame(signal);

  const charLengthVoxels = Math.min(dims[0], dims[1], dims[2]) * (MODEL_SCALE_FRACTION / domainScale);
  const { inletSpeed, tau } = computeSolverParamsFromFlow(flowParams, charLengthVoxels);
  const { solver, dispose } = createSolver(voxelGrid, {
    direction,
    inletSpeed,
    tau,
    angleDeg: flowParams.angleDeg,
  });

  try {
    const totalSteps = Math.max(0, Math.floor(preset.solverSteps));
    const batchSize = Math.max(1, Math.floor(preset.batchSize));
    let completed = 0;

    while (completed < totalSteps) {
      throwIfAborted(signal);

      const stepsThisBatch = Math.min(batchSize, totalSteps - completed);
      solver.stepBatch(stepsThisBatch);
      completed += stepsThisBatch;

      onProgress(totalSteps > 0 ? completed / totalSteps : 1);

      if (completed < totalSteps) {
        await waitForNextFrame(signal);
      }
    }

    throwIfAborted(signal);
    const flowField = solver.extractFlowField();
    onProgress(1);

    return {
      voxelGrid,
      flowField,
      direction,
    };
  } finally {
    dispose();
  }
}
