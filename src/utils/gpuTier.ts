export type DetectedGpuTier = 'high' | 'balanced' | 'compatibility';
export type GpuTier = 'high-fidelity' | DetectedGpuTier;

export interface SimulationPreset {
  tier: GpuTier;
  rendererName: string;
  /** [nx, ny, nz] wind tunnel dimensions (longest axis along flow will be rotated/mapped by caller) */
  gridDims: [number, number, number];
  solverSteps: number;
  batchSize: number; // steps per animation frame to prevent Windows GPU TDR timeouts
  numParticles: number;
  trailLength: number;
  maxPixelRatio: number;
  /** Optional explicit continuous streamline ribbon count override */
  ribbonCount?: number;
}

const PRESET_CONFIGS: Record<DetectedGpuTier, Omit<SimulationPreset, 'tier' | 'rendererName'>> = {
  high: {
    gridDims: [120, 68, 68],
    solverSteps: 650,
    batchSize: 20,
    numParticles: 3200,
    trailLength: 24,
    maxPixelRatio: 1.25,
    ribbonCount: 380,
  },
  balanced: {
    gridDims: [88, 52, 52],
    solverSteps: 480,
    batchSize: 15,
    numParticles: 2000,
    trailLength: 20,
    maxPixelRatio: 1.15,
    ribbonCount: 260,
  },
  compatibility: {
    gridDims: [64, 40, 40],
    solverSteps: 340,
    batchSize: 10,
    numParticles: 1200,
    trailLength: 16,
    maxPixelRatio: 1.0,
    ribbonCount: 160,
  },
};

/**
 * Explicit High Fidelity override preset (`160x90x90` grid, max atlas <= 1600px, `560` ribbons).
 */
export const HIGH_FIDELITY_PRESET: SimulationPreset = {
  tier: 'high-fidelity',
  rendererName: 'High Fidelity Override',
  gridDims: [160, 90, 90],
  solverSteps: 900,
  batchSize: 15,
  numParticles: 5600,
  trailLength: 28,
  maxPixelRatio: 1.5,
  ribbonCount: 560,
};

function buildPreset(tier: DetectedGpuTier, rendererName: string): SimulationPreset {
  const cfg = PRESET_CONFIGS[tier];
  return {
    tier,
    rendererName,
    gridDims: [cfg.gridDims[0], cfg.gridDims[1], cfg.gridDims[2]],
    solverSteps: cfg.solverSteps,
    batchSize: cfg.batchSize,
    numParticles: cfg.numParticles,
    trailLength: cfg.trailLength,
    maxPixelRatio: cfg.maxPixelRatio,
    ribbonCount: cfg.ribbonCount,
  };
}

function classifyRenderer(rendererName: string): DetectedGpuTier {
  const r = rendererName.toLowerCase();
  if (!r || r === 'unknown') {
    return 'compatibility';
  }

  // Software / virtual / explicit compatibility renderers take precedence
  if (
    r.includes('swiftshader') ||
    r.includes('llvmpipe') ||
    r.includes('softpipe') ||
    r.includes('microsoft basic render')
  ) {
    return 'compatibility';
  }

  // High tier: Discrete NVIDIA RTX/GTX, AMD Radeon RX, or Apple M-series
  if (
    /\b(rtx|gtx|titan)\b/i.test(r) ||
    /\bquadro\s+rtx\b/i.test(r) ||
    /\bradeon(\(tm\))?\s+rx\b/i.test(r) ||
    /\brx\s*\d{3,4}\b/i.test(r) ||
    /\bapple\s+m\d+\b/i.test(r)
  ) {
    return 'high';
  }

  // Balanced tier: Intel Iris Xe / Arc, integrated AMD Radeon Graphics
  if (
    /\bintel\b.*\b(iris|arc)\b/i.test(r) ||
    /\b(iris(\(r\))?\s*(xe|plus|pro)?)\b/i.test(r) ||
    /\bamd\s+radeon(\(tm\))?\s+graphics\b/i.test(r) ||
    /\bradeon(\(tm\))?\s+(graphics|vega|\d{3}m)\b/i.test(r)
  ) {
    return 'balanced';
  }

  // Compatibility tier: Intel UHD / HD or unknown
  if (/\bintel\b.*\b(uhd|hd)\b/i.test(r) || /\b(uhd|hd)\s+graphics\b/i.test(r)) {
    return 'compatibility';
  }

  return 'compatibility';
}

function readRendererName(gl: WebGL2RenderingContext): string {
  try {
    const debugExt = gl.getExtension('WEBGL_debug_renderer_info');
    if (debugExt) {
      const unmasked = gl.getParameter(debugExt.UNMASKED_RENDERER_WEBGL);
      if (typeof unmasked === 'string' && unmasked.trim().length > 0) {
        return unmasked.trim();
      }
    }
    const fallback = gl.getParameter(gl.RENDERER);
    if (typeof fallback === 'string' && fallback.trim().length > 0) {
      return fallback.trim();
    }
  } catch {
    // Ignore context query errors and fall back to unknown
  }
  return 'Unknown';
}

export function detectGpuPreset(gl?: WebGL2RenderingContext | null): SimulationPreset {
  if (gl) {
    const rendererName = readRendererName(gl);
    return buildPreset(classifyRenderer(rendererName), rendererName);
  }

  // Explicit null means WebGL2 context is unavailable
  if (gl === null) {
    return buildPreset('compatibility', 'WebGL2 Unavailable');
  }

  // Headless Node environment without DOM
  if (typeof document === 'undefined') {
    return buildPreset('balanced', 'Headless Node');
  }

  // Browser environment: create a temporary offscreen WebGL2 context and dispose it cleanly
  let canvas: HTMLCanvasElement | null = null;
  let tempGl: WebGL2RenderingContext | null = null;
  try {
    canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    tempGl = canvas.getContext('webgl2', { powerPreference: 'high-performance' });
    if (!tempGl) {
      return buildPreset('compatibility', 'WebGL2 Unavailable');
    }
    const rendererName = readRendererName(tempGl);
    return buildPreset(classifyRenderer(rendererName), rendererName);
  } catch {
    return buildPreset('compatibility', 'WebGL2 Unavailable');
  } finally {
    if (tempGl) {
      try {
        tempGl.getExtension('WEBGL_lose_context')?.loseContext();
      } catch {
        // Ignore loseContext failures during cleanup
      }
    }
    if (canvas) {
      canvas.width = 0;
      canvas.height = 0;
    }
  }
}
