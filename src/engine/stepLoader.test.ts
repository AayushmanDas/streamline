import { describe, expect, it } from 'vitest';
import { computeAtlasLayout } from './lbmSolver.js';
import { orientGridDims } from './simulationRunner.js';
import { createSampleWingMesh } from './stepLoader.js';
import { detectGpuPreset, HIGH_FIDELITY_PRESET } from '../utils/gpuTier.js';

function createMockWebGL2(rendererString: string): WebGL2RenderingContext {
  const UNMASKED_RENDERER_WEBGL = 0x9246;
  return {
    RENDERER: 0x1f01,
    getExtension(name: string) {
      if (name === 'WEBGL_debug_renderer_info') {
        return { UNMASKED_RENDERER_WEBGL };
      }
      return null;
    },
    getParameter(pname: number) {
      if (pname === UNMASKED_RENDERER_WEBGL) {
        return rendererString;
      }
      return 'Fallback Renderer';
    },
  } as unknown as WebGL2RenderingContext;
}

describe('createSampleWingMesh', () => {
  it('generates a centered, normalized cambered NACA-4412 wing at 6 deg AoA with finite vertices and normals', () => {
    const mesh = createSampleWingMesh();

    expect(mesh.triangleCount).toBeGreaterThan(50);
    expect(mesh.indices.length).toBe(mesh.triangleCount * 3);
    expect(mesh.positions.length).toBeGreaterThan(0);
    expect(mesh.positions.length % 3).toBe(0);
    expect(mesh.normals.length).toBe(mesh.positions.length);

    let hasInvalidPos = false;
    for (let i = 0; i < mesh.positions.length; i++) {
      if (!Number.isFinite(mesh.positions[i])) {
        hasInvalidPos = true;
        break;
      }
    }
    expect(hasInvalidPos).toBe(false);

    let hasInvalidNorm = false;
    let maxNormErr = 0;
    for (let i = 0; i < mesh.normals.length; i += 3) {
      const nx = mesh.normals[i];
      const ny = mesh.normals[i + 1];
      const nz = mesh.normals[i + 2];
      const len = Math.hypot(nx, ny, nz);
      if (!Number.isFinite(len)) {
        hasInvalidNorm = true;
        break;
      }
      const err = Math.abs(len - 1);
      if (err > maxNormErr) maxNormErr = err;
    }
    expect(hasInvalidNorm).toBe(false);
    expect(maxNormErr).toBeLessThan(1e-4);

    // Check center near (0, 0, 0)
    const cx = 0.5 * (mesh.boundsMin[0] + mesh.boundsMax[0]);
    const cy = 0.5 * (mesh.boundsMin[1] + mesh.boundsMax[1]);
    const cz = 0.5 * (mesh.boundsMin[2] + mesh.boundsMax[2]);
    expect(Math.abs(cx)).toBeLessThan(1e-4);
    expect(Math.abs(cy)).toBeLessThan(1e-4);
    expect(Math.abs(cz)).toBeLessThan(1e-4);

    // Check longest axis === 2.0
    const dx = mesh.boundsMax[0] - mesh.boundsMin[0];
    const dy = mesh.boundsMax[1] - mesh.boundsMin[1];
    const dz = mesh.boundsMax[2] - mesh.boundsMin[2];
    const longest = Math.max(dx, dy, dz);
    expect(Math.abs(longest - 2.0)).toBeLessThan(1e-4);

    // Cambered NACA-4412 at +6 deg AoA: leading edge (min X) is higher in Y than trailing edge (max X)
    let leY = 0;
    let leDist = Infinity;
    let teY = 0;
    let teDist = Infinity;
    for (let i = 0; i < mesh.positions.length; i += 3) {
      const x = mesh.positions[i];
      const y = mesh.positions[i + 1];
      const z = mesh.positions[i + 2];
      // Inspect near root span (z near boundsMin[2])
      if (Math.abs(z - mesh.boundsMin[2]) < 0.05) {
        if (x < leDist) {
          leDist = x;
          leY = y;
        }
        if (-x < teDist) {
          teDist = -x;
          teY = y;
        }
      }
    }
    expect(leY).toBeGreaterThan(teY);
  });
});

describe('detectGpuPreset', () => {
  it('returns valid balanced preset in headless Node with finite positive dimensions', () => {
    const preset = detectGpuPreset();
    expect(preset.tier).toBe('balanced');
    expect(preset.gridDims).toEqual([88, 52, 52]);
    expect(preset.solverSteps).toBe(480);
    expect(preset.batchSize).toBe(15);
    expect(preset.gridDims).toHaveLength(3);
    for (const dim of preset.gridDims) {
      expect(Number.isFinite(dim)).toBe(true);
      expect(dim).toBeGreaterThan(0);
    }
    expect(Number.isFinite(preset.solverSteps)).toBe(true);
    expect(preset.solverSteps).toBeGreaterThan(0);
    expect(Number.isFinite(preset.batchSize)).toBe(true);
    expect(preset.batchSize).toBeGreaterThan(0);
    expect(Number.isFinite(preset.numParticles)).toBe(true);
    expect(preset.numParticles).toBeGreaterThan(0);
    expect(Number.isFinite(preset.trailLength)).toBe(true);
    expect(preset.trailLength).toBeGreaterThan(1);
    expect(Number.isFinite(preset.maxPixelRatio)).toBe(true);
    expect(preset.maxPixelRatio).toBeGreaterThan(0);
  });

  it('classifies high, balanced, and compatibility GPUs correctly', () => {
    const highPreset = detectGpuPreset(createMockWebGL2('ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 Direct3D11)'));
    expect(highPreset.tier).toBe('high');
    expect(highPreset.gridDims).toEqual([120, 68, 68]);
    expect(highPreset.solverSteps).toBe(650);
    expect(highPreset.batchSize).toBe(20);
    expect(detectGpuPreset(createMockWebGL2('AMD Radeon RX 7800 XT')).tier).toBe('high');
    expect(detectGpuPreset(createMockWebGL2('Apple M3 Max')).tier).toBe('high');

    expect(detectGpuPreset(createMockWebGL2('ANGLE (Intel, Intel(R) Iris(R) Xe Graphics Direct3D11)')).tier).toBe('balanced');
    expect(detectGpuPreset(createMockWebGL2('AMD Radeon(TM) Graphics')).tier).toBe('balanced');

    const compatPreset = detectGpuPreset(createMockWebGL2('ANGLE (Intel, Intel(R) UHD Graphics 630)'));
    expect(compatPreset.tier).toBe('compatibility');
    expect(compatPreset.gridDims).toEqual([64, 40, 40]);
    expect(compatPreset.solverSteps).toBe(340);
    expect(compatPreset.batchSize).toBe(10);
    expect(detectGpuPreset(createMockWebGL2('ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device))')).tier).toBe('compatibility');
    expect(detectGpuPreset(createMockWebGL2('llvmpipe (LLVM 15.0.7, 256 bits)')).tier).toBe('compatibility');
    expect(detectGpuPreset(null).tier).toBe('compatibility');
  });

  it('defines HIGH_FIDELITY_PRESET within safe WebGL2 atlas texture dimensions across all axes', () => {
    expect(HIGH_FIDELITY_PRESET.tier).toBe('high-fidelity');
    expect(HIGH_FIDELITY_PRESET.gridDims).toEqual([160, 90, 90]);
    expect(HIGH_FIDELITY_PRESET.ribbonCount).toBe(560);
    expect(HIGH_FIDELITY_PRESET.solverSteps).toBeGreaterThanOrEqual(800);

    for (const dir of ['+x', '+y', '+z'] as const) {
      const [nx, ny, nz] = orientGridDims(HIGH_FIDELITY_PRESET.gridDims, dir);
      const atlas = computeAtlasLayout(nx, ny, nz);
      expect(atlas.atlasWidth).toBeLessThanOrEqual(2048);
      expect(atlas.atlasHeight).toBeLessThanOrEqual(2048);
    }
  });
});
