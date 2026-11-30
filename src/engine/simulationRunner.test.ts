import { describe, expect, it } from 'vitest';
import type { SimulationPreset } from '../utils/gpuTier.js';
import { DEFAULT_FLOW_PARAMETERS } from './lbmSolver.js';
import { orientGridDims, runSteadyStateSimulation } from './simulationRunner.js';
import { createSampleWingMesh } from './stepLoader.js';

const FAST_TEST_PRESET: SimulationPreset = {
  tier: 'compatibility',
  rendererName: 'test-cpu',
  gridDims: [28, 16, 16],
  solverSteps: 8,
  batchSize: 4,
  numParticles: 64,
  trailLength: 8,
  maxPixelRatio: 1,
};

describe('orientGridDims', () => {
  it('aligns longest grid axis with +x/-x, +y/-y, and +z/-z flow directions', () => {
    expect(orientGridDims([96, 56, 56], '+x')).toEqual([96, 56, 56]);
    expect(orientGridDims([96, 56, 56], '-x')).toEqual([96, 56, 56]);
    expect(orientGridDims([96, 56, 56], '+y')).toEqual([56, 96, 56]);
    expect(orientGridDims([96, 56, 56], '-y')).toEqual([56, 96, 56]);
    expect(orientGridDims([96, 56, 56], '+z')).toEqual([56, 56, 96]);
    expect(orientGridDims([96, 56, 56], '-z')).toEqual([56, 56, 96]);
  });
});

describe('runSteadyStateSimulation', () => {
  it('voxelizes, runs chunked solver batches, reports progress, and extracts flow field', async () => {
    const mesh = createSampleWingMesh();
    const progressValues: number[] = [];

    const result = await runSteadyStateSimulation(
      mesh,
      '+z',
      FAST_TEST_PRESET,
      (fraction) => progressValues.push(fraction)
    );

    expect(result.direction).toBe('+z');
    expect([result.voxelGrid.nx, result.voxelGrid.ny, result.voxelGrid.nz]).toEqual([16, 16, 28]);
    expect(result.flowField.nx).toBe(16);
    expect(result.flowField.ny).toBe(16);
    expect(result.flowField.nz).toBe(28);
    expect(progressValues[0]).toBe(0);
    expect(progressValues).toContain(0.5);
    expect(progressValues[progressValues.length - 1]).toBe(1);
  });

  it('aborts cleanly when AbortSignal triggers', async () => {
    const mesh = createSampleWingMesh();
    const controller = new AbortController();

    await expect(
      runSteadyStateSimulation(
        mesh,
        '+x',
        FAST_TEST_PRESET,
        (fraction) => {
          if (fraction >= 0.5) {
            controller.abort();
          }
        },
        controller.signal
      )
    ).rejects.toMatchObject({ name: 'AbortError' });
  });

  it('applies explicit FlowParameters including angled inflow and Re override', async () => {
    const mesh = createSampleWingMesh();
    const progressValues: number[] = [];

    const result = await runSteadyStateSimulation(
      mesh,
      '+x',
      FAST_TEST_PRESET,
      (fraction) => progressValues.push(fraction),
      undefined,
      {
        airspeed: 40,
        density: 1.0,
        reynoldsOverride: 1500,
        angleDeg: 10,
        domainScale: 1.0,
      }
    );

    expect(progressValues[progressValues.length - 1]).toBe(1);
    const { nx, ny, nz, vx, vy, vz, pressure } = result.flowField;
    expect([nx, ny, nz]).toEqual([28, 16, 16]);

    for (let i = 0; i < vx.length; i++) {
      expect(Number.isFinite(vx[i])).toBe(true);
      expect(Number.isFinite(vy[i])).toBe(true);
      expect(Number.isFinite(vz[i])).toBe(true);
      expect(Number.isFinite(pressure[i])).toBe(true);
    }

    // Check upstream boundary fluid cell carries tilted +Y velocity from angleDeg = 10
    const inletCellIdx = 0 + nx * (Math.floor(ny / 2) + ny * Math.floor(nz / 2));
    expect(result.voxelGrid.mask[inletCellIdx]).toBe(0);
    const rad = (10 * Math.PI) / 180;
    expect(vx[inletCellIdx]).toBeCloseTo(0.065 * Math.cos(rad), 4);
    expect(vy[inletCellIdx]).toBeCloseTo(0.065 * Math.sin(rad), 4);
  });

  it('expands worldBounds uniformly with domainScale while preserving preset grid dimensions', async () => {
    const mesh = createSampleWingMesh();
    const res1x = await runSteadyStateSimulation(
      mesh,
      '+x',
      FAST_TEST_PRESET,
      () => {},
      undefined,
      { airspeed: 25, density: 1.225, reynoldsOverride: null, angleDeg: 0, domainScale: 1.0 }
    );
    const res2_5x = await runSteadyStateSimulation(
      mesh,
      '+x',
      FAST_TEST_PRESET,
      () => {},
      undefined,
      { airspeed: 25, density: 1.225, reynoldsOverride: null, angleDeg: 0, domainScale: 2.5 }
    );

    expect([res2_5x.voxelGrid.nx, res2_5x.voxelGrid.ny, res2_5x.voxelGrid.nz]).toEqual(
      FAST_TEST_PRESET.gridDims
    );
    expect(res2_5x.voxelGrid.worldBounds).toBeDefined();
    expect(res1x.voxelGrid.worldBounds).toBeDefined();

    for (let axis = 0; axis < 3; axis++) {
      const span1x = res1x.voxelGrid.worldBounds!.max[axis] - res1x.voxelGrid.worldBounds!.min[axis];
      const span2_5x =
        res2_5x.voxelGrid.worldBounds!.max[axis] - res2_5x.voxelGrid.worldBounds!.min[axis];
      expect(span2_5x / span1x).toBeCloseTo(2.5, 5);
    }
  });

  it('applies modelRotation before voxelization without mutating original mesh positions', async () => {
    const mesh = createSampleWingMesh();
    const positionsSnapshot = new Float32Array(mesh.positions);

    const resUnrotated = await runSteadyStateSimulation(
      mesh,
      '+x',
      FAST_TEST_PRESET,
      () => {},
      undefined,
      DEFAULT_FLOW_PARAMETERS,
      [0, 0, 0]
    );

    const resRotated = await runSteadyStateSimulation(
      mesh,
      '+x',
      FAST_TEST_PRESET,
      () => {},
      undefined,
      DEFAULT_FLOW_PARAMETERS,
      [0, Math.PI / 2, 0]
    );

    // Original vertex buffer must never be mutated
    expect(mesh.positions).toEqual(positionsSnapshot);

    const origSpanX = resUnrotated.voxelGrid.boundsMax[0] - resUnrotated.voxelGrid.boundsMin[0];
    const origSpanY = resUnrotated.voxelGrid.boundsMax[1] - resUnrotated.voxelGrid.boundsMin[1];
    const origSpanZ = resUnrotated.voxelGrid.boundsMax[2] - resUnrotated.voxelGrid.boundsMin[2];

    const rotSpanX = resRotated.voxelGrid.boundsMax[0] - resRotated.voxelGrid.boundsMin[0];
    const rotSpanY = resRotated.voxelGrid.boundsMax[1] - resRotated.voxelGrid.boundsMin[1];
    const rotSpanZ = resRotated.voxelGrid.boundsMax[2] - resRotated.voxelGrid.boundsMin[2];

    // +90 deg around Y swaps X and Z spans while keeping Y span unchanged
    expect(rotSpanX).toBeCloseTo(origSpanZ, 4);
    expect(rotSpanY).toBeCloseTo(origSpanY, 4);
    expect(rotSpanZ).toBeCloseTo(origSpanX, 4);
    expect(resRotated.voxelGrid.mask).not.toEqual(resUnrotated.voxelGrid.mask);
  });
});
