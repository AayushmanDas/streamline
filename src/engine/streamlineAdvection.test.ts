import { describe, expect, it } from 'vitest';
import { voxelizeExternalMesh, type VoxelGrid } from './voxelizer.js';
import { CpuLbmSolver, type FlowField } from './lbmSolver.js';
import {
  StreamlineSystem,
  gridToWorld,
  worldToGrid,
  pressureToRgb,
  sampleFlow,
  type FlowSample,
} from './streamlineAdvection.js';

function createHollowUnitCube(): { positions: Float32Array; indices: Uint32Array } {
  const positions = new Float32Array([
    0, 0, 0, // 0
    1, 0, 0, // 1
    1, 1, 0, // 2
    0, 1, 0, // 3
    0, 0, 1, // 4
    1, 0, 1, // 5
    1, 1, 1, // 6
    0, 1, 1, // 7
  ]);

  const indices = new Uint32Array([
    0, 3, 2, 0, 2, 1, // -Z
    4, 5, 6, 4, 6, 7, // +Z
    0, 4, 7, 0, 7, 3, // -X
    1, 2, 6, 1, 6, 5, // +X
    0, 1, 5, 0, 5, 4, // -Y
    3, 7, 6, 3, 6, 2, // +Y
  ]);

  return { positions, indices };
}

function createUniformFlow(
  nx: number,
  ny: number,
  nz: number,
  vxVal: number,
  vyVal: number,
  vzVal: number,
  pressureVal = 0
): { flow: FlowField; grid: VoxelGrid } {
  const total = nx * ny * nz;
  const vx = new Float32Array(total).fill(vxVal);
  const vy = new Float32Array(total).fill(vyVal);
  const vz = new Float32Array(total).fill(vzVal);
  const pressure = new Float32Array(total).fill(pressureVal);
  const mask = new Uint8Array(total);

  return {
    flow: { nx, ny, nz, vx, vy, vz, pressure },
    grid: {
      nx,
      ny,
      nz,
      mask,
      boundsMin: [0, 0, 0],
      boundsMax: [0, 0, 0],
    },
  };
}

describe('pressureToRgb', () => {
  it('maps low pressure to blue, ambient to green, and stagnation to red', () => {
    const rgb: [number, number, number] = [0, 0, 0];

    pressureToRgb(-1.0, rgb);
    expect(rgb[2]).toBeGreaterThan(rgb[1]);
    expect(rgb[2]).toBeGreaterThan(rgb[0]);
    expect(rgb[2]).toBeCloseTo(1.0, 5);

    // Clamping below -1
    const rgbLowClamp: [number, number, number] = [0, 0, 0];
    pressureToRgb(-3.5, rgbLowClamp);
    expect(rgbLowClamp).toEqual(rgb);

    pressureToRgb(0.0, rgb);
    expect(rgb[1]).toBeGreaterThan(rgb[0]);
    expect(rgb[1]).toBeGreaterThan(rgb[2]);
    expect(rgb[1]).toBeCloseTo(0.88, 5);

    pressureToRgb(1.0, rgb);
    expect(rgb[0]).toBeGreaterThan(rgb[1]);
    expect(rgb[0]).toBeGreaterThan(rgb[2]);
    expect(rgb[0]).toBeCloseTo(1.0, 5);

    // Clamping above +1
    const rgbHighClamp: [number, number, number] = [0, 0, 0];
    pressureToRgb(4.2, rgbHighClamp);
    expect(rgbHighClamp).toEqual(rgb);
  });

  it('interpolates intermediate stops smoothly', () => {
    const rgb: [number, number, number] = [0, 0, 0];
    pressureToRgb(-0.45, rgb);
    expect(rgb[0]).toBeCloseTo(0.0, 5);
    expect(rgb[1]).toBeCloseTo(0.85, 5);
    expect(rgb[2]).toBeCloseTo(0.95, 5);

    pressureToRgb(0.45, rgb);
    expect(rgb[0]).toBeCloseTo(1.0, 5);
    expect(rgb[1]).toBeCloseTo(0.82, 5);
    expect(rgb[2]).toBeCloseTo(0.06, 5);
  });
});

describe('gridToWorld and worldToGrid', () => {
  it('aligns obstacle longest axis (minDim * 0.35 voxels) to 2.0 world units centered at origin', () => {
    const nx = 48;
    const ny = 24;
    const nz = 24;
    const world: [number, number, number] = [0, 0, 0];
    const grid: [number, number, number] = [0, 0, 0];

    gridToWorld(nx / 2, ny / 2, nz / 2, nx, ny, nz, world);
    expect(world[0]).toBeCloseTo(0, 6);
    expect(world[1]).toBeCloseTo(0, 6);
    expect(world[2]).toBeCloseTo(0, 6);

    const modelHalfVoxels = (Math.min(nx, ny, nz) * 0.35) / 2;
    gridToWorld(nx / 2 - modelHalfVoxels, ny / 2, nz / 2, nx, ny, nz, world);
    expect(world[0]).toBeCloseTo(-1.0, 6);

    gridToWorld(nx / 2 + modelHalfVoxels, ny / 2, nz / 2, nx, ny, nz, world);
    expect(world[0]).toBeCloseTo(1.0, 6);

    worldToGrid(world[0], world[1], world[2], nx, ny, nz, grid);
    expect(grid[0]).toBeCloseTo(nx / 2 + modelHalfVoxels, 6);
    expect(grid[1]).toBeCloseTo(ny / 2, 6);
    expect(grid[2]).toBeCloseTo(nz / 2, 6);
  });
});

describe('sampleFlow', () => {
  it('performs trilinear interpolation and invalidates out-of-bounds or solid voxels', () => {
    const nx = 4;
    const ny = 4;
    const nz = 4;
    const { flow, grid } = createUniformFlow(nx, ny, nz, 0.0, 0.0, 0.0, 0.0);

    // Put a linear ramp vx = x * 0.1 + y * 0.2 and pressure = z * 0.25
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const idx = x + nx * (y + ny * z);
          flow.vx[idx] = x * 0.1 + y * 0.2;
          flow.pressure[idx] = z * 0.25;
        }
      }
    }
    // Mark voxel (2, 2, 2) as solid
    grid.mask[2 + nx * (2 + ny * 2)] = 1;

    const sample: FlowSample = { vx: 0, vy: 0, vz: 0, pressure: 0, valid: false };

    sampleFlow(flow, grid.mask, 0.5, 1.5, 1.0, sample);
    expect(sample.valid).toBe(true);
    expect(sample.vx).toBeCloseTo(0.5 * 0.1 + 1.5 * 0.2, 5);
    expect(sample.pressure).toBeCloseTo(0.25, 5);

    // Out-of-bounds check
    sampleFlow(flow, grid.mask, -0.01, 1.0, 1.0, sample);
    expect(sample.valid).toBe(false);
    expect(sample.vx).toBe(0);

    sampleFlow(flow, grid.mask, 3.01, 1.0, 1.0, sample);
    expect(sample.valid).toBe(false);

    // Nearest voxel solid check
    sampleFlow(flow, grid.mask, 2.1, 1.9, 2.2, sample);
    expect(sample.valid).toBe(false);
    expect(sample.vx).toBe(0);
    expect(sample.vy).toBe(0);
    expect(sample.vz).toBe(0);
  });
});

describe('StreamlineSystem', () => {
  it('advances particles along uniform +x flow with no NaNs and no stretched respawn segments', () => {
    const nx = 24;
    const ny = 16;
    const nz = 16;
    const { flow, grid } = createUniformFlow(nx, ny, nz, 0.08, 0, 0, 0);

    const numParticles = 200;
    const trailLength = 24;
    const system = new StreamlineSystem(flow, grid, '+x', {
      numParticles,
      trailLength,
      speedMultiplier: 1.0,
      seed: 123,
    });

    // Pause support: dtSeconds <= 0 must return without advancing
    const initBuf = system.step(0);
    const snapshotInit = new Float32Array(initBuf.segmentPositions);
    const pausedBuf = system.step(-0.02);
    expect(pausedBuf.segmentPositions).toEqual(snapshotInit);

    const segmentsPerParticle = trailLength - 1;
    expect(pausedBuf.activeSegments).toBe(numParticles * segmentsPerParticle);
    expect(pausedBuf.segmentPositions.length).toBe(numParticles * segmentsPerParticle * 2 * 3);
    expect(pausedBuf.segmentColors.length).toBe(numParticles * segmentsPerParticle * 2 * 4);

    // Compute world-space limit equivalent to 2.0 voxels
    const g0: [number, number, number] = [0, 0, 0];
    const g1: [number, number, number] = [0, 0, 0];
    let totalPositiveAdvance = 0;
    let nonZeroSegments = 0;
    let maxSegmentGridLength = 0;
    let nonFiniteFound = false;
    let negativeDxFound = false;

    // Run 220 frames (long enough for full tunnel transits and multiple respawns)
    for (let stepIdx = 0; stepIdx < 220; stepIdx++) {
      const buffers = system.step(0.016);
      const pos = buffers.segmentPositions;
      const col = buffers.segmentColors;

      for (let i = 0; i < pos.length; i++) {
        if (!Number.isFinite(pos[i])) nonFiniteFound = true;
      }
      for (let i = 0; i < col.length; i++) {
        if (!Number.isFinite(col[i])) nonFiniteFound = true;
      }

      for (let s = 0; s < buffers.activeSegments; s++) {
        const pOff = s * 6;
        worldToGrid(pos[pOff], pos[pOff + 1], pos[pOff + 2], nx, ny, nz, g0);
        worldToGrid(pos[pOff + 3], pos[pOff + 4], pos[pOff + 5], nx, ny, nz, g1);

        const dx = g1[0] - g0[0];
        const dy = g1[1] - g0[1];
        const dz = g1[2] - g0[2];
        const segLen = Math.hypot(dx, dy, dz);

        if (segLen > maxSegmentGridLength) {
          maxSegmentGridLength = segLen;
        }

        if (segLen > 1e-5) {
          nonZeroSegments++;
          if (dx <= 0) negativeDxFound = true;
          totalPositiveAdvance += dx;
        }
      }
    }

    expect(nonFiniteFound).toBe(false);
    expect(negativeDxFound).toBe(false);
    expect(nonZeroSegments).toBeGreaterThan(0);
    expect(totalPositiveAdvance).toBeGreaterThan(0);
    expect(maxSegmentGridLength).toBeGreaterThan(0.05);
    expect(maxSegmentGridLength).toBeLessThanOrEqual(2.0);

    // Verify determinism on reset()
    system.reset();
    const afterReset = new Float32Array(system.step(0.016).segmentPositions);
    system.reset();
    const afterSecondReset = system.step(0.016).segmentPositions;
    expect(afterSecondReset).toEqual(afterReset);
  });

  it('deflects streamlines around a voxelized obstacle without accumulating inside solid cells', () => {
    const dims: [number, number, number] = [24, 16, 16];
    const [nx, ny, nz] = dims;
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, dims, 0.35);

    const solver = new CpuLbmSolver(grid, { direction: '+x', inletSpeed: 0.08 });
    solver.stepBatch(120);
    const flow = solver.extractFlowField();

    const numParticles = 400;
    const trailLength = 24;
    const system = new StreamlineSystem(flow, grid, '+x', {
      numParticles,
      trailLength,
      speedMultiplier: 1.0,
      seed: 42,
    });

    const g0: [number, number, number] = [0, 0, 0];
    const g1: [number, number, number] = [0, 0, 0];

    let maxLateralSpread = 0;
    let downstreamProgressCount = 0;
    let sawHighPressureColor = false;
    let nonFiniteFound = false;
    let solidVertexFound = false;
    let maxSegLen = 0;

    for (let stepIdx = 0; stepIdx < 160; stepIdx++) {
      const buffers = system.step(0.025);
      const pos = buffers.segmentPositions;
      const col = buffers.segmentColors;

      for (let i = 0; i < pos.length; i++) {
        if (!Number.isFinite(pos[i])) nonFiniteFound = true;
      }

      if (stepIdx >= 40) {
        for (let p = 0; p < numParticles; p++) {
          const segBase = p * (trailLength - 1);
          let minY = Infinity;
          let maxY = -Infinity;
          let minZ = Infinity;
          let maxZ = -Infinity;

          for (let k = 0; k < trailLength - 1; k++) {
            const segIdx = segBase + k;
            const pOff = segIdx * 6;
            const cOff = segIdx * 8;

            worldToGrid(pos[pOff], pos[pOff + 1], pos[pOff + 2], nx, ny, nz, g0);
            worldToGrid(pos[pOff + 3], pos[pOff + 4], pos[pOff + 5], nx, ny, nz, g1);

            // No vertex inside solid voxels
            const n0x = Math.round(g0[0]);
            const n0y = Math.round(g0[1]);
            const n0z = Math.round(g0[2]);
            const n1x = Math.round(g1[0]);
            const n1y = Math.round(g1[1]);
            const n1z = Math.round(g1[2]);
            if (grid.mask[n0x + nx * (n0y + ny * n0z)] !== 0) solidVertexFound = true;
            if (grid.mask[n1x + nx * (n1y + ny * n1z)] !== 0) solidVertexFound = true;

            const segLen = Math.hypot(g1[0] - g0[0], g1[1] - g0[1], g1[2] - g0[2]);
            if (segLen > maxSegLen) maxSegLen = segLen;

            if (g1[1] < minY) minY = g1[1];
            if (g1[1] > maxY) maxY = g1[1];
            if (g1[2] < minZ) minZ = g1[2];
            if (g1[2] > maxZ) maxZ = g1[2];

            // Warm stagnation hue (red > green or strong amber) should appear on approaching trails
            if (col[cOff + 4] > 0.7 && col[cOff + 6] < 0.25) {
              sawHighPressureColor = true;
            }
          }

          const spread = Math.max(maxY - minY, maxZ - minZ);
          if (spread > maxLateralSpread) {
            maxLateralSpread = spread;
          }

          // Head vertex past the midpoint of the tunnel confirms streamlines wrap past the obstacle
          const headOff = (segBase + trailLength - 2) * 6 + 3;
          worldToGrid(pos[headOff], pos[headOff + 1], pos[headOff + 2], nx, ny, nz, g1);
          if (g1[0] > nx * 0.65) {
            downstreamProgressCount++;
          }
        }
      }
    }

    expect(nonFiniteFound).toBe(false);
    expect(solidVertexFound).toBe(false);
    expect(maxSegLen).toBeLessThanOrEqual(2.0);
    expect(maxLateralSpread).toBeGreaterThan(0.1);
    expect(downstreamProgressCount).toBeGreaterThan(100);
    expect(sawHighPressureColor).toBe(true);
  });
});
