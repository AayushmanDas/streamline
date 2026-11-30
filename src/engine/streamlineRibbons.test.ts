import { describe, expect, it } from 'vitest';
import { CpuLbmSolver, type FlowField, type WindDirection } from './lbmSolver.js';
import { worldToGrid } from './streamlineAdvection.js';
import { buildContinuousStreamlineRibbons } from './streamlineRibbons.js';
import { voxelizeExternalMesh, type VoxelGrid } from './voxelizer.js';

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

function assertAllFinite(arr: ArrayLike<number>): void {
  for (let i = 0; i < arr.length; i++) {
    expect(Number.isFinite(arr[i])).toBe(true);
  }
}

describe('buildContinuousStreamlineRibbons', () => {
  it('generates valid, NaN-free continuous ribbons with unit tangents on a [24, 16, 16] cube case', () => {
    const cube = createHollowUnitCube();
    const voxelGrid = voxelizeExternalMesh(cube.positions, cube.indices, [24, 16, 16], 0.35);

    const solver = new CpuLbmSolver(voxelGrid, { direction: '+x', inletSpeed: 0.08, tau: 0.65 });
    solver.stepBatch(120);
    const flow = solver.extractFlowField();

    const data = buildContinuousStreamlineRibbons(flow, voxelGrid, '+x', 120);

    expect(data.streamlineCount).toBeGreaterThan(0);
    expect(data.streamlineCount).toBeLessThanOrEqual(120);

    expect(data.positions.length).toBeGreaterThan(0);
    expect(data.positions.length % 6).toBe(0); // 2 vertices per polyline sample * 3 components

    const numVerts = data.positions.length / 3;
    expect(data.tangents.length).toBe(numVerts * 3);
    expect(data.colors.length).toBe(numVerts * 3);
    expect(data.ribbonMeta.length).toBe(numVerts * 4);
    expect(data.revealProgress.length).toBe(numVerts);
    expect(data.indices.length).toBeGreaterThan(0);
    expect(data.indices.length % 6).toBe(0);

    assertAllFinite(data.positions);
    assertAllFinite(data.tangents);
    assertAllFinite(data.colors);
    assertAllFinite(data.ribbonMeta);
    assertAllFinite(data.revealProgress);

    // Every tangent must be unit-length and edge pairs must share tangent with +/-1 side
    for (let v = 0; v < numVerts; v++) {
      const tBase = v * 3;
      const len = Math.hypot(
        data.tangents[tBase],
        data.tangents[tBase + 1],
        data.tangents[tBase + 2]
      );
      expect(len).toBeCloseTo(1.0, 5);

      const mBase = v * 4;
      const arcLen = data.ribbonMeta[mBase];
      const side = data.ribbonMeta[mBase + 1];
      const seedPhase = data.ribbonMeta[mBase + 2];
      const fadeEnd = data.ribbonMeta[mBase + 3];

      expect(arcLen).toBeGreaterThanOrEqual(0);
      expect(side).toBe(v % 2 === 0 ? -1 : 1);
      expect(seedPhase).toBeGreaterThanOrEqual(0);
      expect(seedPhase).toBeLessThan(Math.PI * 2);
      expect(fadeEnd).toBeGreaterThanOrEqual(0);
      expect(fadeEnd).toBeLessThanOrEqual(1);

      const prog = data.revealProgress[v];
      expect(prog).toBeGreaterThanOrEqual(0);
      expect(prog).toBeLessThanOrEqual(1);
      if (v % 2 === 1) {
        expect(prog).toBe(data.revealProgress[v - 1]);
      }

      const cBase = v * 3;
      for (let c = 0; c < 3; c++) {
        expect(data.colors[cBase + c]).toBeGreaterThanOrEqual(0);
        expect(data.colors[cBase + c]).toBeLessThanOrEqual(1);
      }
    }

    // All indices must point inside vertex range and preserve upstream->downstream revealProgress
    expect(data.revealProgress[0]).toBe(0);
    expect(data.revealProgress[numVerts - 1]).toBe(1);
    for (let i = 0; i < data.indices.length; i += 3) {
      const i0 = data.indices[i];
      const i1 = data.indices[i + 1];
      const i2 = data.indices[i + 2];
      expect(i0).toBeGreaterThanOrEqual(0);
      expect(i0).toBeLessThan(numVerts);
      expect(i1).toBeGreaterThanOrEqual(0);
      expect(i1).toBeLessThan(numVerts);
      expect(i2).toBeGreaterThanOrEqual(0);
      expect(i2).toBeLessThan(numVerts);
      expect(data.revealProgress[i2]).toBeGreaterThanOrEqual(data.revealProgress[i0]);
    }

    // Output must be strictly deterministic across repeated invocations
    const repeat = buildContinuousStreamlineRibbons(flow, voxelGrid, '+x', 120);
    expect(repeat.streamlineCount).toBe(data.streamlineCount);
    expect(repeat.positions).toEqual(data.positions);
    expect(repeat.tangents).toEqual(data.tangents);
    expect(repeat.revealProgress).toEqual(data.revealProgress);
    expect(repeat.indices).toEqual(data.indices);
  });

  it('supports negative and transverse wind directions', () => {
    const cube = createHollowUnitCube();
    const directions: WindDirection[] = ['-x', '+y', '-z'];

    for (const dir of directions) {
      const dims: [number, number, number] =
        dir === '+y' ? [16, 24, 16] : dir === '-z' ? [16, 16, 24] : [24, 16, 16];
      const voxelGrid = voxelizeExternalMesh(cube.positions, cube.indices, dims, 0.35);
      const solver = new CpuLbmSolver(voxelGrid, { direction: dir, inletSpeed: 0.08, tau: 0.65 });
      solver.stepBatch(60);
      const flow = solver.extractFlowField();

      const data = buildContinuousStreamlineRibbons(flow, voxelGrid, dir, 80);
      expect(data.streamlineCount).toBeGreaterThan(0);
      expect(data.positions.length).toBeGreaterThan(0);
      assertAllFinite(data.positions);
      assertAllFinite(data.tangents);
    }
  });

  it('localizes all streamlines strictly inside the tight obstacle and wake envelope without far-field clutter', () => {
    const nx = 64;
    const ny = 36;
    const nz = 36;
    const total = nx * ny * nz;
    const mask = new Uint8Array(total);
    const vx = new Float32Array(total);
    const vy = new Float32Array(total);
    const vz = new Float32Array(total);
    const pressure = new Float32Array(total);

    const obsMinX = 28;
    const obsMaxX = 35; // obsLen = 8
    const obsMinY = 16;
    const obsMaxY = 19; // spanY = 4
    const obsMinZ = 12;
    const obsMaxZ = 23; // spanZ = 12

    const strideZ = nx * ny;
    for (let z = obsMinZ; z <= obsMaxZ; z++) {
      for (let y = obsMinY; y <= obsMaxY; y++) {
        for (let x = obsMinX; x <= obsMaxX; x++) {
          mask[x + nx * y + strideZ * z] = 1;
        }
      }
    }

    const voxelGrid: VoxelGrid = {
      nx,
      ny,
      nz,
      mask,
      boundsMin: [obsMinX, obsMinY, obsMinZ],
      boundsMax: [obsMaxX, obsMaxY, obsMaxZ],
    };
    const gridPos: [number, number, number] = [0, 0, 0];

    for (const dir of ['+x', '-x'] as const) {
      const sign = dir === '+x' ? 1 : -1;
      for (let z = 0; z < nz; z++) {
        for (let y = 0; y < ny; y++) {
          for (let x = 0; x < nx; x++) {
            const idx = x + nx * y + strideZ * z;
            if (mask[idx] === 0) {
              vx[idx] = 0.08 * sign;
              // Gentle deflection + wavy perturbation to exercise Laplacian smoothing
              vy[idx] = 0.01 * Math.sin(x * 0.6);
              vz[idx] = 0;
              pressure[idx] = Math.max(-1, Math.min(1, 0.25 * Math.cos(x * 0.5)));
            } else {
              vx[idx] = 0;
              vy[idx] = 0;
              vz[idx] = 0;
              pressure[idx] = 0;
            }
          }
        }
      }

      const flow: FlowField = { nx, ny, nz, vx, vy, vz, pressure };
      const data = buildContinuousStreamlineRibbons(flow, voxelGrid, dir, 200);
      expect(data.streamlineCount).toBeGreaterThan(0);

      // Expected wake-extended envelope from spec:
      // upMargin = max(6, round(8 * 0.5)) = 6; downMargin = max(22, round(8 * 3.0)) = 24
      // transverse pad = max(5, 0.175 * span) = 5
      const expectedMinX = dir === '+x' ? obsMinX - 6 : obsMinX - 24; // 22 for +x, 4 for -x
      const expectedMaxX = dir === '+x' ? obsMaxX + 24 : obsMaxX + 6; // 59 for +x, 41 for -x
      const expectedMinY = obsMinY - 5; // 11
      const expectedMaxY = obsMaxY + 5; // 24
      const expectedMinZ = obsMinZ - 5; // 7
      const expectedMaxZ = obsMaxZ + 5; // 28

      let minGx = Infinity;
      let maxGx = -Infinity;
      let minGy = Infinity;
      let maxGy = -Infinity;
      let minGz = Infinity;
      let maxGz = -Infinity;
      let minFade = Infinity;
      let maxFade = -Infinity;

      const numVerts = data.positions.length / 3;
      for (let v = 0; v < numVerts; v++) {
        const pBase = v * 3;
        worldToGrid(
          data.positions[pBase],
          data.positions[pBase + 1],
          data.positions[pBase + 2],
          nx,
          ny,
          nz,
          gridPos
        );
        if (gridPos[0] < minGx) minGx = gridPos[0];
        if (gridPos[0] > maxGx) maxGx = gridPos[0];
        if (gridPos[1] < minGy) minGy = gridPos[1];
        if (gridPos[1] > maxGy) maxGy = gridPos[1];
        if (gridPos[2] < minGz) minGz = gridPos[2];
        if (gridPos[2] > maxGz) maxGz = gridPos[2];

        const fade = data.ribbonMeta[v * 4 + 3];
        if (fade < minFade) minFade = fade;
        if (fade > maxFade) maxFade = fade;
      }

      expect(minGx).toBeGreaterThanOrEqual(expectedMinX - 1e-4);
      expect(maxGx).toBeLessThanOrEqual(expectedMaxX + 1e-4);
      expect(minGy).toBeGreaterThanOrEqual(expectedMinY - 1e-4);
      expect(maxGy).toBeLessThanOrEqual(expectedMaxY + 1e-4);
      expect(minGz).toBeGreaterThanOrEqual(expectedMinZ - 1e-4);
      expect(maxGz).toBeLessThanOrEqual(expectedMaxZ + 1e-4);

      if (dir === '+x') {
        expect(maxGx).toBeGreaterThan(obsMaxX + 20);
      } else {
        expect(minGx).toBeLessThan(obsMinX - 20);
      }

      // Verify both ends taper to 0 and interior reaches full 1.0 visibility
      expect(minFade).toBeCloseTo(0, 5);
      expect(maxFade).toBeCloseTo(1, 5);
    }
  });

  it('expands ribbon world-space extents smoothly when voxelGrid uses domainScale > 1', () => {
    const cube = createHollowUnitCube();
    const grid1x = voxelizeExternalMesh(cube.positions, cube.indices, [48, 28, 28], 0.35, 1.0);
    const grid2_5x = voxelizeExternalMesh(cube.positions, cube.indices, [48, 28, 28], 0.35, 2.5);

    const solver1x = new CpuLbmSolver(grid1x, { direction: '+x', inletSpeed: 0.08, tau: 0.65 });
    solver1x.stepBatch(60);
    const ribbons1x = buildContinuousStreamlineRibbons(solver1x.extractFlowField(), grid1x, '+x', 80);

    const solver2_5x = new CpuLbmSolver(grid2_5x, { direction: '+x', inletSpeed: 0.08, tau: 0.65 });
    solver2_5x.stepBatch(60);
    const ribbons2_5x = buildContinuousStreamlineRibbons(
      solver2_5x.extractFlowField(),
      grid2_5x,
      '+x',
      80
    );

    const maxWorldSpanX = (positions: Float32Array): number => {
      let minX = Infinity;
      let maxX = -Infinity;
      for (let i = 0; i < positions.length; i += 3) {
        if (positions[i] < minX) minX = positions[i];
        if (positions[i] > maxX) maxX = positions[i];
      }
      return maxX - minX;
    };

    expect(ribbons2_5x.streamlineCount).toBeGreaterThan(0);
    assertAllFinite(ribbons2_5x.positions);
    expect(maxWorldSpanX(ribbons2_5x.positions)).toBeGreaterThan(maxWorldSpanX(ribbons1x.positions) * 1.5);
  });
});
