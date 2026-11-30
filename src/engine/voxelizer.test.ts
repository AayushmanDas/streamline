import { describe, expect, it } from 'vitest';
import { rotatePositionsByEuler, voxelizeExternalMesh } from './voxelizer.js';

/**
 * Constructs a hollow unit cube [0, 1]^3 made of 12 triangles (2 per face).
 */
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
    // -Z face (z = 0)
    0, 3, 2,
    0, 2, 1,
    // +Z face (z = 1)
    4, 5, 6,
    4, 6, 7,
    // -X face (x = 0)
    0, 4, 7,
    0, 7, 3,
    // +X face (x = 1)
    1, 2, 6,
    1, 6, 5,
    // -Y face (y = 0)
    0, 1, 5,
    0, 5, 4,
    // +Y face (y = 1)
    3, 7, 6,
    3, 6, 2,
  ]);

  return { positions, indices };
}

function voxelAt(mask: Uint8Array, nx: number, ny: number, x: number, y: number, z: number): number {
  return mask[x + nx * (y + ny * z)];
}

/**
 * Constructs a hollow regular octahedron centered at the origin (8 non-axis-aligned triangles).
 */
function createHollowOctahedron(): { positions: Float32Array; indices: Uint32Array } {
  const positions = new Float32Array([
    1, 0, 0,   // 0: +X
    -1, 0, 0,  // 1: -X
    0, 1, 0,   // 2: +Y
    0, -1, 0,  // 3: -Y
    0, 0, 1,   // 4: +Z
    0, 0, -1,  // 5: -Z
  ]);

  const indices = new Uint32Array([
    0, 2, 4,
    2, 1, 4,
    1, 3, 4,
    3, 0, 4,
    2, 0, 5,
    1, 2, 5,
    3, 1, 5,
    0, 3, 5,
  ]);

  return { positions, indices };
}

describe('voxelizeExternalMesh', () => {
  it('voxelizes a hollow unit cube on a [32, 32, 32] grid and seals its interior', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, [32, 32, 32]);

    expect(grid.nx).toBe(32);
    expect(grid.ny).toBe(32);
    expect(grid.nz).toBe(32);
    expect(grid.mask.length).toBe(32 * 32 * 32);

    // 1. Corner voxel (0, 0, 0) is fluid (0).
    expect(voxelAt(grid.mask, 32, 32, 0, 0, 0)).toBe(0);

    // 2. Center voxel (16, 16, 16) is solid (1), proving the hollow interior was sealed.
    expect(voxelAt(grid.mask, 32, 32, 16, 16, 16)).toBe(1);

    // 3. Solid voxel count is strictly between 0 and 32 * 32 * 32.
    let solidCount = 0;
    for (let i = 0; i < grid.mask.length; i++) {
      const value = grid.mask[i];
      expect(value === 0 || value === 1).toBe(true);
      solidCount += value;
    }
    expect(solidCount).toBeGreaterThan(0);
    expect(solidCount).toBeLessThan(32 * 32 * 32);
  });

  it('seals non-axis-aligned meshes (octahedron) without over-filling AABB corners', () => {
    const { positions, indices } = createHollowOctahedron();
    const grid = voxelizeExternalMesh(positions, indices, [32, 32, 32]);

    // Inside octahedron should be sealed solid.
    expect(voxelAt(grid.mask, 32, 32, 16, 16, 16)).toBe(1);

    // Inside mesh AABB [10.4, 21.6]^3, but outside the slanted octahedron faces -> must stay fluid (0).
    expect(voxelAt(grid.mask, 32, 32, 11, 11, 11)).toBe(0);
    expect(voxelAt(grid.mask, 32, 32, 20, 20, 20)).toBe(0);
    expect(voxelAt(grid.mask, 32, 32, 0, 0, 0)).toBe(0);
  });

  it('produces deterministic output, preserves input buffers, and handles anisotropic grids', () => {
    const { positions, indices } = createHollowUnitCube();
    const positionsSnapshot = new Float32Array(positions);

    const gridA = voxelizeExternalMesh(positions, indices, [48, 24, 16]);
    const gridB = voxelizeExternalMesh(positions, indices, [48, 24, 16]);

    expect(positions).toEqual(positionsSnapshot);
    expect(gridA.mask).toEqual(gridB.mask);
    expect(gridA.boundsMin).toEqual([0, 0, 0]);
    expect(gridA.boundsMax).toEqual([1, 1, 1]);
    expect(voxelAt(gridA.mask, 48, 24, 0, 0, 0)).toBe(0);
    expect(voxelAt(gridA.mask, 48, 24, 24, 12, 8)).toBe(1);
  });

  it('returns an all-fluid mask for an empty mesh', () => {
    const grid = voxelizeExternalMesh(new Float32Array(0), new Uint32Array(0), [8, 8, 8]);
    expect(grid.mask.length).toBe(512);
    expect(grid.mask.every((v) => v === 0)).toBe(true);
    expect(grid.boundsMin).toEqual([0, 0, 0]);
    expect(grid.boundsMax).toEqual([0, 0, 0]);
  });

  it('expands worldBounds uniformly by domainScale while keeping grid dimensions fixed', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid1x = voxelizeExternalMesh(positions, indices, [60, 40, 40], 0.35, 1.0);
    const grid2_5x = voxelizeExternalMesh(positions, indices, [60, 40, 40], 0.35, 2.5);
    const grid3x = voxelizeExternalMesh(positions, indices, [60, 40, 40], 0.35, 3.0);

    expect([grid2_5x.nx, grid2_5x.ny, grid2_5x.nz]).toEqual([60, 40, 40]);
    expect([grid3x.nx, grid3x.ny, grid3x.nz]).toEqual([60, 40, 40]);
    expect(grid2_5x.mask.length).toBe(grid1x.mask.length);
    expect(grid2_5x.domainScale).toBe(2.5);
    expect(grid2_5x.modelScaleFraction).toBeCloseTo(0.35 / 2.5, 6);

    for (let axis = 0; axis < 3; axis++) {
      const span1x = grid1x.worldBounds.max[axis] - grid1x.worldBounds.min[axis];
      const span2_5x = grid2_5x.worldBounds.max[axis] - grid2_5x.worldBounds.min[axis];
      const span3x = grid3x.worldBounds.max[axis] - grid3x.worldBounds.min[axis];
      expect(span2_5x / span1x).toBeCloseTo(2.5, 5);
      expect(span3x / span1x).toBeCloseTo(3.0, 5);

      const center1x = 0.5 * (grid1x.worldBounds.min[axis] + grid1x.worldBounds.max[axis]);
      const center3x = 0.5 * (grid3x.worldBounds.min[axis] + grid3x.worldBounds.max[axis]);
      const meshCenter = 0.5 * (grid1x.boundsMin[axis] + grid1x.boundsMax[axis]);
      expect(center3x - meshCenter).toBeCloseTo(3.0 * (center1x - meshCenter), 5);
    }

    // Obstacle occupies fewer voxels inside the fixed grid when tunnel scale increases
    const solid1x = grid1x.mask.reduce((acc, v) => acc + v, 0);
    const solid3x = grid3x.mask.reduce((acc, v) => acc + v, 0);
    expect(solid3x).toBeGreaterThan(0);
    expect(solid3x).toBeLessThan(solid1x);
  });

  it('shifts model center slightly downstream along flow axis for extra upstream lead-in', () => {
    const { positions, indices } = createHollowUnitCube();
    const gridPlusX = voxelizeExternalMesh(positions, indices, [100, 40, 40], 0.35, 1.0, '+x');
    const gridMinusX = voxelizeExternalMesh(positions, indices, [100, 40, 40], 0.35, 1.0, '-x');

    // +x shifts model center downstream (+6% -> x = 56), leaving extra open lead-in at low X
    expect(gridPlusX.gridCenter[0]).toBeCloseTo(56, 5);
    expect(gridPlusX.gridCenter[1]).toBeCloseTo(20, 5);
    expect(gridPlusX.gridCenter[2]).toBeCloseTo(20, 5);
    // -x shifts model center downstream toward -x (44), leaving extra lead-in at high X
    expect(gridMinusX.gridCenter[0]).toBeCloseTo(44, 5);

    let minSolidX = 100;
    let maxSolidX = -1;
    for (let x = 0; x < 100; x++) {
      if (voxelAt(gridPlusX.mask, 100, 40, x, 20, 20) === 1) {
        if (x < minSolidX) minSolidX = x;
        if (x > maxSolidX) maxSolidX = x;
      }
    }
    const upstreamGap = minSolidX;
    const downstreamGap = 99 - maxSolidX;
    expect(upstreamGap).toBeGreaterThan(downstreamGap);
  });

  it('rotates cloned vertex positions by Euler XYZ around 90 degrees without mutating the source', () => {
    const src = new Float32Array([2, 1, 0, -2, -1, 0]);
    const snapshot = new Float32Array(src);

    // +90 deg around Z maps (x, y, z) -> (-y, x, z)
    const rotated = rotatePositionsByEuler(src, [0, 0, Math.PI / 2]);

    expect(src).toEqual(snapshot);
    expect(rotated).not.toBe(src);
    expect(rotated[0]).toBeCloseTo(-1, 5);
    expect(rotated[1]).toBeCloseTo(2, 5);
    expect(rotated[2]).toBeCloseTo(0, 5);
    expect(rotated[3]).toBeCloseTo(1, 5);
    expect(rotated[4]).toBeCloseTo(-2, 5);
    expect(rotated[5]).toBeCloseTo(0, 5);
  });
});
