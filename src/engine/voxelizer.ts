import { Euler, Matrix4 } from 'three';

export type VoxelFlowDirection = '+x' | '-x' | '+y' | '-y' | '+z' | '-z';

export interface WorldBounds {
  min: [number, number, number];
  max: [number, number, number];
}

export interface VoxelGrid {
  nx: number;
  ny: number;
  nz: number;
  /** Flat array of size nx * ny * nz. 1 = solid obstacle, 0 = fluid. Index = x + nx * (y + ny * z). */
  mask: Uint8Array;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  /** Model origin inside continuous grid coordinates [0, nx) x [0, ny) x [0, nz) */
  gridCenter?: [number, number, number];
  /** Virtual wind-tunnel world-space bounding box */
  worldBounds?: WorldBounds;
  /** Uniform virtual tunnel domain scale multiplier (1.0 = 100%, up to 3.0 = 300%) */
  domainScale?: number;
  /** Effective model-to-grid fraction (`modelScaleFraction / domainScale`) */
  modelScaleFraction?: number;
}

export interface VoxelizedGrid extends VoxelGrid {
  gridCenter: [number, number, number];
  worldBounds: WorldBounds;
  domainScale: number;
  modelScaleFraction: number;
}

/**
 * Applies a Three.js `'XYZ'` Euler rotation matrix to a cloned copy of `positions`
 * without mutating the input buffer.
 */
export function rotatePositionsByEuler(
  positions: Float32Array,
  rotation: readonly [number, number, number]
): Float32Array {
  const [rx, ry, rz] = rotation;
  if (rx === 0 && ry === 0 && rz === 0) {
    return positions;
  }

  const rotated = new Float32Array(positions);
  const mat = new Matrix4().makeRotationFromEuler(new Euler(rx, ry, rz, 'XYZ'));
  const m = mat.elements;

  for (let i = 0; i + 2 < rotated.length; i += 3) {
    const x = rotated[i];
    const y = rotated[i + 1];
    const z = rotated[i + 2];
    rotated[i] = m[0] * x + m[4] * y + m[8] * z;
    rotated[i + 1] = m[1] * x + m[5] * y + m[9] * z;
    rotated[i + 2] = m[2] * x + m[6] * y + m[10] * z;
  }

  return rotated;
}

const VOXEL_EMPTY = 0;
const VOXEL_SOLID = 1;
const VOXEL_SURFACE = 2;
const VOXEL_EXTERIOR = 3;

const HALF_VOXEL = 0.5;

interface TriangleData {
  v0x: number;
  v0y: number;
  v0z: number;
  v1x: number;
  v1y: number;
  v1z: number;
  v2x: number;
  v2y: number;
  v2z: number;
  e0x: number;
  e0y: number;
  e0z: number;
  e1x: number;
  e1y: number;
  e1z: number;
  e2x: number;
  e2y: number;
  e2z: number;
  fe0x: number;
  fe0y: number;
  fe0z: number;
  fe1x: number;
  fe1y: number;
  fe1z: number;
  fe2x: number;
  fe2y: number;
  fe2z: number;
  nx: number;
  ny: number;
  nz: number;
  fnx: number;
  fny: number;
  fnz: number;
}

/**
 * Tests whether a triangle intersects an axis-aligned voxel box centered at (cx, cy, cz)
 * with half-extents (0.5, 0.5, 0.5) using the 13-axis Separating Axis Theorem (Akenine-Möller).
 */
function triBoxOverlap(cx: number, cy: number, cz: number, tri: TriangleData): boolean {
  // Translate triangle vertices into box-centered coordinates.
  const v0x = tri.v0x - cx;
  const v0y = tri.v0y - cy;
  const v0z = tri.v0z - cz;
  const v1x = tri.v1x - cx;
  const v1y = tri.v1y - cy;
  const v1z = tri.v1z - cz;
  const v2x = tri.v2x - cx;
  const v2y = tri.v2y - cy;
  const v2z = tri.v2z - cz;

  // Axes 1-3: Box face normals (X, Y, Z).
  if (Math.min(v0x, v1x, v2x) > HALF_VOXEL || Math.max(v0x, v1x, v2x) < -HALF_VOXEL) {
    return false;
  }
  if (Math.min(v0y, v1y, v2y) > HALF_VOXEL || Math.max(v0y, v1y, v2y) < -HALF_VOXEL) {
    return false;
  }
  if (Math.min(v0z, v1z, v2z) > HALF_VOXEL || Math.max(v0z, v1z, v2z) < -HALF_VOXEL) {
    return false;
  }

  // Axis 4: Triangle plane normal (n = e0 x e1).
  const planeDist = tri.nx * v0x + tri.ny * v0y + tri.nz * v0z;
  const planeRadius = HALF_VOXEL * (tri.fnx + tri.fny + tri.fnz);
  if (Math.abs(planeDist) > planeRadius) {
    return false;
  }

  // Axes 5-13: Cross products of box axes u_i and triangle edges e_j.
  // u0 x e0 = (0, -e0z, e0y)
  {
    const p0 = tri.e0y * v0z - tri.e0z * v0y;
    const p2 = tri.e0y * v2z - tri.e0z * v2y;
    const r = HALF_VOXEL * (tri.fe0z + tri.fe0y);
    if (Math.min(p0, p2) > r || Math.max(p0, p2) < -r) return false;
  }
  // u1 x e0 = (e0z, 0, -e0x)
  {
    const p0 = tri.e0z * v0x - tri.e0x * v0z;
    const p2 = tri.e0z * v2x - tri.e0x * v2z;
    const r = HALF_VOXEL * (tri.fe0z + tri.fe0x);
    if (Math.min(p0, p2) > r || Math.max(p0, p2) < -r) return false;
  }
  // u2 x e0 = (-e0y, e0x, 0)
  {
    const p0 = tri.e0x * v0y - tri.e0y * v0x;
    const p2 = tri.e0x * v2y - tri.e0y * v2x;
    const r = HALF_VOXEL * (tri.fe0y + tri.fe0x);
    if (Math.min(p0, p2) > r || Math.max(p0, p2) < -r) return false;
  }

  // u0 x e1 = (0, -e1z, e1y)
  {
    const p0 = tri.e1y * v0z - tri.e1z * v0y;
    const p1 = tri.e1y * v1z - tri.e1z * v1y;
    const r = HALF_VOXEL * (tri.fe1z + tri.fe1y);
    if (Math.min(p0, p1) > r || Math.max(p0, p1) < -r) return false;
  }
  // u1 x e1 = (e1z, 0, -e1x)
  {
    const p0 = tri.e1z * v0x - tri.e1x * v0z;
    const p1 = tri.e1z * v1x - tri.e1x * v1z;
    const r = HALF_VOXEL * (tri.fe1z + tri.fe1x);
    if (Math.min(p0, p1) > r || Math.max(p0, p1) < -r) return false;
  }
  // u2 x e1 = (-e1y, e1x, 0)
  {
    const p0 = tri.e1x * v0y - tri.e1y * v0x;
    const p1 = tri.e1x * v1y - tri.e1y * v1x;
    const r = HALF_VOXEL * (tri.fe1y + tri.fe1x);
    if (Math.min(p0, p1) > r || Math.max(p0, p1) < -r) return false;
  }

  // u0 x e2 = (0, -e2z, e2y)
  {
    const p0 = tri.e2y * v0z - tri.e2z * v0y;
    const p1 = tri.e2y * v1z - tri.e2z * v1y;
    const r = HALF_VOXEL * (tri.fe2z + tri.fe2y);
    if (Math.min(p0, p1) > r || Math.max(p0, p1) < -r) return false;
  }
  // u1 x e2 = (e2z, 0, -e2x)
  {
    const p0 = tri.e2z * v0x - tri.e2x * v0z;
    const p1 = tri.e2z * v1x - tri.e2x * v1z;
    const r = HALF_VOXEL * (tri.fe2z + tri.fe2x);
    if (Math.min(p0, p1) > r || Math.max(p0, p1) < -r) return false;
  }
  // u2 x e2 = (-e2y, e2x, 0)
  {
    const p0 = tri.e2x * v0y - tri.e2y * v0x;
    const p1 = tri.e2x * v1y - tri.e2y * v1x;
    const r = HALF_VOXEL * (tri.fe2y + tri.fe2x);
    if (Math.min(p0, p1) > r || Math.max(p0, p1) < -r) return false;
  }

  return true;
}

/** Shift model center slightly downstream along the primary flow axis for longer upstream lead-in. */
const DOWNSTREAM_CENTER_SHIFT_FRACTION = 0.06;

function resolveFlowGridCenters(
  nx: number,
  ny: number,
  nz: number,
  direction?: VoxelFlowDirection
): [number, number, number] {
  let flowAxis: 0 | 1 | 2;
  let flowSign: 1 | -1 = 1;

  if (direction) {
    flowSign = direction[0] === '-' ? -1 : 1;
    flowAxis = direction[1] === 'y' ? 1 : direction[1] === 'z' ? 2 : 0;
  } else {
    flowAxis = nx >= ny && nx >= nz ? 0 : ny >= nx && ny >= nz ? 1 : 2;
  }

  const centers: [number, number, number] = [nx * 0.5, ny * 0.5, nz * 0.5];
  const dims = [nx, ny, nz];
  centers[flowAxis] = dims[flowAxis] * (0.5 + flowSign * DOWNSTREAM_CENTER_SHIFT_FRACTION);
  return centers;
}

/**
 * Deterministic, self-healing 3D triangle-mesh voxelizer for external aerodynamics.
 */
export function voxelizeExternalMesh(
  positions: Float32Array,
  indices: Uint32Array,
  dims: [number, number, number],
  modelScaleFraction = 0.35,
  domainScale = 1.0,
  direction?: VoxelFlowDirection
): VoxelizedGrid {
  const [nx, ny, nz] = dims;
  if (!Number.isInteger(nx) || !Number.isInteger(ny) || !Number.isInteger(nz) || nx <= 0 || ny <= 0 || nz <= 0) {
    throw new Error(`Invalid grid dimensions: [${nx}, ${ny}, ${nz}]. Expected positive integers.`);
  }
  if (!Number.isFinite(modelScaleFraction) || modelScaleFraction <= 0) {
    throw new Error(`Invalid modelScaleFraction: ${modelScaleFraction}. Expected a positive finite number.`);
  }
  if (!Number.isFinite(domainScale) || domainScale <= 0) {
    throw new Error(`Invalid domainScale: ${domainScale}. Expected a positive finite number.`);
  }
  if (positions.length % 3 !== 0) {
    throw new Error(`Invalid positions length: ${positions.length}. Expected a multiple of 3.`);
  }
  if (indices.length % 3 !== 0) {
    throw new Error(`Invalid indices length: ${indices.length}. Expected a multiple of 3.`);
  }

  const effectiveScaleFraction = modelScaleFraction / domainScale;
  const fallbackVoxelSize = 2.0 / (Math.min(nx, ny, nz) * effectiveScaleFraction);
  const gridCenter = resolveFlowGridCenters(nx, ny, nz, direction);
  const [gridCenterX, gridCenterY, gridCenterZ] = gridCenter;
  const totalVoxels = nx * ny * nz;
  const mask = new Uint8Array(totalVoxels);

  if (positions.length === 0 || indices.length === 0) {
    return {
      nx,
      ny,
      nz,
      mask,
      boundsMin: [0, 0, 0],
      boundsMax: [0, 0, 0],
      gridCenter,
      worldBounds: {
        min: [
          -gridCenterX * fallbackVoxelSize,
          -gridCenterY * fallbackVoxelSize,
          -gridCenterZ * fallbackVoxelSize,
        ],
        max: [
          (nx - gridCenterX) * fallbackVoxelSize,
          (ny - gridCenterY) * fallbackVoxelSize,
          (nz - gridCenterZ) * fallbackVoxelSize,
        ],
      },
      domainScale,
      modelScaleFraction: effectiveScaleFraction,
    };
  }

  // Step A: Compute mesh AABB and uniformly normalize all vertices into [0, nx) x [0, ny) x [0, nz).
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    const z = positions[i + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  const boundsMin: [number, number, number] = [minX, minY, minZ];
  const boundsMax: [number, number, number] = [maxX, maxY, maxZ];

  const extentX = maxX - minX;
  const extentY = maxY - minY;
  const extentZ = maxZ - minZ;
  const longestAxis = Math.max(extentX, extentY, extentZ);
  const targetLongest = Math.min(nx, ny, nz) * effectiveScaleFraction;
  const scale = longestAxis > 0 ? targetLongest / longestAxis : 0;

  const meshCenterX = (minX + maxX) * 0.5;
  const meshCenterY = (minY + maxY) * 0.5;
  const meshCenterZ = (minZ + maxZ) * 0.5;
  const invScale = scale > 0 ? 1.0 / scale : fallbackVoxelSize;
  const worldBounds: WorldBounds = {
    min: [
      meshCenterX - gridCenterX * invScale,
      meshCenterY - gridCenterY * invScale,
      meshCenterZ - gridCenterZ * invScale,
    ],
    max: [
      meshCenterX + (nx - gridCenterX) * invScale,
      meshCenterY + (ny - gridCenterY) * invScale,
      meshCenterZ + (nz - gridCenterZ) * invScale,
    ],
  };

  const normalized = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    normalized[i] = (positions[i] - meshCenterX) * scale + gridCenterX;
    normalized[i + 1] = (positions[i + 1] - meshCenterY) * scale + gridCenterY;
    normalized[i + 2] = (positions[i + 2] - meshCenterZ) * scale + gridCenterZ;
  }

  // Step B: Surface rasterization using clamped AABB + 13-axis SAT triangle-box intersection.
  const vertexCount = positions.length / 3;
  const strideY = nx;
  const strideZ = nx * ny;

  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];
    if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) {
      throw new Error(`Triangle vertex index out of bounds at indices[${i}..${i + 2}].`);
    }

    const o0 = i0 * 3;
    const o1 = i1 * 3;
    const o2 = i2 * 3;

    const v0x = normalized[o0];
    const v0y = normalized[o0 + 1];
    const v0z = normalized[o0 + 2];
    const v1x = normalized[o1];
    const v1y = normalized[o1 + 1];
    const v1z = normalized[o1 + 2];
    const v2x = normalized[o2];
    const v2y = normalized[o2 + 1];
    const v2z = normalized[o2 + 2];

    const voxMinX = Math.max(0, Math.floor(Math.min(v0x, v1x, v2x)));
    const voxMaxX = Math.min(nx - 1, Math.floor(Math.max(v0x, v1x, v2x)));
    const voxMinY = Math.max(0, Math.floor(Math.min(v0y, v1y, v2y)));
    const voxMaxY = Math.min(ny - 1, Math.floor(Math.max(v0y, v1y, v2y)));
    const voxMinZ = Math.max(0, Math.floor(Math.min(v0z, v1z, v2z)));
    const voxMaxZ = Math.min(nz - 1, Math.floor(Math.max(v0z, v1z, v2z)));

    if (voxMinX > voxMaxX || voxMinY > voxMaxY || voxMinZ > voxMaxZ) {
      continue;
    }

    const e0x = v1x - v0x;
    const e0y = v1y - v0y;
    const e0z = v1z - v0z;
    const e1x = v2x - v1x;
    const e1y = v2y - v1y;
    const e1z = v2z - v1z;
    const e2x = v0x - v2x;
    const e2y = v0y - v2y;
    const e2z = v0z - v2z;

    const tnx = e0y * e1z - e0z * e1y;
    const tny = e0z * e1x - e0x * e1z;
    const tnz = e0x * e1y - e0y * e1x;

    const tri: TriangleData = {
      v0x,
      v0y,
      v0z,
      v1x,
      v1y,
      v1z,
      v2x,
      v2y,
      v2z,
      e0x,
      e0y,
      e0z,
      e1x,
      e1y,
      e1z,
      e2x,
      e2y,
      e2z,
      fe0x: Math.abs(e0x),
      fe0y: Math.abs(e0y),
      fe0z: Math.abs(e0z),
      fe1x: Math.abs(e1x),
      fe1y: Math.abs(e1y),
      fe1z: Math.abs(e1z),
      fe2x: Math.abs(e2x),
      fe2y: Math.abs(e2y),
      fe2z: Math.abs(e2z),
      nx: tnx,
      ny: tny,
      nz: tnz,
      fnx: Math.abs(tnx),
      fny: Math.abs(tny),
      fnz: Math.abs(tnz),
    };

    for (let z = voxMinZ; z <= voxMaxZ; z++) {
      const zOffset = z * strideZ;
      const cz = z + 0.5;
      for (let y = voxMinY; y <= voxMaxY; y++) {
        const yzOffset = zOffset + y * strideY;
        const cy = y + 0.5;
        for (let x = voxMinX; x <= voxMaxX; x++) {
          const idx = yzOffset + x;
          if (mask[idx] === VOXEL_SURFACE) {
            continue;
          }
          if (triBoxOverlap(x + 0.5, cy, cz, tri)) {
            mask[idx] = VOXEL_SURFACE;
          }
        }
      }
    }
  }

  // Step C: 6-connected iterative BFS exterior flood-fill with pre-allocated Int32Array queue.
  const queue = new Int32Array(totalVoxels);
  let head = 0;
  let tail = 0;

  const seedVoxel = (idx: number): void => {
    if (mask[idx] === VOXEL_EMPTY) {
      mask[idx] = VOXEL_EXTERIOR;
      queue[tail++] = idx;
    }
  };

  // Seed z = 0 and z = nz - 1 faces.
  const lastZOffset = (nz - 1) * strideZ;
  for (let y = 0; y < ny; y++) {
    const row = y * strideY;
    for (let x = 0; x < nx; x++) {
      seedVoxel(row + x);
      seedVoxel(lastZOffset + row + x);
    }
  }

  // Seed y = 0 and y = ny - 1 faces.
  const lastYOffset = (ny - 1) * strideY;
  for (let z = 0; z < nz; z++) {
    const slice = z * strideZ;
    for (let x = 0; x < nx; x++) {
      seedVoxel(slice + x);
      seedVoxel(slice + lastYOffset + x);
    }
  }

  // Seed x = 0 and x = nx - 1 faces.
  const lastX = nx - 1;
  for (let z = 0; z < nz; z++) {
    const slice = z * strideZ;
    for (let y = 0; y < ny; y++) {
      const row = slice + y * strideY;
      seedVoxel(row);
      seedVoxel(row + lastX);
    }
  }

  while (head < tail) {
    const idx = queue[head++];
    const z = Math.floor(idx / strideZ);
    const rem = idx - z * strideZ;
    const y = Math.floor(rem / strideY);
    const x = rem - y * strideY;

    if (x > 0) {
      const n = idx - 1;
      if (mask[n] === VOXEL_EMPTY) {
        mask[n] = VOXEL_EXTERIOR;
        queue[tail++] = n;
      }
    }
    if (x + 1 < nx) {
      const n = idx + 1;
      if (mask[n] === VOXEL_EMPTY) {
        mask[n] = VOXEL_EXTERIOR;
        queue[tail++] = n;
      }
    }
    if (y > 0) {
      const n = idx - strideY;
      if (mask[n] === VOXEL_EMPTY) {
        mask[n] = VOXEL_EXTERIOR;
        queue[tail++] = n;
      }
    }
    if (y + 1 < ny) {
      const n = idx + strideY;
      if (mask[n] === VOXEL_EMPTY) {
        mask[n] = VOXEL_EXTERIOR;
        queue[tail++] = n;
      }
    }
    if (z > 0) {
      const n = idx - strideZ;
      if (mask[n] === VOXEL_EMPTY) {
        mask[n] = VOXEL_EXTERIOR;
        queue[tail++] = n;
      }
    }
    if (z + 1 < nz) {
      const n = idx + strideZ;
      if (mask[n] === VOXEL_EMPTY) {
        mask[n] = VOXEL_EXTERIOR;
        queue[tail++] = n;
      }
    }
  }

  // Step D: Seal interior (0 -> 1, 2 -> 1, 3 -> 0).
  for (let i = 0; i < totalVoxels; i++) {
    mask[i] = mask[i] === VOXEL_EXTERIOR ? VOXEL_EMPTY : VOXEL_SOLID;
  }

  return {
    nx,
    ny,
    nz,
    mask,
    boundsMin,
    boundsMax,
    gridCenter,
    worldBounds,
    domainScale,
    modelScaleFraction: effectiveScaleFraction,
  };
}
