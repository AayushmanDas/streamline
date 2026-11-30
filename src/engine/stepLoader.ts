import type { OcctInstance } from 'occt-import-js';

export interface NormalizedMeshData {
  /** Merged, centered at (0,0,0), uniformly scaled so longest axis === 2.0 world units */
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  triangleCount: number;
}

let occtInstancePromise: Promise<OcctInstance> | null = null;

async function getOcctInstance(): Promise<OcctInstance> {
  if (!occtInstancePromise) {
    occtInstancePromise = (async () => {
      const mod = (await import('occt-import-js')) as unknown as {
        default?: unknown;
      };
      const candidate = mod.default ?? mod;
      const factory =
        typeof candidate === 'function'
          ? candidate
          : (candidate as { default?: unknown }).default;

      if (typeof factory !== 'function') {
        throw new Error('Failed to load occt-import-js initializer.');
      }

      return (factory as (opts: { locateFile: () => string }) => Promise<OcctInstance>)({
        locateFile: () => './wasm/occt-import-js.wasm',
      });
    })().catch((err) => {
      occtInstancePromise = null;
      throw err;
    });
  }
  return occtInstancePromise;
}

function computeSmoothNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const normals = new Float32Array(positions.length);
  const vertCount = positions.length / 3;

  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];
    if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount) continue;

    const p0 = i0 * 3;
    const p1 = i1 * 3;
    const p2 = i2 * 3;

    const ax = positions[p1] - positions[p0];
    const ay = positions[p1 + 1] - positions[p0 + 1];
    const az = positions[p1 + 2] - positions[p0 + 2];

    const bx = positions[p2] - positions[p0];
    const by = positions[p2 + 1] - positions[p0 + 1];
    const bz = positions[p2 + 2] - positions[p0 + 2];

    // Cross product (area-weighted face normal)
    const nx = ay * bz - az * by;
    const ny = az * bx - ax * bz;
    const nz = ax * by - ay * bx;

    normals[p0] += nx;
    normals[p0 + 1] += ny;
    normals[p0 + 2] += nz;

    normals[p1] += nx;
    normals[p1 + 1] += ny;
    normals[p1 + 2] += nz;

    normals[p2] += nx;
    normals[p2 + 1] += ny;
    normals[p2 + 2] += nz;
  }

  for (let v = 0; v < vertCount; v++) {
    const k = v * 3;
    const nx = normals[k];
    const ny = normals[k + 1];
    const nz = normals[k + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12 && Number.isFinite(len)) {
      const inv = 1 / len;
      normals[k] = nx * inv;
      normals[k + 1] = ny * inv;
      normals[k + 2] = nz * inv;
    } else {
      normals[k] = 0;
      normals[k + 1] = 1;
      normals[k + 2] = 0;
    }
  }

  return normals;
}

function normalizeMeshBuffers(
  positions: Float32Array,
  normals: Float32Array,
  indices: Uint32Array
): NormalizedMeshData {
  const vertCount = positions.length / 3;
  if (vertCount === 0 || indices.length < 3) {
    throw new Error('Cannot normalize empty mesh.');
  }

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let v = 0; v < vertCount; v++) {
    const k = v * 3;
    const x = positions[k];
    const y = positions[k + 1];
    const z = positions[k + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new Error('Mesh contains non-finite vertex coordinates.');
    }
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const cz = 0.5 * (minZ + maxZ);

  const dx = maxX - minX;
  const dy = maxY - minY;
  const dz = maxZ - minZ;
  const maxExtent = Math.max(dx, dy, dz);
  const scale = maxExtent > 1e-12 ? 2.0 / maxExtent : 1.0;

  for (let v = 0; v < vertCount; v++) {
    const k = v * 3;
    positions[k] = (positions[k] - cx) * scale;
    positions[k + 1] = (positions[k + 1] - cy) * scale;
    positions[k + 2] = (positions[k + 2] - cz) * scale;
  }

  const boundsMin: [number, number, number] = [
    (minX - cx) * scale,
    (minY - cy) * scale,
    (minZ - cz) * scale,
  ];
  const boundsMax: [number, number, number] = [
    (maxX - cx) * scale,
    (maxY - cy) * scale,
    (maxZ - cz) * scale,
  ];

  return {
    positions,
    normals,
    indices,
    boundsMin,
    boundsMax,
    triangleCount: Math.floor(indices.length / 3),
  };
}

export async function loadStepBuffer(buffer: ArrayBuffer): Promise<NormalizedMeshData> {
  if (!buffer || buffer.byteLength === 0) {
    throw new Error('STEP file buffer is empty.');
  }

  const occt = await getOcctInstance();
  const result = occt.ReadStepFile(new Uint8Array(buffer), null);

  if (!result || !result.success || !Array.isArray(result.meshes)) {
    throw new Error('Failed to parse STEP file.');
  }

  interface ValidSubMesh {
    pos: ArrayLike<number>;
    vertCount: number;
    norm: ArrayLike<number> | null;
    idx: ArrayLike<number>;
    triCount: number;
  }

  const validMeshes: ValidSubMesh[] = [];
  let totalVerts = 0;
  let totalIndices = 0;
  let allHaveValidNormals = true;

  for (const mesh of result.meshes) {
    const pos = mesh?.attributes?.position?.array;
    const idx = mesh?.index?.array;
    if (!pos || !idx || pos.length < 9 || idx.length < 3) {
      continue;
    }

    const vertCount = Math.floor(pos.length / 3);
    const triCount = Math.floor(idx.length / 3);
    if (vertCount < 3 || triCount < 1) {
      continue;
    }

    // Verify at least one valid triangle and finite vertices
    const norm = mesh?.attributes?.normal?.array ?? null;
    const hasNorm = norm !== null && norm.length >= vertCount * 3;
    if (!hasNorm) {
      allHaveValidNormals = false;
    }

    validMeshes.push({
      pos,
      vertCount,
      norm: hasNorm ? norm : null,
      idx,
      triCount,
    });
    totalVerts += vertCount;
    totalIndices += triCount * 3;
  }

  if (validMeshes.length === 0 || totalVerts === 0 || totalIndices < 3) {
    throw new Error('STEP file contained no valid triangulated meshes.');
  }

  const positions = new Float32Array(totalVerts * 3);
  const rawIndices = new Uint32Array(totalIndices);
  const normals = allHaveValidNormals ? new Float32Array(totalVerts * 3) : null;

  let vOffset = 0;
  let iWrite = 0;

  for (const sub of validMeshes) {
    const posFloatCount = sub.vertCount * 3;
    const baseOut = vOffset * 3;
    for (let j = 0; j < posFloatCount; j++) {
      const val = sub.pos[j];
      positions[baseOut + j] = Number.isFinite(val) ? val : 0;
    }

    if (normals && sub.norm) {
      for (let v = 0; v < sub.vertCount; v++) {
        const src = v * 3;
        const dst = baseOut + src;
        const nx = sub.norm[src];
        const ny = sub.norm[src + 1];
        const nz = sub.norm[src + 2];
        const len = Math.hypot(nx, ny, nz);
        if (len > 1e-12 && Number.isFinite(len)) {
          const inv = 1 / len;
          normals[dst] = nx * inv;
          normals[dst + 1] = ny * inv;
          normals[dst + 2] = nz * inv;
        } else {
          allHaveValidNormals = false;
        }
      }
    }

    const idxCount = sub.triCount * 3;
    for (let t = 0; t < idxCount; t += 3) {
      const a = sub.idx[t];
      const b = sub.idx[t + 1];
      const c = sub.idx[t + 2];
      if (
        a >= 0 &&
        b >= 0 &&
        c >= 0 &&
        a < sub.vertCount &&
        b < sub.vertCount &&
        c < sub.vertCount
      ) {
        rawIndices[iWrite++] = vOffset + a;
        rawIndices[iWrite++] = vOffset + b;
        rawIndices[iWrite++] = vOffset + c;
      }
    }

    vOffset += sub.vertCount;
  }

  const indices = iWrite === rawIndices.length ? rawIndices : rawIndices.subarray(0, iWrite);
  if (indices.length < 3) {
    throw new Error('STEP file contained no valid triangles after sanitization.');
  }

  const finalNormals =
    allHaveValidNormals && normals !== null ? normals : computeSmoothNormals(positions, indices);

  return normalizeMeshBuffers(positions, finalNormals, indices);
}

const NACA_CAMBER_M = 0.04;
const NACA_CAMBER_P = 0.4;
const NACA_THICKNESS_T = 0.12;
const SAMPLE_WING_AOA_DEG = 6;

interface NacaSectionCoords {
  yc: number;
  xu: number;
  yu: number;
  xl: number;
  yl: number;
}

/**
 * Computes closed NACA-4412 cambered airfoil section coordinates at normalized chord xc in [0, 1].
 */
function naca4412Section(xc: number): NacaSectionCoords {
  const x = Math.max(0, Math.min(1, xc));
  const yt =
    5 *
    NACA_THICKNESS_T *
    (0.2969 * Math.sqrt(x) -
      0.126 * x -
      0.3516 * x * x +
      0.2843 * x * x * x -
      0.1036 * x * x * x * x);

  let yc = 0;
  let dycDx = 0;
  if (x < NACA_CAMBER_P) {
    yc = (NACA_CAMBER_M / (NACA_CAMBER_P * NACA_CAMBER_P)) * (2 * NACA_CAMBER_P * x - x * x);
    dycDx = ((2 * NACA_CAMBER_M) / (NACA_CAMBER_P * NACA_CAMBER_P)) * (NACA_CAMBER_P - x);
  } else {
    const oneMinusP = 1 - NACA_CAMBER_P;
    yc =
      (NACA_CAMBER_M / (oneMinusP * oneMinusP)) *
      (1 - 2 * NACA_CAMBER_P + 2 * NACA_CAMBER_P * x - x * x);
    dycDx = ((2 * NACA_CAMBER_M) / (oneMinusP * oneMinusP)) * (NACA_CAMBER_P - x);
  }

  const theta = Math.atan(dycDx);
  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);

  return {
    yc,
    xu: x - yt * sinT,
    yu: yc + yt * cosT,
    xl: x + yt * sinT,
    yl: yc - yt * cosT,
  };
}

/**
 * Generates a watertight swept and tapered cambered NACA-4412 wing at 6 deg AoA
 * centered at (0, 0, 0) with longest axis === 2.0 world units.
 */
export function createSampleWingMesh(): NormalizedMeshData {
  const halfProfileSteps = 22; // cosine-clustered from LE to TE and back
  const spanSegments = 14;
  const spanStations = spanSegments + 1;

  // Build closed 2D NACA-4412 perimeter loop in counter-clockwise order in (x, y):
  // starts at LE (0, 0), goes along lower surface to TE (1, 0), then upper surface back to LE.
  const loopX: number[] = [];
  const loopY: number[] = [];

  // Leading edge (0, 0) -> lower surface -> trailing edge (1, 0)
  for (let i = 0; i <= halfProfileSteps; i++) {
    const beta = (i / halfProfileSteps) * Math.PI;
    const xc = 0.5 * (1 - Math.cos(beta));
    if (i === 0) {
      loopX.push(0);
      loopY.push(0);
    } else if (i === halfProfileSteps) {
      loopX.push(1);
      loopY.push(0);
    } else {
      const sec = naca4412Section(xc);
      loopX.push(sec.xl);
      loopY.push(sec.yl);
    }
  }
  // Upper surface from just ahead of TE back toward LE (excluding duplicate TE and LE)
  for (let i = halfProfileSteps - 1; i >= 1; i--) {
    const beta = (i / halfProfileSteps) * Math.PI;
    const xc = 0.5 * (1 - Math.cos(beta));
    const sec = naca4412Section(xc);
    loopX.push(sec.xu);
    loopY.push(sec.yu);
  }

  const ringCount = loopX.length;
  const totalSpan = 2.0;
  const rootChord = 0.88;
  const tipChord = 0.46;
  const sweepOffset = 0.42;
  const aoaRad = (SAMPLE_WING_AOA_DEG * Math.PI) / 180; // 6 deg angle of attack (LE pitched up in +Y)
  const cosAoa = Math.cos(aoaRad);
  const sinAoa = Math.sin(aoaRad);

  // Allocate vertices: spanStations * ringCount ring vertices + 2 end-cap center vertices
  const ringVertsTotal = spanStations * ringCount;
  const rootCapVertIdx = ringVertsTotal;
  const tipCapVertIdx = ringVertsTotal + 1;
  const totalVerts = ringVertsTotal + 2;

  const positions = new Float32Array(totalVerts * 3);

  const mapSectionPoint = (xc: number, yc: number, uSpan: number): [number, number, number] => {
    const chord = rootChord + (tipChord - rootChord) * uSpan;
    const leX = sweepOffset * uSpan;
    const z = -0.5 * totalSpan + totalSpan * uSpan;

    // Local chord coords rotated by nose-up AoA around quarter-chord (0.25)
    const lx = (xc - 0.25) * chord;
    const ly = yc * chord;
    const x = leX + 0.25 * chord + lx * cosAoa + ly * sinAoa;
    const y = -lx * sinAoa + ly * cosAoa;
    return [x, y, z];
  };

  for (let s = 0; s < spanStations; s++) {
    const uSpan = s / spanSegments;
    for (let r = 0; r < ringCount; r++) {
      const [x, y, z] = mapSectionPoint(loopX[r], loopY[r], uSpan);
      const dst = (s * ringCount + r) * 3;
      positions[dst] = x;
      positions[dst + 1] = y;
      positions[dst + 2] = z;
    }
  }

  // Root and tip cap centers positioned on the interior camber line at xc = 0.35
  {
    const camberMidY = naca4412Section(0.35).yc;
    const [rx, ry, rz] = mapSectionPoint(0.35, camberMidY, 0);
    positions[rootCapVertIdx * 3] = rx;
    positions[rootCapVertIdx * 3 + 1] = ry;
    positions[rootCapVertIdx * 3 + 2] = rz;

    const [tx, ty, tz] = mapSectionPoint(0.35, camberMidY, 1);
    positions[tipCapVertIdx * 3] = tx;
    positions[tipCapVertIdx * 3 + 1] = ty;
    positions[tipCapVertIdx * 3 + 2] = tz;
  }

  // Triangles: side skin quads (2 tris each) + 2 end cap fans (ringCount tris each)
  const sideTriCount = spanSegments * ringCount * 2;
  const capTriCount = ringCount * 2;
  const indices = new Uint32Array((sideTriCount + capTriCount) * 3);
  let ptr = 0;

  // Side skin: loop is CCW in (x, y) as z increases, so outward normal requires:
  // (a, b, d), (b, c, d) where a=(s,r), b=(s,rNext), c=(s+1,rNext), d=(s+1,r)
  // Check: (b - a) is CCW tangent in +XY plane; (d - a) is +Z direction;
  // (+tangent) x (+Z) points outward from the CCW loop!
  for (let s = 0; s < spanSegments; s++) {
    const row0 = s * ringCount;
    const row1 = (s + 1) * ringCount;
    for (let r = 0; r < ringCount; r++) {
      const rNext = (r + 1) % ringCount;
      const a = row0 + r;
      const b = row0 + rNext;
      const c = row1 + rNext;
      const d = row1 + r;

      indices[ptr++] = a;
      indices[ptr++] = b;
      indices[ptr++] = d;

      indices[ptr++] = b;
      indices[ptr++] = c;
      indices[ptr++] = d;
    }
  }

  // Root cap (z = -halfSpan): outward normal points in -Z, so reverse CCW loop -> (center, rNext, r)
  for (let r = 0; r < ringCount; r++) {
    const rNext = (r + 1) % ringCount;
    indices[ptr++] = rootCapVertIdx;
    indices[ptr++] = rNext;
    indices[ptr++] = r;
  }

  // Tip cap (z = +halfSpan): outward normal points in +Z, so match CCW loop -> (center, r, rNext)
  const tipRow = spanSegments * ringCount;
  for (let r = 0; r < ringCount; r++) {
    const rNext = (r + 1) % ringCount;
    indices[ptr++] = tipCapVertIdx;
    indices[ptr++] = tipRow + r;
    indices[ptr++] = tipRow + rNext;
  }

  const normals = computeSmoothNormals(positions, indices);
  return normalizeMeshBuffers(positions, normals, indices);
}
