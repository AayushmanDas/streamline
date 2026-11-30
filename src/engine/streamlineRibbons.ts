import type { FlowField, WindDirection } from './lbmSolver';
import {
  gridToWorld,
  pressureToRgb,
  sampleFlow,
  type FlowSample,
} from './streamlineAdvection';
import type { VoxelGrid } from './voxelizer';

export interface RibbonGeometryData {
  /** World-space centerline positions duplicated per ribbon edge: size numVerts * 3 */
  positions: Float32Array;
  /** Unit tangent vectors along each streamline for GPU camera-facing billboarding: size numVerts * 3 */
  tangents: Float32Array;
  /** Pressure-mapped RGB colors (0..1): size numVerts * 3 */
  colors: Float32Array;
  /** [arcLengthWorld, side (-1 or +1), seedPhase (0..2PI), fadeEnd (0..1)]: size numVerts * 4 */
  ribbonMeta: Float32Array;
  /** Normalized stream progress (0.0 upstream inlet -> 1.0 downstream outlet): size numVerts */
  revealProgress: Float32Array;
  indices: Uint32Array;
  streamlineCount: number;
}

const DEFAULT_TARGET_STREAMLINES = 360;
const DEFAULT_MODEL_SCALE_FRACTION = 0.35;
const DEFAULT_SEED = 1337;
const MIN_UPSTREAM_OFFSET_VOXELS = 6;
const UPSTREAM_LEN_FRACTION = 0.5;
const MIN_DOWNSTREAM_OFFSET_VOXELS = 22;
const DOWNSTREAM_LEN_FRACTION = 3.0;
const TRANSVERSE_BBOX_SCALE = 1.35;
const MIN_TRANSVERSE_PAD_VOXELS = 5;
const UPSTREAM_SEED_FRACTION = 0.65;
const WAKE_SURFACE_RADIUS = 2;
const WAKE_SUBVOXEL_JITTER = 0.36;
const RK2_STEP_VOXELS = 0.35;
const MAX_FORWARD_STEPS = 260;
const MAX_BACKWARD_STEPS = 160;
const MIN_POLYLINE_POINTS = 8;
const MIN_SPEED_SQ = 1e-4 * 1e-4;
const POSITION_SMOOTH_PASSES = 4;
const PRESSURE_SMOOTH_PASSES = 2;
const FADE_IN_FRACTION = 0.12;
const FADE_OUT_FRACTION = 0.22;

interface AxisFrame {
  flowAxis: 0 | 1 | 2;
  /** Sign of downstream wind (+1 or -1) */
  flowSign: 1 | -1;
  /** Primary transverse axis */
  uAxis: 0 | 1 | 2;
  /** Secondary transverse axis */
  vAxis: 0 | 1 | 2;
}

interface FlowEnvelope {
  min: [number, number, number];
  max: [number, number, number];
  upstreamFlow: number;
  downstreamFlow: number;
}

interface PolylineBuffer {
  coords: Float32Array;
  pressures: Float32Array;
  count: number;
}

function createMulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, minVal: number, maxVal: number): number {
  return v < minVal ? minVal : v > maxVal ? maxVal : v;
}

function smoothstep01(t: number): number {
  const c = clamp(t, 0, 1);
  return c * c * (3 - 2 * c);
}

function buildAxisFrame(direction: WindDirection): AxisFrame {
  switch (direction) {
    case '+x':
      return { flowAxis: 0, flowSign: 1, uAxis: 1, vAxis: 2 };
    case '-x':
      return { flowAxis: 0, flowSign: -1, uAxis: 1, vAxis: 2 };
    case '+y':
      return { flowAxis: 1, flowSign: 1, uAxis: 0, vAxis: 2 };
    case '-y':
      return { flowAxis: 1, flowSign: -1, uAxis: 0, vAxis: 2 };
    case '+z':
      return { flowAxis: 2, flowSign: 1, uAxis: 1, vAxis: 0 };
    case '-z':
      return { flowAxis: 2, flowSign: -1, uAxis: 1, vAxis: 0 };
    default:
      throw new Error(`Unsupported wind direction: ${String(direction)}.`);
  }
}

function computeObstacleBounds(
  mask: Uint8Array,
  nx: number,
  ny: number,
  nz: number
): { min: [number, number, number]; max: [number, number, number] } {
  let minX = nx;
  let minY = ny;
  let minZ = nz;
  let maxX = -1;
  let maxY = -1;
  let maxZ = -1;

  const strideZ = nx * ny;
  for (let z = 0; z < nz; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < ny; y++) {
      const yzOff = zOff + y * nx;
      for (let x = 0; x < nx; x++) {
        if (mask[yzOff + x] === 1) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          if (z < minZ) minZ = z;
          if (z > maxZ) maxZ = z;
        }
      }
    }
  }

  // Fallback centered box if a caller passes an empty fluid-only mask
  if (maxX < minX) {
    minX = Math.floor(nx * 0.4);
    maxX = Math.max(minX, Math.floor(nx * 0.6));
    minY = Math.floor(ny * 0.4);
    maxY = Math.max(minY, Math.floor(ny * 0.6));
    minZ = Math.floor(nz * 0.4);
    maxZ = Math.max(minZ, Math.floor(nz * 0.6));
  }

  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
  };
}

function computeFlowEnvelope(
  dims: readonly [number, number, number],
  obsMin: readonly [number, number, number],
  obsMax: readonly [number, number, number],
  axis: AxisFrame
): FlowEnvelope {
  const { flowAxis, flowSign, uAxis, vAxis } = axis;
  const flowDim = dims[flowAxis];
  const obsMinFlow = obsMin[flowAxis];
  const obsMaxFlow = obsMax[flowAxis];
  const obsLen = Math.max(1, obsMaxFlow - obsMinFlow + 1);

  const upstreamOffset = Math.max(
    MIN_UPSTREAM_OFFSET_VOXELS,
    Math.round(obsLen * UPSTREAM_LEN_FRACTION)
  );
  const downstreamOffset = Math.max(
    MIN_DOWNSTREAM_OFFSET_VOXELS,
    Math.round(obsLen * DOWNSTREAM_LEN_FRACTION)
  );

  const flowClampMin = Math.min(2, Math.max(1, flowDim - 2));
  const flowClampMax = Math.max(flowClampMin, flowDim - 3);

  const upstreamFlow =
    flowSign > 0
      ? clamp(obsMinFlow - upstreamOffset, flowClampMin, flowClampMax)
      : clamp(obsMaxFlow + upstreamOffset, flowClampMin, flowClampMax);
  const downstreamFlow =
    flowSign > 0
      ? clamp(obsMaxFlow + downstreamOffset, flowClampMin, flowClampMax)
      : clamp(obsMinFlow - downstreamOffset, flowClampMin, flowClampMax);

  const envMin: [number, number, number] = [0, 0, 0];
  const envMax: [number, number, number] = [0, 0, 0];

  envMin[flowAxis] = Math.max(1, Math.min(upstreamFlow, downstreamFlow));
  envMax[flowAxis] = Math.min(flowDim - 2, Math.max(upstreamFlow, downstreamFlow));

  const halfScaleExtra = 0.5 * (TRANSVERSE_BBOX_SCALE - 1.0);
  for (const transAxis of [uAxis, vAxis] as const) {
    const dim = dims[transAxis];
    const obsSpan = Math.max(1, obsMax[transAxis] - obsMin[transAxis] + 1);
    const pad = Math.max(MIN_TRANSVERSE_PAD_VOXELS, halfScaleExtra * obsSpan);
    const clampMin = Math.min(1, dim - 2);
    const clampMax = Math.max(clampMin, dim - 2);

    envMin[transAxis] = clamp(obsMin[transAxis] - pad, clampMin, clampMax);
    envMax[transAxis] = clamp(obsMax[transAxis] + pad, clampMin, clampMax);
  }

  return {
    min: envMin,
    max: envMax,
    upstreamFlow,
    downstreamFlow,
  };
}

function isInsideFlowEnvelope(
  gx: number,
  gy: number,
  gz: number,
  envelope: FlowEnvelope
): boolean {
  return (
    gx >= envelope.min[0] &&
    gx <= envelope.max[0] &&
    gy >= envelope.min[1] &&
    gy <= envelope.max[1] &&
    gz >= envelope.min[2] &&
    gz <= envelope.max[2]
  );
}

function hasSolidNeighborWithinTwoVoxels(
  mask: Uint8Array,
  nx: number,
  ny: number,
  nz: number,
  x: number,
  y: number,
  z: number
): boolean {
  const zMin = Math.max(0, z - WAKE_SURFACE_RADIUS);
  const zMax = Math.min(nz - 1, z + WAKE_SURFACE_RADIUS);
  const yMin = Math.max(0, y - WAKE_SURFACE_RADIUS);
  const yMax = Math.min(ny - 1, y + WAKE_SURFACE_RADIUS);
  const xMin = Math.max(0, x - WAKE_SURFACE_RADIUS);
  const xMax = Math.min(nx - 1, x + WAKE_SURFACE_RADIUS);
  const maxDistSq = WAKE_SURFACE_RADIUS * WAKE_SURFACE_RADIUS;
  const strideZ = nx * ny;

  for (let nzCoord = zMin; nzCoord <= zMax; nzCoord++) {
    const dz = nzCoord - z;
    const dzSq = dz * dz;
    const zOff = nzCoord * strideZ;
    for (let nyCoord = yMin; nyCoord <= yMax; nyCoord++) {
      const dy = nyCoord - y;
      const dyzSq = dzSq + dy * dy;
      if (dyzSq > maxDistSq) continue;
      const yzOff = zOff + nyCoord * nx;
      for (let nxCoord = xMin; nxCoord <= xMax; nxCoord++) {
        const dx = nxCoord - x;
        const distSq = dyzSq + dx * dx;
        if (distSq === 0 || distSq > maxDistSq) continue;
        if (mask[yzOff + nxCoord] === 1) {
          return true;
        }
      }
    }
  }
  return false;
}

function collectSurfaceWakeCandidates(
  flow: FlowField,
  mask: Uint8Array,
  obsMin: readonly [number, number, number],
  obsMax: readonly [number, number, number],
  envelope: FlowEnvelope
): number[] {
  const { nx, ny, nz, vx, vy, vz } = flow;
  const xStart = Math.max(1, Math.ceil(envelope.min[0]), obsMin[0] - WAKE_SURFACE_RADIUS);
  const xEnd = Math.min(nx - 2, Math.floor(envelope.max[0]), obsMax[0] + WAKE_SURFACE_RADIUS);
  const yStart = Math.max(1, Math.ceil(envelope.min[1]), obsMin[1] - WAKE_SURFACE_RADIUS);
  const yEnd = Math.min(ny - 2, Math.floor(envelope.max[1]), obsMax[1] + WAKE_SURFACE_RADIUS);
  const zStart = Math.max(1, Math.ceil(envelope.min[2]), obsMin[2] - WAKE_SURFACE_RADIUS);
  const zEnd = Math.min(nz - 2, Math.floor(envelope.max[2]), obsMax[2] + WAKE_SURFACE_RADIUS);

  const candidates: number[] = [];
  const strideZ = nx * ny;

  for (let z = zStart; z <= zEnd; z++) {
    const zOff = z * strideZ;
    for (let y = yStart; y <= yEnd; y++) {
      const yzOff = zOff + y * nx;
      for (let x = xStart; x <= xEnd; x++) {
        const idx = yzOff + x;
        if (mask[idx] !== 0) continue;
        const speedSq = vx[idx] * vx[idx] + vy[idx] * vy[idx] + vz[idx] * vz[idx];
        if (speedSq < MIN_SPEED_SQ) continue;
        if (hasSolidNeighborWithinTwoVoxels(mask, nx, ny, nz, x, y, z)) {
          candidates.push(x, y, z);
        }
      }
    }
  }

  return candidates;
}

/**
 * Integrates one normalized-arc-length RK2 trace starting from `(sx, sy, sz)`
 * in direction `dirSign` (+1 forward with velocity, -1 backward toward inlet),
 * halting immediately when exiting the tight obstacle flow envelope.
 */
function traceOneDirection(
  flow: FlowField,
  mask: Uint8Array,
  envelope: FlowEnvelope,
  sx: number,
  sy: number,
  sz: number,
  seedSample: Readonly<FlowSample>,
  dirSign: 1 | -1,
  maxSteps: number,
  sampleA: FlowSample,
  sampleB: FlowSample,
  outCoords: Float32Array,
  outPressures: Float32Array
): number {
  let px = sx;
  let py = sy;
  let pz = sz;
  let count = 0;

  // Seed sample starts valid at (sx, sy, sz); each step reuses the endpoint sample from the prior step.
  let currSample = sampleA;
  let otherSample = sampleB;
  currSample.vx = seedSample.vx;
  currSample.vy = seedSample.vy;
  currSample.vz = seedSample.vz;
  currSample.pressure = seedSample.pressure;
  currSample.valid = seedSample.valid;

  for (let step = 0; step < maxSteps; step++) {
    if (!currSample.valid) break;

    const speedSq1 = currSample.vx * currSample.vx + currSample.vy * currSample.vy + currSample.vz * currSample.vz;
    if (speedSq1 < MIN_SPEED_SQ) break;

    const invSpeed1 = 1.0 / Math.sqrt(speedSq1);
    const k1x = dirSign * currSample.vx * invSpeed1;
    const k1y = dirSign * currSample.vy * invSpeed1;
    const k1z = dirSign * currSample.vz * invSpeed1;

    const halfStep = 0.5 * RK2_STEP_VOXELS;
    const midX = px + halfStep * k1x;
    const midY = py + halfStep * k1y;
    const midZ = pz + halfStep * k1z;

    if (!isInsideFlowEnvelope(midX, midY, midZ, envelope)) break;
    sampleFlow(flow, mask, midX, midY, midZ, otherSample);
    if (!otherSample.valid) break;

    const speedSq2 = otherSample.vx * otherSample.vx + otherSample.vy * otherSample.vy + otherSample.vz * otherSample.vz;
    if (speedSq2 < MIN_SPEED_SQ) break;

    const invSpeed2 = 1.0 / Math.sqrt(speedSq2);
    const nextX = px + RK2_STEP_VOXELS * (dirSign * otherSample.vx * invSpeed2);
    const nextY = py + RK2_STEP_VOXELS * (dirSign * otherSample.vy * invSpeed2);
    const nextZ = pz + RK2_STEP_VOXELS * (dirSign * otherSample.vz * invSpeed2);

    if (!isInsideFlowEnvelope(nextX, nextY, nextZ, envelope)) break;
    sampleFlow(flow, mask, nextX, nextY, nextZ, otherSample);
    if (!otherSample.valid) break;

    const nextSpeedSq = otherSample.vx * otherSample.vx + otherSample.vy * otherSample.vy + otherSample.vz * otherSample.vz;
    if (nextSpeedSq < MIN_SPEED_SQ) break;

    const write = count * 3;
    outCoords[write] = nextX;
    outCoords[write + 1] = nextY;
    outCoords[write + 2] = nextZ;
    outPressures[count] = otherSample.pressure;
    count++;

    px = nextX;
    py = nextY;
    pz = nextZ;

    const tmp = currSample;
    currSample = otherSample;
    otherSample = tmp;
  }

  return count;
}

function generateSeeds(
  flow: FlowField,
  mask: Uint8Array,
  obsMin: readonly [number, number, number],
  obsMax: readonly [number, number, number],
  envelope: FlowEnvelope,
  axis: AxisFrame,
  targetStreamlines: number,
  rand: () => number
): Float32Array {
  const { flowAxis, uAxis, vAxis } = axis;
  const desiredUpstream =
    targetStreamlines === 1 ? 1 : Math.max(1, Math.round(targetStreamlines * UPSTREAM_SEED_FRACTION));
  const desiredWake = Math.max(0, targetStreamlines - desiredUpstream);

  const wakeCandidates =
    desiredWake > 0 ? collectSurfaceWakeCandidates(flow, mask, obsMin, obsMax, envelope) : [];
  const candidateCount = wakeCandidates.length / 3;

  const actualWakeCount = candidateCount > 0 ? desiredWake : 0;
  const actualUpstreamCount = targetStreamlines - actualWakeCount;
  const seeds = new Float32Array(targetStreamlines * 3);

  // 65% stratified jittered seeds on upstream plane across the 1.35x transverse envelope
  const uMin = envelope.min[uAxis];
  const uMax = envelope.max[uAxis];
  const vMin = envelope.min[vAxis];
  const vMax = envelope.max[vAxis];
  const uSpan = Math.max(1e-3, uMax - uMin);
  const vSpan = Math.max(1e-3, vMax - vMin);

  const aspect = uSpan / vSpan;
  const colsU = Math.max(1, Math.round(Math.sqrt(actualUpstreamCount * aspect)));
  const rowsV = Math.max(1, Math.ceil(actualUpstreamCount / colsU));
  const totalCells = colsU * rowsV;

  const cellOrder = new Int32Array(totalCells);
  for (let i = 0; i < totalCells; i++) {
    cellOrder[i] = i;
  }
  if (totalCells > actualUpstreamCount) {
    for (let i = totalCells - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = cellOrder[i];
      cellOrder[i] = cellOrder[j];
      cellOrder[j] = tmp;
    }
  }

  let writeIdx = 0;
  for (let k = 0; k < actualUpstreamCount; k++) {
    const cell = cellOrder[k];
    const iu = cell % colsU;
    const iv = Math.floor(cell / colsU);

    const fracU = (iu + 0.15 + 0.7 * rand()) / colsU;
    const fracV = (iv + 0.15 + 0.7 * rand()) / rowsV;

    const su = clamp(uMin + fracU * uSpan, uMin, uMax);
    const sv = clamp(vMin + fracV * vSpan, vMin, vMax);

    const base = writeIdx * 3;
    seeds[base + flowAxis] = envelope.upstreamFlow;
    seeds[base + uAxis] = su;
    seeds[base + vAxis] = sv;
    writeIdx++;
  }

  // Remaining ~35% as surface-hugging wake seeds within 1-2 voxels of the solid boundary
  if (actualWakeCount > 0 && candidateCount > 0) {
    const order = new Int32Array(candidateCount);
    for (let i = 0; i < candidateCount; i++) {
      order[i] = i;
    }
    const shuffleLimit = Math.min(actualWakeCount, candidateCount);
    for (let i = 0; i < shuffleLimit; i++) {
      const j = i + Math.floor(rand() * (candidateCount - i));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (let k = 0; k < actualWakeCount; k++) {
      const cIdx = order[k % candidateCount] * 3;
      const cx = wakeCandidates[cIdx] + (rand() - 0.5) * WAKE_SUBVOXEL_JITTER;
      const cy = wakeCandidates[cIdx + 1] + (rand() - 0.5) * WAKE_SUBVOXEL_JITTER;
      const cz = wakeCandidates[cIdx + 2] + (rand() - 0.5) * WAKE_SUBVOXEL_JITTER;

      const base = writeIdx * 3;
      seeds[base] = clamp(cx, envelope.min[0], envelope.max[0]);
      seeds[base + 1] = clamp(cy, envelope.min[1], envelope.max[1]);
      seeds[base + 2] = clamp(cz, envelope.min[2], envelope.max[2]);
      writeIdx++;
    }
  }

  return seeds;
}

function smoothPolyline(
  poly: PolylineBuffer,
  scratchCoords: Float32Array,
  scratchPressures: Float32Array
): void {
  const nPts = poly.count;
  if (nPts < 3) return;

  const { coords, pressures } = poly;

  for (let pass = 0; pass < POSITION_SMOOTH_PASSES; pass++) {
    for (let i = 1; i < nPts - 1; i++) {
      const prev = (i - 1) * 3;
      const curr = i * 3;
      const next = (i + 1) * 3;
      scratchCoords[curr] = 0.25 * coords[prev] + 0.5 * coords[curr] + 0.25 * coords[next];
      scratchCoords[curr + 1] =
        0.25 * coords[prev + 1] + 0.5 * coords[curr + 1] + 0.25 * coords[next + 1];
      scratchCoords[curr + 2] =
        0.25 * coords[prev + 2] + 0.5 * coords[curr + 2] + 0.25 * coords[next + 2];
    }

    for (let i = 1; i < nPts - 1; i++) {
      const curr = i * 3;
      coords[curr] = scratchCoords[curr];
      coords[curr + 1] = scratchCoords[curr + 1];
      coords[curr + 2] = scratchCoords[curr + 2];
    }
  }

  for (let pass = 0; pass < PRESSURE_SMOOTH_PASSES; pass++) {
    for (let i = 1; i < nPts - 1; i++) {
      scratchPressures[i] = 0.25 * pressures[i - 1] + 0.5 * pressures[i] + 0.25 * pressures[i + 1];
    }

    for (let i = 1; i < nPts - 1; i++) {
      pressures[i] = scratchPressures[i];
    }
  }
}

/**
 * Generates silhouette-seeded, body-hugging continuous 3D streamline ribbons
 * wrapping around the CAD obstacle with Laplacian smoothing and liquid end tapers.
 */
export function buildContinuousStreamlineRibbons(
  flow: FlowField,
  voxelGrid: VoxelGrid,
  direction: WindDirection,
  targetStreamlines = DEFAULT_TARGET_STREAMLINES
): RibbonGeometryData {
  const { nx, ny, nz, vx, vy, vz, pressure } = flow;
  if (voxelGrid.nx !== nx || voxelGrid.ny !== ny || voxelGrid.nz !== nz) {
    throw new Error(
      `FlowField dimensions [${nx}, ${ny}, ${nz}] do not match VoxelGrid dimensions [${voxelGrid.nx}, ${voxelGrid.ny}, ${voxelGrid.nz}].`
    );
  }
  const expectedCells = nx * ny * nz;
  if (
    voxelGrid.mask.length !== expectedCells ||
    vx.length !== expectedCells ||
    vy.length !== expectedCells ||
    vz.length !== expectedCells ||
    pressure.length !== expectedCells
  ) {
    throw new Error(`FlowField and VoxelGrid buffer lengths must equal nx * ny * nz (${expectedCells}).`);
  }
  if (!Number.isInteger(targetStreamlines) || targetStreamlines < 1) {
    throw new Error(`Invalid targetStreamlines: ${targetStreamlines}. Expected an integer >= 1.`);
  }

  const axis = buildAxisFrame(direction);
  const rand = createMulberry32(DEFAULT_SEED);
  const obsBounds = computeObstacleBounds(voxelGrid.mask, nx, ny, nz);
  const envelope = computeFlowEnvelope([nx, ny, nz], obsBounds.min, obsBounds.max, axis);
  const seeds = generateSeeds(
    flow,
    voxelGrid.mask,
    obsBounds.min,
    obsBounds.max,
    envelope,
    axis,
    targetStreamlines,
    rand
  );

  const backCoords = new Float32Array(MAX_BACKWARD_STEPS * 3);
  const backPressures = new Float32Array(MAX_BACKWARD_STEPS);
  const fwdCoords = new Float32Array(MAX_FORWARD_STEPS * 3);
  const fwdPressures = new Float32Array(MAX_FORWARD_STEPS);

  const sampleSeed: FlowSample = { vx: 0, vy: 0, vz: 0, pressure: 0, valid: false };
  const sampleA: FlowSample = { vx: 0, vy: 0, vz: 0, pressure: 0, valid: false };
  const sampleB: FlowSample = { vx: 0, vy: 0, vz: 0, pressure: 0, valid: false };

  const polylines: PolylineBuffer[] = [];
  let totalPoints = 0;
  let totalQuads = 0;
  let maxPolyPoints = 0;

  const seedCount = seeds.length / 3;
  for (let s = 0; s < seedCount; s++) {
    const sb = s * 3;
    const sx = seeds[sb];
    const sy = seeds[sb + 1];
    const sz = seeds[sb + 2];

    if (!isInsideFlowEnvelope(sx, sy, sz, envelope)) continue;
    sampleFlow(flow, voxelGrid.mask, sx, sy, sz, sampleSeed);
    if (!sampleSeed.valid) continue;

    const seedSpeedSq =
      sampleSeed.vx * sampleSeed.vx +
      sampleSeed.vy * sampleSeed.vy +
      sampleSeed.vz * sampleSeed.vz;
    if (seedSpeedSq < MIN_SPEED_SQ) continue;

    const backCount = traceOneDirection(
      flow,
      voxelGrid.mask,
      envelope,
      sx,
      sy,
      sz,
      sampleSeed,
      -1,
      MAX_BACKWARD_STEPS,
      sampleA,
      sampleB,
      backCoords,
      backPressures
    );

    const fwdCount = traceOneDirection(
      flow,
      voxelGrid.mask,
      envelope,
      sx,
      sy,
      sz,
      sampleSeed,
      1,
      MAX_FORWARD_STEPS,
      sampleA,
      sampleB,
      fwdCoords,
      fwdPressures
    );

    const nPts = backCount + 1 + fwdCount;
    if (nPts < MIN_POLYLINE_POINTS) continue;

    const coords = new Float32Array(nPts * 3);
    const pressures = new Float32Array(nPts);
    let cursor = 0;

    // Reverse backward trace so polyline proceeds monotonically upstream -> downstream
    for (let i = backCount - 1; i >= 0; i--) {
      const src = i * 3;
      const dst = cursor * 3;
      coords[dst] = backCoords[src];
      coords[dst + 1] = backCoords[src + 1];
      coords[dst + 2] = backCoords[src + 2];
      pressures[cursor] = backPressures[i];
      cursor++;
    }

    // Seed point
    {
      const dst = cursor * 3;
      coords[dst] = sx;
      coords[dst + 1] = sy;
      coords[dst + 2] = sz;
      pressures[cursor] = sampleSeed.pressure;
      cursor++;
    }

    // Forward trace
    for (let i = 0; i < fwdCount; i++) {
      const src = i * 3;
      const dst = cursor * 3;
      coords[dst] = fwdCoords[src];
      coords[dst + 1] = fwdCoords[src + 1];
      coords[dst + 2] = fwdCoords[src + 2];
      pressures[cursor] = fwdPressures[i];
      cursor++;
    }

    polylines.push({ coords, pressures, count: nPts });
    totalPoints += nPts;
    totalQuads += nPts - 1;
    if (nPts > maxPolyPoints) maxPolyPoints = nPts;
  }

  const numVerts = totalPoints * 2;
  const positions = new Float32Array(numVerts * 3);
  const tangents = new Float32Array(numVerts * 3);
  const colors = new Float32Array(numVerts * 3);
  const ribbonMeta = new Float32Array(numVerts * 4);
  const revealProgress = new Float32Array(numVerts);
  const indices = new Uint32Array(totalQuads * 6);

  if (polylines.length === 0) {
    return {
      positions,
      tangents,
      colors,
      ribbonMeta,
      revealProgress,
      indices,
      streamlineCount: 0,
    };
  }

  const scratchCoords = new Float32Array(maxPolyPoints * 3);
  const scratchPressures = new Float32Array(maxPolyPoints);
  const polyArcLengths = new Float32Array(maxPolyPoints);

  const fallbackTangent: [number, number, number] = [0, 0, 0];
  fallbackTangent[axis.flowAxis] = axis.flowSign;

    const worldPt: [number, number, number] = [0, 0, 0];
  const rgb: [number, number, number] = [0, 0, 0];
  const effectiveModelScaleFraction = voxelGrid.modelScaleFraction ?? DEFAULT_MODEL_SCALE_FRACTION;

  let vertCursor = 0;
  let indexCursor = 0;

  for (let pIdx = 0; pIdx < polylines.length; pIdx++) {
    const poly = polylines[pIdx];
    const nPts = poly.count;
    const baseVert = vertCursor;
    const seedPhase = rand() * Math.PI * 2;

    // Step 1: Smooth interior polyline coordinates (4 passes) and pressure (2 passes)
    smoothPolyline(poly, scratchCoords, scratchPressures);

    // Step 2: Map smoothed points to world coordinates, pressure RGB, and cumulative arc lengths
    let arcLength = 0;
    let prevWx = 0;
    let prevWy = 0;
    let prevWz = 0;

    for (let k = 0; k < nPts; k++) {
      const src = k * 3;
      gridToWorld(
        poly.coords[src],
        poly.coords[src + 1],
        poly.coords[src + 2],
        nx,
        ny,
        nz,
        worldPt,
        effectiveModelScaleFraction,
        voxelGrid.gridCenter
      );
      const wx = worldPt[0];
      const wy = worldPt[1];
      const wz = worldPt[2];

      if (k > 0) {
        arcLength += Math.hypot(wx - prevWx, wy - prevWy, wz - prevWz);
      }
      polyArcLengths[k] = arcLength;
      prevWx = wx;
      prevWy = wy;
      prevWz = wz;

      pressureToRgb(poly.pressures[k], rgb);

      const v0 = baseVert + k * 2;
      const v1 = v0 + 1;
      const v0p = v0 * 3;
      const v1p = v1 * 3;

      positions[v0p] = wx;
      positions[v0p + 1] = wy;
      positions[v0p + 2] = wz;
      positions[v1p] = wx;
      positions[v1p + 1] = wy;
      positions[v1p + 2] = wz;

      colors[v0p] = rgb[0];
      colors[v0p + 1] = rgb[1];
      colors[v0p + 2] = rgb[2];
      colors[v1p] = rgb[0];
      colors[v1p + 1] = rgb[1];
      colors[v1p + 2] = rgb[2];
    }

    // Populate ribbonMeta using normalized arc-length fraction for 12% head / 22% tail smooth tapers
    const totalLength = polyArcLengths[nPts - 1];
    for (let k = 0; k < nPts; k++) {
      const pointArc = polyArcLengths[k];
      const u = totalLength > 1e-6 ? pointArc / totalLength : nPts > 1 ? k / (nPts - 1) : 0;
      const fadeIn = smoothstep01(u / FADE_IN_FRACTION);
      const fadeOut = smoothstep01((1.0 - u) / FADE_OUT_FRACTION);
      const fadeEnd = fadeIn * fadeOut;

      const v0 = baseVert + k * 2;
      revealProgress[v0] = u;
      revealProgress[v0 + 1] = u;

      const v0m = v0 * 4;
      const v1m = v0m + 4;

      ribbonMeta[v0m] = pointArc;
      ribbonMeta[v0m + 1] = -1;
      ribbonMeta[v0m + 2] = seedPhase;
      ribbonMeta[v0m + 3] = fadeEnd;

      ribbonMeta[v1m] = pointArc;
      ribbonMeta[v1m + 1] = 1;
      ribbonMeta[v1m + 2] = seedPhase;
      ribbonMeta[v1m + 3] = fadeEnd;
    }

    // Step 3: Recompute smooth central-difference unit tangents from smoothed positions
    let lastTx = fallbackTangent[0];
    let lastTy = fallbackTangent[1];
    let lastTz = fallbackTangent[2];

    for (let k = 0; k < nPts; k++) {
      const prevK = k > 0 ? k - 1 : 0;
      const nextK = k + 1 < nPts ? k + 1 : nPts - 1;
      const pPrev = (baseVert + prevK * 2) * 3;
      const pNext = (baseVert + nextK * 2) * 3;

      const dx = positions[pNext] - positions[pPrev];
      const dy = positions[pNext + 1] - positions[pPrev + 1];
      const dz = positions[pNext + 2] - positions[pPrev + 2];
      const len = Math.hypot(dx, dy, dz);

      let tx: number;
      let ty: number;
      let tz: number;
      if (len > 1e-8 && Number.isFinite(len)) {
        const inv = 1.0 / len;
        tx = dx * inv;
        ty = dy * inv;
        tz = dz * inv;
        lastTx = tx;
        lastTy = ty;
        lastTz = tz;
      } else {
        tx = lastTx;
        ty = lastTy;
        tz = lastTz;
      }

      const v0p = (baseVert + k * 2) * 3;
      const v1p = v0p + 3;
      tangents[v0p] = tx;
      tangents[v0p + 1] = ty;
      tangents[v0p + 2] = tz;
      tangents[v1p] = tx;
      tangents[v1p + 1] = ty;
      tangents[v1p + 2] = tz;
    }

    // Step 4: Emit triangle strip indices as clean per-streamline triangle quads
    for (let k = 0; k < nPts - 1; k++) {
      const a0 = baseVert + k * 2;
      const a1 = a0 + 1;
      const b0 = a0 + 2;
      const b1 = a0 + 3;

      indices[indexCursor++] = a0;
      indices[indexCursor++] = a1;
      indices[indexCursor++] = b0;

      indices[indexCursor++] = a1;
      indices[indexCursor++] = b1;
      indices[indexCursor++] = b0;
    }

    vertCursor += nPts * 2;
  }

  return {
    positions,
    tangents,
    colors,
    ribbonMeta,
    revealProgress,
    indices,
    streamlineCount: polylines.length,
  };
}
