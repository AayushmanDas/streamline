import type { FlowField, WindDirection } from './lbmSolver';
import type { VoxelGrid } from './voxelizer';

export interface AdvectionOptions {
  numParticles: number; // e.g., 1500 (iGPU) to 4500 (dGPU)
  trailLength: number; // vertices per streamline ribbon/trail, e.g., 24
  speedMultiplier?: number; // default 1.0
  seed?: number; // deterministic PRNG seed, default 42
}

export interface StreamlineBuffers {
  /** World-space positions for all trail segments: size numParticles * (trailLength - 1) * 2 * 3 */
  segmentPositions: Float32Array;
  /** RGBA vertex colors (including head-to-tail alpha fade): size numParticles * (trailLength - 1) * 2 * 4 */
  segmentColors: Float32Array;
  activeSegments: number;
}

export interface FlowSample {
  vx: number;
  vy: number;
  vz: number;
  pressure: number;
  valid: boolean;
}

export type MutableVec3 = [number, number, number] | Float32Array | number[];

const DEFAULT_MODEL_SCALE_FRACTION = 0.35;
const TARGET_WORLD_MODEL_EXTENT = 2.0;
const DEFAULT_SPEED_MULTIPLIER = 1.0;
const DEFAULT_SEED = 42;
const MAX_FRAME_DT_SECONDS = 0.05;
const GRID_TIME_SCALE = 150.0;
const MAX_SUBSTEP_DISPLACEMENT = 0.75;
const MAX_SUBSTEP_DISPLACEMENT_SQ = MAX_SUBSTEP_DISPLACEMENT * MAX_SUBSTEP_DISPLACEMENT;
const TARGET_SUBSTEP_DISPLACEMENT = 0.5;
const MAX_SUBSTEPS = 16;
const MIN_SPEED_SQ = 1e-4 * 1e-4;
const CENTRAL_SPAWN_FRACTION = 0.75;
const DEFAULT_REF_SPEED = 0.08;
const MAX_SPAWN_ATTEMPTS = 8;

const COLOR_STOPS: readonly [number, number, number, number][] = [
  [-1.0, 0.06, 0.35, 1.0], // deep low-pressure blue
  [-0.45, 0.0, 0.85, 0.95], // cyan
  [0.0, 0.12, 0.88, 0.38], // ambient green
  [0.45, 1.0, 0.82, 0.06], // amber yellow
  [1.0, 1.0, 0.14, 0.1], // high-pressure stagnation red
];

/**
 * Computes world-space size of 1 grid voxel such that the normalized obstacle
 * longest axis (`Math.min(nx, ny, nz) * 0.35` voxels in `voxelizer.ts`) maps to `2.0` world units.
 */
export function getVoxelWorldSize(
  nx: number,
  ny: number,
  nz: number,
  modelScaleFraction = DEFAULT_MODEL_SCALE_FRACTION
): number {
  const minDim = Math.min(nx, ny, nz);
  return TARGET_WORLD_MODEL_EXTENT / (minDim * modelScaleFraction);
}

/**
 * Maps continuous grid coordinates `(gx, gy, gz)` in `[0, nx) x [0, ny) x [0, nz)`
 * into centered world coordinates where the voxelized obstacle spans `2.0` world units.
 */
export function gridToWorld<T extends MutableVec3>(
  gx: number,
  gy: number,
  gz: number,
  nx: number,
  ny: number,
  nz: number,
  out: T,
  modelScaleFraction = DEFAULT_MODEL_SCALE_FRACTION,
  gridCenter?: readonly [number, number, number]
): T {
  const voxelSize = getVoxelWorldSize(nx, ny, nz, modelScaleFraction);
  const cx = gridCenter ? gridCenter[0] : nx * 0.5;
  const cy = gridCenter ? gridCenter[1] : ny * 0.5;
  const cz = gridCenter ? gridCenter[2] : nz * 0.5;
  out[0] = (gx - cx) * voxelSize;
  out[1] = (gy - cy) * voxelSize;
  out[2] = (gz - cz) * voxelSize;
  return out;
}

/**
 * Inverse of `gridToWorld`: maps centered world coordinates `(wx, wy, wz)`
 * back into continuous voxel grid coordinates.
 */
export function worldToGrid<T extends MutableVec3>(
  wx: number,
  wy: number,
  wz: number,
  nx: number,
  ny: number,
  nz: number,
  out: T,
  modelScaleFraction = DEFAULT_MODEL_SCALE_FRACTION,
  gridCenter?: readonly [number, number, number]
): T {
  const invVoxelSize = 1.0 / getVoxelWorldSize(nx, ny, nz, modelScaleFraction);
  const cx = gridCenter ? gridCenter[0] : nx * 0.5;
  const cy = gridCenter ? gridCenter[1] : ny * 0.5;
  const cz = gridCenter ? gridCenter[2] : nz * 0.5;
  out[0] = wx * invVoxelSize + cx;
  out[1] = wy * invVoxelSize + cy;
  out[2] = wz * invVoxelSize + cz;
  return out;
}

/**
 * Clamps normalized pressure `p` to `[-1, 1]` and piecewise-linearly interpolates
 * across the 5-stop blue -> cyan -> green -> amber -> red colormap into `out`.
 */
export function pressureToRgb<T extends MutableVec3>(p: number, out: T): T {
  const clamped = Number.isNaN(p) ? 0 : p <= -1 ? -1 : p >= 1 ? 1 : p;

  for (let i = 0; i < COLOR_STOPS.length - 1; i++) {
    const s0 = COLOR_STOPS[i];
    const s1 = COLOR_STOPS[i + 1];
    if (clamped <= s1[0] || i === COLOR_STOPS.length - 2) {
      const span = s1[0] - s0[0];
      const t = span > 0 ? (clamped - s0[0]) / span : 0;
      out[0] = s0[1] + (s1[1] - s0[1]) * t;
      out[1] = s0[2] + (s1[2] - s0[2]) * t;
      out[2] = s0[3] + (s1[3] - s0[3]) * t;
      return out;
    }
  }

  return out;
}

/**
 * Performs trilinear interpolation of `(vx, vy, vz, pressure)` at continuous grid coordinates `(gx, gy, gz)`.
 * Marks `out.valid = false` and zeroes fields if out of `[0, nx-1] x [0, ny-1] x [0, nz-1]` or if the
 * nearest voxel is solid (`mask === 1`).
 */
export function sampleFlow(
  flow: FlowField,
  mask: Uint8Array,
  gx: number,
  gy: number,
  gz: number,
  out: FlowSample
): FlowSample {
  const { nx, ny, nz, vx, vy, vz, pressure } = flow;

  if (
    !Number.isFinite(gx) ||
    !Number.isFinite(gy) ||
    !Number.isFinite(gz) ||
    gx < 0 ||
    gx > nx - 1 ||
    gy < 0 ||
    gy > ny - 1 ||
    gz < 0 ||
    gz > nz - 1
  ) {
    out.vx = 0;
    out.vy = 0;
    out.vz = 0;
    out.pressure = 0;
    out.valid = false;
    return out;
  }

  const nearX = Math.round(gx);
  const nearY = Math.round(gy);
  const nearZ = Math.round(gz);
  const strideZ = nx * ny;

  if (mask[nearX + nx * nearY + strideZ * nearZ] === 1) {
    out.vx = 0;
    out.vy = 0;
    out.vz = 0;
    out.pressure = 0;
    out.valid = false;
    return out;
  }

  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const z0 = Math.floor(gz);
  const x1 = x0 + 1 < nx ? x0 + 1 : x0;
  const y1 = y0 + 1 < ny ? y0 + 1 : y0;
  const z1 = z0 + 1 < nz ? z0 + 1 : z0;

  const tx = gx - x0;
  const ty = gy - y0;
  const tz = gz - z0;
  const itx = 1.0 - tx;
  const ity = 1.0 - ty;
  const itz = 1.0 - tz;

  const yOff0 = nx * y0;
  const yOff1 = nx * y1;
  const zOff0 = strideZ * z0;
  const zOff1 = strideZ * z1;

  const i000 = x0 + yOff0 + zOff0;
  const i100 = x1 + yOff0 + zOff0;
  const i010 = x0 + yOff1 + zOff0;
  const i110 = x1 + yOff1 + zOff0;
  const i001 = x0 + yOff0 + zOff1;
  const i101 = x1 + yOff0 + zOff1;
  const i011 = x0 + yOff1 + zOff1;
  const i111 = x1 + yOff1 + zOff1;

  const w000 = itx * ity * itz;
  const w100 = tx * ity * itz;
  const w010 = itx * ty * itz;
  const w110 = tx * ty * itz;
  const w001 = itx * ity * tz;
  const w101 = tx * ity * tz;
  const w011 = itx * ty * tz;
  const w111 = tx * ty * tz;

  out.vx =
    vx[i000] * w000 +
    vx[i100] * w100 +
    vx[i010] * w010 +
    vx[i110] * w110 +
    vx[i001] * w001 +
    vx[i101] * w101 +
    vx[i011] * w011 +
    vx[i111] * w111;

  out.vy =
    vy[i000] * w000 +
    vy[i100] * w100 +
    vy[i010] * w010 +
    vy[i110] * w110 +
    vy[i001] * w001 +
    vy[i101] * w101 +
    vy[i011] * w011 +
    vy[i111] * w111;

  out.vz =
    vz[i000] * w000 +
    vz[i100] * w100 +
    vz[i010] * w010 +
    vz[i110] * w110 +
    vz[i001] * w001 +
    vz[i101] * w101 +
    vz[i011] * w011 +
    vz[i111] * w111;

  out.pressure =
    pressure[i000] * w000 +
    pressure[i100] * w100 +
    pressure[i010] * w010 +
    pressure[i110] * w110 +
    pressure[i001] * w001 +
    pressure[i101] * w101 +
    pressure[i011] * w011 +
    pressure[i111] * w111;

  out.valid = true;
  return out;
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

interface AxisDescriptor {
  flowAxis: 0 | 1 | 2;
  uAxis: 0 | 1 | 2;
  vAxis: 0 | 1 | 2;
  flowDim: number;
  spawnAlongMin: number;
  spawnAlongMax: number;
  minU: number;
  maxU: number;
  minV: number;
  maxV: number;
}

function buildAxisDescriptor(nx: number, ny: number, nz: number, direction: WindDirection): AxisDescriptor {
  const dims = [nx, ny, nz] as const;

  let flowAxis: 0 | 1 | 2;
  let positiveDir: boolean;
  let uAxis: 0 | 1 | 2;
  let vAxis: 0 | 1 | 2;

  switch (direction) {
    case '+x':
      flowAxis = 0;
      positiveDir = true;
      uAxis = 1;
      vAxis = 2;
      break;
    case '-x':
      flowAxis = 0;
      positiveDir = false;
      uAxis = 1;
      vAxis = 2;
      break;
    case '+y':
      flowAxis = 1;
      positiveDir = true;
      uAxis = 0;
      vAxis = 2;
      break;
    case '-y':
      flowAxis = 1;
      positiveDir = false;
      uAxis = 0;
      vAxis = 2;
      break;
    case '+z':
      flowAxis = 2;
      positiveDir = true;
      uAxis = 0;
      vAxis = 1;
      break;
    case '-z':
      flowAxis = 2;
      positiveDir = false;
      uAxis = 0;
      vAxis = 1;
      break;
    default:
      throw new Error(`Unsupported wind direction: ${String(direction)}.`);
  }

  const flowDim = dims[flowAxis];
  const uDim = dims[uAxis];
  const vDim = dims[vAxis];

  let spawnAlongMin: number;
  let spawnAlongMax: number;
  if (positiveDir) {
    spawnAlongMin = Math.min(1, flowDim - 1);
    spawnAlongMax = Math.min(2, flowDim - 1);
  } else {
    spawnAlongMax = Math.max(0, flowDim - 2);
    spawnAlongMin = Math.max(0, flowDim - 3);
  }

  // Central 75% along both transverse axes, strictly inside [0, dim - 1].
  const insetFrac = (1.0 - CENTRAL_SPAWN_FRACTION) * 0.5;
  const minU = (uDim - 1) * insetFrac;
  const maxU = (uDim - 1) * (1.0 - insetFrac);
  const minV = (vDim - 1) * insetFrac;
  const maxV = (vDim - 1) * (1.0 - insetFrac);

  return {
    flowAxis,
    uAxis,
    vAxis,
    flowDim,
    spawnAlongMin,
    spawnAlongMax,
    minU,
    maxU,
    minV,
    maxV,
  };
}

function measureFlowSpeedStats(flow: FlowField, mask: Uint8Array): { maxSpeed: number; refSpeed: number } {
  const { vx, vy, vz } = flow;
  const total = mask.length;
  let maxSpeedSq = 0;
  let speedSum = 0;
  let activeCount = 0;

  for (let i = 0; i < total; i++) {
    if (mask[i] !== 0) {
      continue;
    }
    const speedSq = vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
    if (speedSq > maxSpeedSq) {
      maxSpeedSq = speedSq;
    }
    if (speedSq > MIN_SPEED_SQ) {
      speedSum += Math.sqrt(speedSq);
      activeCount++;
    }
  }

  const maxSpeed = Math.sqrt(maxSpeedSq);
  const refSpeed = activeCount > 0 ? speedSum / activeCount : DEFAULT_REF_SPEED;
  return { maxSpeed, refSpeed: Math.max(refSpeed, 0.02) };
}

/**
 * Headless zero-allocation 3D streamline particle-advection and pressure-colormap engine.
 * Integrates particles in lattice grid space with RK2 midpoint stepping and packs
 * world-space segment buffers for `THREE.LineSegments`.
 */
export class StreamlineSystem {
  private readonly flow: FlowField;
  private readonly mask: Uint8Array;
  private readonly axisDesc: AxisDescriptor;

  private readonly numParticles: number;
  private readonly trailLength: number;
  private readonly segmentsPerParticle: number;
  private readonly speedMultiplier: number;
  private readonly seed: number;

  private readonly maxFlowSpeed: number;
  private readonly maxAge: number;
  private readonly strataCols: number;
  private readonly strataRows: number;

  // Per-particle state
  private readonly posX: Float32Array;
  private readonly posY: Float32Array;
  private readonly posZ: Float32Array;
  private readonly age: Float32Array;
  private readonly headSlot: Uint16Array;

  // Trail ring buffer: 6 floats per slot (wx, wy, wz, r, g, b)
  private readonly trailStride: number;
  private readonly trailData: Float32Array;
  private readonly alphaLut: Float32Array;

  // Pre-allocated output buffers
  private readonly buffers: StreamlineBuffers;

  // Reusable scratch objects (zero per-step allocations)
  private readonly sample1: FlowSample = { vx: 0, vy: 0, vz: 0, pressure: 0, valid: false };
  private readonly sample2: FlowSample = { vx: 0, vy: 0, vz: 0, pressure: 0, valid: false };
  private readonly sampleNext: FlowSample = { vx: 0, vy: 0, vz: 0, pressure: 0, valid: false };
  private readonly scratchSpawn: [number, number, number] = [0, 0, 0];
  private readonly scratchWorld: [number, number, number] = [0, 0, 0];
  private readonly scratchRgb: [number, number, number] = [0, 0, 0];

  private rand: () => number;

  constructor(flow: FlowField, grid: VoxelGrid, direction: WindDirection, options: AdvectionOptions) {
    const { nx, ny, nz } = flow;
    if (grid.nx !== nx || grid.ny !== ny || grid.nz !== nz) {
      throw new Error(
        `FlowField dimensions [${nx}, ${ny}, ${nz}] do not match VoxelGrid dimensions [${grid.nx}, ${grid.ny}, ${grid.nz}].`
      );
    }
    const expectedCells = nx * ny * nz;
    if (
      grid.mask.length !== expectedCells ||
      flow.vx.length !== expectedCells ||
      flow.vy.length !== expectedCells ||
      flow.vz.length !== expectedCells ||
      flow.pressure.length !== expectedCells
    ) {
      throw new Error(`FlowField and VoxelGrid buffer lengths must equal nx * ny * nz (${expectedCells}).`);
    }

    const { numParticles, trailLength } = options;
    if (!Number.isInteger(numParticles) || numParticles < 1) {
      throw new Error(`Invalid numParticles: ${numParticles}. Expected an integer >= 1.`);
    }
    if (!Number.isInteger(trailLength) || trailLength < 2) {
      throw new Error(`Invalid trailLength: ${trailLength}. Expected an integer >= 2.`);
    }

    const speedMultiplier = options.speedMultiplier ?? DEFAULT_SPEED_MULTIPLIER;
    if (!Number.isFinite(speedMultiplier) || speedMultiplier < 0) {
      throw new Error(`Invalid speedMultiplier: ${speedMultiplier}. Expected a finite non-negative number.`);
    }

    const seed = options.seed ?? DEFAULT_SEED;

    this.flow = flow;
    this.mask = grid.mask;
    this.axisDesc = buildAxisDescriptor(nx, ny, nz, direction);
    this.numParticles = numParticles;
    this.trailLength = trailLength;
    this.segmentsPerParticle = trailLength - 1;
    this.speedMultiplier = speedMultiplier;
    this.seed = seed;

    const { maxSpeed, refSpeed } = measureFlowSpeedStats(flow, grid.mask);
    this.maxFlowSpeed = maxSpeed;
    this.maxAge = (1.5 * this.axisDesc.flowDim) / refSpeed;

    const uSpan = Math.max(this.axisDesc.maxU - this.axisDesc.minU, 1e-6);
    const vSpan = Math.max(this.axisDesc.maxV - this.axisDesc.minV, 1e-6);
    this.strataCols = Math.max(1, Math.round(Math.sqrt(numParticles * (uSpan / vSpan))));
    this.strataRows = Math.max(1, Math.ceil(numParticles / this.strataCols));

    this.posX = new Float32Array(numParticles);
    this.posY = new Float32Array(numParticles);
    this.posZ = new Float32Array(numParticles);
    this.age = new Float32Array(numParticles);
    this.headSlot = new Uint16Array(numParticles);

    this.trailStride = trailLength * 6;
    this.trailData = new Float32Array(numParticles * this.trailStride);

    this.alphaLut = new Float32Array(trailLength);
    for (let k = 0; k < trailLength; k++) {
      const t = k / this.segmentsPerParticle;
      this.alphaLut[k] = Math.sin(t * Math.PI) * 0.85 + 0.15 * t;
    }

    const activeSegments = numParticles * this.segmentsPerParticle;
    this.buffers = {
      segmentPositions: new Float32Array(activeSegments * 2 * 3),
      segmentColors: new Float32Array(activeSegments * 2 * 4),
      activeSegments,
    };

    this.rand = createMulberry32(this.seed);
    this.reset();
  }

  /**
   * Resets all particles to deterministic upstream stratified spawn points with staggered ages
   * and populates the output buffers.
   */
  public reset(): void {
    this.rand = createMulberry32(this.seed);
    for (let p = 0; p < this.numParticles; p++) {
      this.respawnParticle(p);
      // Stagger initial particle ages evenly across [0, maxAge) so trails don't respawn in sync.
      this.age[p] = ((p + this.rand()) / this.numParticles) * this.maxAge;
      this.writeParticleSegments(p);
    }
  }

  /**
   * Advances all streamline particles by `dtSeconds` (clamped to `<= 0.05`).
   * Returns immediately without modifying state if `dtSeconds <= 0` for clean Pause support.
   */
  public step(dtSeconds: number): StreamlineBuffers {
    if (!Number.isFinite(dtSeconds) || dtSeconds <= 0) {
      return this.buffers;
    }

    const dtClamped = dtSeconds > MAX_FRAME_DT_SECONDS ? MAX_FRAME_DT_SECONDS : dtSeconds;
    const totalDtGrid = dtClamped * this.speedMultiplier * GRID_TIME_SCALE;
    if (totalDtGrid <= 0) {
      return this.buffers;
    }

    const estimatedDisp = totalDtGrid * this.maxFlowSpeed;
    const substeps = Math.min(
      MAX_SUBSTEPS,
      Math.max(1, Math.ceil(estimatedDisp / TARGET_SUBSTEP_DISPLACEMENT))
    );
    const subDt = totalDtGrid / substeps;
    const halfSubDt = 0.5 * subDt;

    for (let p = 0; p < this.numParticles; p++) {
      for (let s = 0; s < substeps; s++) {
        const px = this.posX[p];
        const py = this.posY[p];
        const pz = this.posZ[p];

        const s1 = sampleFlow(this.flow, this.mask, px, py, pz, this.sample1);
        if (!s1.valid) {
          this.respawnParticle(p);
          break;
        }

        const speed1Sq = s1.vx * s1.vx + s1.vy * s1.vy + s1.vz * s1.vz;
        if (speed1Sq < MIN_SPEED_SQ) {
          this.respawnParticle(p);
          break;
        }

        // RK2 midpoint sample
        const mx = px + halfSubDt * s1.vx;
        const my = py + halfSubDt * s1.vy;
        const mz = pz + halfSubDt * s1.vz;
        const s2 = sampleFlow(this.flow, this.mask, mx, my, mz, this.sample2);
        if (!s2.valid) {
          this.respawnParticle(p);
          break;
        }

        let dx = subDt * s2.vx;
        let dy = subDt * s2.vy;
        let dz = subDt * s2.vz;
        const dispSq = dx * dx + dy * dy + dz * dz;
        if (dispSq > MAX_SUBSTEP_DISPLACEMENT_SQ) {
          const scale = MAX_SUBSTEP_DISPLACEMENT / Math.sqrt(dispSq);
          dx *= scale;
          dy *= scale;
          dz *= scale;
        }

        const nextX = px + dx;
        const nextY = py + dy;
        const nextZ = pz + dz;
        const nextSample = sampleFlow(this.flow, this.mask, nextX, nextY, nextZ, this.sampleNext);
        const nextAge = this.age[p] + subDt;

        if (!nextSample.valid || nextAge >= this.maxAge) {
          this.respawnParticle(p);
          break;
        }

        this.posX[p] = nextX;
        this.posY[p] = nextY;
        this.posZ[p] = nextZ;
        this.age[p] = nextAge;
        this.pushTrailSample(p, nextX, nextY, nextZ, nextSample.pressure);
      }

      this.writeParticleSegments(p);
    }

    return this.buffers;
  }

  private respawnParticle(p: number): void {
    const desc = this.axisDesc;
    const su = p % this.strataCols;
    const sv = Math.floor(p / this.strataCols) % this.strataRows;
    const uSpan = desc.maxU - desc.minU;
    const vSpan = desc.maxV - desc.minV;
    const alongSpan = desc.spawnAlongMax - desc.spawnAlongMin;

    let gx = 0;
    let gy = 0;
    let gz = 0;
    let pressure = 0;

    for (let attempt = 0; attempt < MAX_SPAWN_ATTEMPTS; attempt++) {
      this.scratchSpawn[desc.flowAxis] = desc.spawnAlongMin + this.rand() * alongSpan;
      this.scratchSpawn[desc.uAxis] = desc.minU + ((su + this.rand()) / this.strataCols) * uSpan;
      this.scratchSpawn[desc.vAxis] = desc.minV + ((sv + this.rand()) / this.strataRows) * vSpan;

      gx = this.scratchSpawn[0];
      gy = this.scratchSpawn[1];
      gz = this.scratchSpawn[2];

      const check = sampleFlow(this.flow, this.mask, gx, gy, gz, this.sample1);
      if (check.valid) {
        pressure = check.pressure;
        break;
      }
    }

    this.posX[p] = gx;
    this.posY[p] = gy;
    this.posZ[p] = gz;
    this.age[p] = 0;
    this.headSlot[p] = this.trailLength - 1;

    gridToWorld(gx, gy, gz, this.flow.nx, this.flow.ny, this.flow.nz, this.scratchWorld);
    pressureToRgb(pressure, this.scratchRgb);

    const wx = this.scratchWorld[0];
    const wy = this.scratchWorld[1];
    const wz = this.scratchWorld[2];
    const r = this.scratchRgb[0];
    const g = this.scratchRgb[1];
    const b = this.scratchRgb[2];

    // Fill the entire trail ring buffer with the spawn point so respawns never stretch across space.
    const base = p * this.trailStride;
    for (let k = 0; k < this.trailLength; k++) {
      const slotOffset = base + k * 6;
      this.trailData[slotOffset] = wx;
      this.trailData[slotOffset + 1] = wy;
      this.trailData[slotOffset + 2] = wz;
      this.trailData[slotOffset + 3] = r;
      this.trailData[slotOffset + 4] = g;
      this.trailData[slotOffset + 5] = b;
    }
  }

  private pushTrailSample(p: number, gx: number, gy: number, gz: number, pressure: number): void {
    const nextHead = (this.headSlot[p] + 1) % this.trailLength;
    this.headSlot[p] = nextHead;

    gridToWorld(gx, gy, gz, this.flow.nx, this.flow.ny, this.flow.nz, this.scratchWorld);
    pressureToRgb(pressure, this.scratchRgb);

    const slotOffset = p * this.trailStride + nextHead * 6;
    this.trailData[slotOffset] = this.scratchWorld[0];
    this.trailData[slotOffset + 1] = this.scratchWorld[1];
    this.trailData[slotOffset + 2] = this.scratchWorld[2];
    this.trailData[slotOffset + 3] = this.scratchRgb[0];
    this.trailData[slotOffset + 4] = this.scratchRgb[1];
    this.trailData[slotOffset + 5] = this.scratchRgb[2];
  }

  private writeParticleSegments(p: number): void {
    const trailLength = this.trailLength;
    const segments = this.segmentsPerParticle;
    const baseData = p * this.trailStride;
    const head = this.headSlot[p];

    const segBase = p * segments;
    const posBuf = this.buffers.segmentPositions;
    const colBuf = this.buffers.segmentColors;
    const alphaLut = this.alphaLut;
    const trailData = this.trailData;

    for (let k = 0; k < segments; k++) {
      const slotA = (head + 1 + k) % trailLength;
      const slotB = (slotA + 1) % trailLength;

      const offA = baseData + slotA * 6;
      const offB = baseData + slotB * 6;

      const posOut = (segBase + k) * 6;
      posBuf[posOut] = trailData[offA];
      posBuf[posOut + 1] = trailData[offA + 1];
      posBuf[posOut + 2] = trailData[offA + 2];
      posBuf[posOut + 3] = trailData[offB];
      posBuf[posOut + 4] = trailData[offB + 1];
      posBuf[posOut + 5] = trailData[offB + 2];

      const colOut = (segBase + k) * 8;
      colBuf[colOut] = trailData[offA + 3];
      colBuf[colOut + 1] = trailData[offA + 4];
      colBuf[colOut + 2] = trailData[offA + 5];
      colBuf[colOut + 3] = alphaLut[k];
      colBuf[colOut + 4] = trailData[offB + 3];
      colBuf[colOut + 5] = trailData[offB + 4];
      colBuf[colOut + 6] = trailData[offB + 5];
      colBuf[colOut + 7] = alphaLut[k + 1];
    }
  }
}
