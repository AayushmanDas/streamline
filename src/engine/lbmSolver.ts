import type { VoxelGrid } from './voxelizer';

export type WindDirection = '+x' | '-x' | '+y' | '-y' | '+z' | '-z';

export interface FlowField {
  nx: number;
  ny: number;
  nz: number;
  /** Velocity components in lattice units, size nx * ny * nz */
  vx: Float32Array;
  vy: Float32Array;
  vz: Float32Array;
  /**
   * Normalized relative pressure in [-1, 1] for colormap rendering:
   * -1.0 = low pressure (blue), 0.0 = ambient freestream (green), +1.0 = high pressure stagnation (red).
   */
  pressure: Float32Array;
}

export interface FlowParameters {
  /** Physical airspeed in m/s (default 25, range 5..100) */
  airspeed: number;
  /** Physical air density in kg/m^3 (default 1.225, range 0.2..2.5) */
  density: number;
  /** Optional direct Reynolds number override; if null/undefined, derived from airspeed & density */
  reynoldsOverride?: number | null;
  /** Inflow pitch angle in degrees (default 0, range -25..25) */
  angleDeg: number;
  /** Uniform virtual wind-tunnel domain scale multiplier (default 1.0, range 1.0..3.0) */
  domainScale: number;
}

export const DEFAULT_FLOW_PARAMETERS: FlowParameters = {
  airspeed: 25,
  density: 1.225,
  reynoldsOverride: null,
  angleDeg: 0,
  domainScale: 1.0,
};

export interface SolverOptions {
  direction: WindDirection;
  inletSpeed?: number; // default 0.08 (lattice Mach << 1 for stability)
  tau?: number; // BGK relaxation time, default 0.62 (kinematic viscosity nu = (tau - 0.5) / 3)
  angleDeg?: number; // inflow pitch angle in degrees, default 0
}

export interface LbmSolver {
  stepBatch(numSteps: number): void;
  extractFlowField(): FlowField;
}

export const D3Q19_Q = 19;
const W0 = 1 / 3;
const W1 = 1 / 18;
const W2 = 1 / 36;

/**
 * 19 discrete D3Q19 lattice velocity vectors:
 * - 0: rest (0, 0, 0), weight 1/3
 * - 1..6: face neighbors (±1,0,0), (0,±1,0), (0,0,±1), weight 1/18
 * - 7..18: edge neighbors (±1,±1,0), (±1,0,±1), (0,±1,±1), weight 1/36
 */
export const E: readonly (readonly [number, number, number])[] = [
  [0, 0, 0], // 0
  [1, 0, 0], // 1
  [-1, 0, 0], // 2
  [0, 1, 0], // 3
  [0, -1, 0], // 4
  [0, 0, 1], // 5
  [0, 0, -1], // 6
  [1, 1, 0], // 7
  [-1, -1, 0], // 8
  [1, -1, 0], // 9
  [-1, 1, 0], // 10
  [1, 0, 1], // 11
  [-1, 0, -1], // 12
  [1, 0, -1], // 13
  [-1, 0, 1], // 14
  [0, 1, 1], // 15
  [0, -1, -1], // 16
  [0, 1, -1], // 17
  [0, -1, 1], // 18
];

/** Lattice quadrature weights matching `E`. */
export const W: readonly number[] = [
  W0,
  W1,
  W1,
  W1,
  W1,
  W1,
  W1,
  W2,
  W2,
  W2,
  W2,
  W2,
  W2,
  W2,
  W2,
  W2,
  W2,
  W2,
  W2,
];

/** Precomputed opposite direction indices where `E[OPP[i]] === -E[i]`. */
export const OPP: readonly number[] = E.map(([ex, ey, ez]) => {
  const oppIndex = E.findIndex(([ox, oy, oz]) => ox === -ex && oy === -ey && oz === -ez);
  if (oppIndex < 0) {
    throw new Error(`Missing opposite D3Q19 direction for (${ex}, ${ey}, ${ez}).`);
  }
  return oppIndex;
});

interface ResolvedSolverConfig {
  nx: number;
  ny: number;
  nz: number;
  totalCells: number;
  strideZ: number;
  dirX: -1 | 0 | 1;
  dirY: -1 | 0 | 1;
  dirZ: -1 | 0 | 1;
  uxInlet: number;
  uyInlet: number;
  uzInlet: number;
  outletX: number;
  outletY: number;
  outletZ: number;
  flowDim: number;
  flowAxis: 'x' | 'y' | 'z';
  inletSpeed: number;
  tau: number;
  inletEq: Float32Array;
}

const DEFAULT_INLET_SPEED = 0.08;
const DEFAULT_TAU = 0.62;
const CS_SQUARED = 1.0 / 3.0;
const MIN_U0_SQUARED = 1e-6;
const CP_TANH_SCALE = 0.16;
const SPONGE_LAYERS = 4;
const SPONGE_MAX_EXTRA_TAU = 0.35;
const SMAGORINSKY_CS = 0.14;
const SMAGORINSKY_COEFF = 18.0 * Math.SQRT2 * SMAGORINSKY_CS * SMAGORINSKY_CS;
const MIN_EFFECTIVE_TAU = 0.505;

const DIRECTION_VECTORS: Record<WindDirection, readonly [-1 | 0 | 1, -1 | 0 | 1, -1 | 0 | 1]> = {
  '+x': [1, 0, 0],
  '-x': [-1, 0, 0],
  '+y': [0, 1, 0],
  '-y': [0, -1, 0],
  '+z': [0, 0, 1],
  '-z': [0, 0, -1],
};

/**
 * Computes physical Reynolds number and maps flow parameters to stable lattice parameters.
 */
export function computeSolverParamsFromFlow(
  params: FlowParameters,
  charLengthVoxels: number
): { inletSpeed: number; tau: number; effectiveRe: number } {
  const computedRe = Math.max(200, Math.round((params.density * params.airspeed * 1.0) / 1.81e-5));
  const effectiveRe =
    params.reynoldsOverride !== null && params.reynoldsOverride !== undefined
      ? params.reynoldsOverride
      : computedRe;
  const inletSpeed = 0.065;
  const safeCharLength = Math.max(1, Number.isFinite(charLengthVoxels) ? charLengthVoxels : 1);
  const clampedRe = Math.min(Math.max(1, Number.isFinite(effectiveRe) ? effectiveRe : computedRe), 50000);
  const nuRaw = (inletSpeed * safeCharLength) / clampedRe;
  const nu = Math.max(0.004, Math.min(0.08, nuRaw));
  const tau = 0.5 + 3.0 * nu;
  return { inletSpeed, tau, effectiveRe };
}

/**
 * Computes the unit 3D inflow vector pitched by `angleDeg` around the transverse horizontal axis:
 * - ±x pitches in XY (positive pitches flow upward in +Y)
 * - ±z pitches in ZY (positive pitches flow upward in +Y)
 * - ±y tilts in YX (positive tilts flow toward +X)
 */
export function computeInletDirectionVector(
  direction: WindDirection,
  angleDeg = 0
): [number, number, number] {
  if (!DIRECTION_VECTORS[direction]) {
    throw new Error(`Unsupported wind direction: ${String(direction)}.`);
  }
  const rad = (angleDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);

  switch (direction) {
    case '+x':
      return [c, s, 0];
    case '-x':
      return [-c, s, 0];
    case '+z':
      return [0, s, c];
    case '-z':
      return [0, s, -c];
    case '+y':
      return [s, c, 0];
    case '-y':
      return [s, -c, 0];
  }
}

function computeEquilibriumInto(
  rho: number,
  ux: number,
  uy: number,
  uz: number,
  out: Float32Array,
  offset = 0
): void {
  const uuTerm = 1.5 * (ux * ux + uy * uy + uz * uz);
  for (let i = 0; i < D3Q19_Q; i++) {
    const [ex, ey, ez] = E[i];
    const eu = ex * ux + ey * uy + ez * uz;
    out[offset + i] = W[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - uuTerm);
  }
}

function resolveSolverConfig(grid: VoxelGrid, options: SolverOptions): ResolvedSolverConfig {
  const { nx, ny, nz, mask } = grid;
  if (!Number.isInteger(nx) || !Number.isInteger(ny) || !Number.isInteger(nz) || nx <= 0 || ny <= 0 || nz <= 0) {
    throw new Error(`Invalid VoxelGrid dimensions: [${nx}, ${ny}, ${nz}]. Expected positive integers.`);
  }
  const totalCells = nx * ny * nz;
  if (mask.length !== totalCells) {
    throw new Error(`VoxelGrid mask length (${mask.length}) does not match nx * ny * nz (${totalCells}).`);
  }

  const inletSpeed = options.inletSpeed ?? DEFAULT_INLET_SPEED;
  if (!Number.isFinite(inletSpeed) || inletSpeed < 0 || inletSpeed >= 0.5) {
    throw new Error(`Invalid inletSpeed: ${inletSpeed}. Expected a finite number in [0, 0.5).`);
  }

  const tau = options.tau ?? DEFAULT_TAU;
  if (!Number.isFinite(tau) || tau <= 0.5) {
    throw new Error(`Invalid relaxation time tau: ${tau}. Expected finite tau > 0.5.`);
  }

  const angleDeg = options.angleDeg ?? 0;
  if (!Number.isFinite(angleDeg) || angleDeg < -45 || angleDeg > 45) {
    throw new Error(`Invalid inflow angleDeg: ${angleDeg}. Expected finite number in [-45, 45].`);
  }

  const dirVec = DIRECTION_VECTORS[options.direction];
  if (!dirVec) {
    throw new Error(`Unsupported wind direction: ${String(options.direction)}.`);
  }

  const [dirX, dirY, dirZ] = dirVec;
  const [unitX, unitY, unitZ] = computeInletDirectionVector(options.direction, angleDeg);
  const uxInlet = unitX * inletSpeed;
  const uyInlet = unitY * inletSpeed;
  const uzInlet = unitZ * inletSpeed;

  const outletX = dirX > 0 ? nx - 1 : dirX < 0 ? 0 : -1;
  const outletY = dirY > 0 ? ny - 1 : dirY < 0 ? 0 : -1;
  const outletZ = dirZ > 0 ? nz - 1 : dirZ < 0 ? 0 : -1;
  const flowDim = dirX !== 0 ? nx : dirY !== 0 ? ny : nz;
  const flowAxis: 'x' | 'y' | 'z' = dirX !== 0 ? 'x' : dirY !== 0 ? 'y' : 'z';

  const inletEq = new Float32Array(D3Q19_Q);
  computeEquilibriumInto(1.0, uxInlet, uyInlet, uzInlet, inletEq);

  return {
    nx,
    ny,
    nz,
    totalCells,
    strideZ: nx * ny,
    dirX,
    dirY,
    dirZ,
    uxInlet,
    uyInlet,
    uzInlet,
    outletX,
    outletY,
    outletZ,
    flowDim,
    flowAxis,
    inletSpeed,
    tau,
    inletEq,
  };
}

/**
 * Removes the linear axial background pressure drop along the primary flow axis,
 * converts residual fluid density deviations to pressure coefficient `Cp = cs^2 * dRho / (0.5 * rho0 * u0^2)`,
 * and smoothly compresses `Cp` into `[-1, 1]` via `tanh(Cp / 0.16)`, zeroing solids.
 */
export function normalizePressureField(
  rho: Float32Array,
  mask: Uint8Array,
  pressure: Float32Array,
  nx: number,
  ny: number,
  nz: number,
  flowAxis: 'x' | 'y' | 'z',
  u0: number
): void {
  const flowAxisLen = flowAxis === 'x' ? nx : flowAxis === 'y' ? ny : nz;
  const sliceSum = new Float64Array(flowAxisLen);
  const sliceCount = new Uint32Array(flowAxisLen);

  let fluidCount = 0;
  let rhoSum = 0;
  const strideZ = nx * ny;

  for (let z = 0; z < nz; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < ny; y++) {
      const yzOff = zOff + y * nx;
      for (let x = 0; x < nx; x++) {
        const idx = yzOff + x;
        if (mask[idx] === 0) {
          const s = flowAxis === 'x' ? x : flowAxis === 'y' ? y : z;
          const r = rho[idx];
          sliceSum[s] += r;
          sliceCount[s]++;
          fluidCount++;
          rhoSum += r;
        }
      }
    }
  }

  if (fluidCount === 0) {
    pressure.fill(0);
    return;
  }

  const rho0 = rhoSum / fluidCount;
  const safeRho0 = Number.isFinite(rho0) && rho0 > 0.1 ? rho0 : 1.0;

  const sliceArea = flowAxis === 'x' ? ny * nz : flowAxis === 'y' ? nx * nz : nx * ny;
  let unobstructedSlices = 0;
  for (let s = 1; s < flowAxisLen - 1; s++) {
    if (sliceCount[s] === sliceArea) {
      unobstructedSlices++;
    }
  }
  const useUnobstructed = unobstructedSlices >= 2;

  let fitWeightSum = 0;
  let fitWeightedS = 0;
  let fitRhoSum = 0;
  for (let s = 0; s < flowAxisLen; s++) {
    if (useUnobstructed && (s === 0 || s === flowAxisLen - 1 || sliceCount[s] !== sliceArea)) {
      continue;
    }
    const cnt = sliceCount[s];
    if (cnt > 0) {
      fitWeightSum += cnt;
      fitWeightedS += cnt * s;
      fitRhoSum += sliceSum[s];
    }
  }

  const meanS = fitWeightSum > 0 ? fitWeightedS / fitWeightSum : 0;
  const meanR = fitWeightSum > 0 ? fitRhoSum / fitWeightSum : safeRho0;

  let varS = 0;
  let covSR = 0;
  for (let s = 0; s < flowAxisLen; s++) {
    if (useUnobstructed && (s === 0 || s === flowAxisLen - 1 || sliceCount[s] !== sliceArea)) {
      continue;
    }
    const cnt = sliceCount[s];
    if (cnt > 0) {
      const ds = s - meanS;
      varS += cnt * ds * ds;
      covSR += ds * (sliceSum[s] - cnt * meanR);
    }
  }
  const slope = varS > 1e-12 ? covSR / varS : 0;

  const trendPerSlice = new Float64Array(flowAxisLen);
  for (let s = 0; s < flowAxisLen; s++) {
    trendPerSlice[s] = meanR + slope * (s - meanS);
  }

  const safeU0 = Number.isFinite(u0) ? u0 : 0;
  const safeU0Sq = Math.max(safeU0 * safeU0, MIN_U0_SQUARED);
  const qDyn = 0.5 * safeRho0 * safeU0Sq;
  const invQDyn = CS_SQUARED / qDyn;

  for (let z = 0; z < nz; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < ny; y++) {
      const yzOff = zOff + y * nx;
      for (let x = 0; x < nx; x++) {
        const idx = yzOff + x;
        if (mask[idx] !== 0) {
          pressure[idx] = 0;
          continue;
        }
        const s = flowAxis === 'x' ? x : flowAxis === 'y' ? y : z;
        const cp = (rho[idx] - trendPerSlice[s]) * invQDyn;
        const mapped = Math.tanh(cp / CP_TANH_SCALE);
        pressure[idx] = Number.isFinite(mapped) ? (mapped > 1.0 ? 1.0 : mapped < -1.0 ? -1.0 : mapped) : 0;
      }
    }
  }
}

function validateStepCount(numSteps: number): void {
  if (!Number.isInteger(numSteps) || numSteps < 0) {
    throw new Error(`Invalid numSteps: ${numSteps}. Expected a non-negative integer.`);
  }
}

/**
 * Pure TypeScript D3Q19 Lattice Boltzmann external-airflow solver using SoA Float32Array ping-pong buffers.
 */
export class CpuLbmSolver implements LbmSolver {
  private readonly cfg: ResolvedSolverConfig;
  private readonly mask: Uint8Array;
  private ping: Float32Array[];
  private pong: Float32Array[];
  private readonly neighborOffsets: Int32Array;
  private readonly scratchF = new Float32Array(D3Q19_Q);
  private readonly scratchFeq = new Float32Array(D3Q19_Q);
  private readonly scratchNeq = new Float32Array(D3Q19_Q);

  constructor(grid: VoxelGrid, options: SolverOptions) {
    this.cfg = resolveSolverConfig(grid, options);
    this.mask = grid.mask;

    const { totalCells, nx, strideZ, inletEq } = this.cfg;
    this.ping = Array.from({ length: D3Q19_Q }, () => new Float32Array(totalCells));
    this.pong = Array.from({ length: D3Q19_Q }, () => new Float32Array(totalCells));

    this.neighborOffsets = new Int32Array(D3Q19_Q);
    for (let i = 0; i < D3Q19_Q; i++) {
      const [ex, ey, ez] = E[i];
      this.neighborOffsets[i] = ex + nx * ey + strideZ * ez;
    }

    // Initialize fluid cells to uniform freestream equilibrium and solid cells to rest weights.
    for (let i = 0; i < D3Q19_Q; i++) {
      const fPing = this.ping[i];
      const fPong = this.pong[i];
      const fluidInit = inletEq[i];
      const solidInit = W[i];
      for (let idx = 0; idx < totalCells; idx++) {
        const val = this.mask[idx] !== 0 ? solidInit : fluidInit;
        fPing[idx] = val;
        fPong[idx] = val;
      }
    }
  }

  private pullAndCollideCell(
    sampleIdx: number,
    dstIdx: number,
    tauLocal: number,
    src: Float32Array[],
    dst: Float32Array[]
  ): void {
    const f = this.scratchF;
    const offsets = this.neighborOffsets;
    const mask = this.mask;

    for (let i = 0; i < D3Q19_Q; i++) {
      if (i === 0) {
        f[0] = src[0][sampleIdx];
        continue;
      }
      const nIdx = sampleIdx - offsets[i];
      f[i] = mask[nIdx] !== 0 ? src[OPP[i]][sampleIdx] : src[i][nIdx];
    }

    let rho = 0;
    let mx = 0;
    let my = 0;
    let mz = 0;
    for (let i = 0; i < D3Q19_Q; i++) {
      const fi = f[i];
      const [ex, ey, ez] = E[i];
      rho += fi;
      mx += ex * fi;
      my += ey * fi;
      mz += ez * fi;
    }

    const invRho = rho > 1e-6 ? 1.0 / rho : 0;
    const ux = mx * invRho;
    const uy = my * invRho;
    const uz = mz * invRho;

    const feq = this.scratchFeq;
    const d = this.scratchNeq;
    const uuTerm = 1.5 * (ux * ux + uy * uy + uz * uz);

    for (let i = 0; i < D3Q19_Q; i++) {
      const [ex, ey, ez] = E[i];
      const eu = ex * ux + ey * uy + ez * uz;
      const eqVal = W[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - uuTerm);
      feq[i] = eqVal;
      d[i] = f[i] - eqVal;
    }

    const pxx = d[1] + d[2] + d[7] + d[8] + d[9] + d[10] + d[11] + d[12] + d[13] + d[14];
    const pyy = d[3] + d[4] + d[7] + d[8] + d[9] + d[10] + d[15] + d[16] + d[17] + d[18];
    const pzz = d[5] + d[6] + d[11] + d[12] + d[13] + d[14] + d[15] + d[16] + d[17] + d[18];
    const pxy = d[7] + d[8] - (d[9] + d[10]);
    const pxz = d[11] + d[12] - (d[13] + d[14]);
    const pyz = d[15] + d[16] - (d[17] + d[18]);
    const q = Math.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz));

    const safeRho = rho > 0.1 ? rho : 0.1;
    const tauEff = 0.5 * (tauLocal + Math.sqrt(tauLocal * tauLocal + (SMAGORINSKY_COEFF * q) / safeRho));
    const omegaEff = 1.0 / (tauEff > MIN_EFFECTIVE_TAU ? tauEff : MIN_EFFECTIVE_TAU);
    const oneMinusOmega = 1.0 - omegaEff;

    for (let i = 0; i < D3Q19_Q; i++) {
      dst[i][dstIdx] = oneMinusOmega * f[i] + omegaEff * feq[i];
    }
  }

  stepBatch(numSteps: number): void {
    validateStepCount(numSteps);
    if (numSteps === 0) {
      return;
    }

    const { nx, ny, nz, strideZ, dirX, dirY, dirZ, outletX, outletY, outletZ, flowDim, tau, inletEq } = this.cfg;
    const adjOffset = dirX + nx * dirY + strideZ * dirZ;
    const mask = this.mask;

    for (let step = 0; step < numSteps; step++) {
      const src = this.ping;
      const dst = this.pong;

      for (let z = 0; z < nz; z++) {
        const zBase = z * strideZ;
        const onZWall = z === 0 || z === nz - 1;
        const onZLateral = dirZ === 0 && onZWall;
        const onZOutlet = z === outletZ;
        const dZSponge = dirZ === 0 ? Math.min(z, nz - 1 - z) - 1 : dirZ > 0 ? nz - 1 - z : z;

        for (let y = 0; y < ny; y++) {
          const yzBase = zBase + y * nx;
          const onYWall = y === 0 || y === ny - 1;
          const onYLateral = dirY === 0 && onYWall;
          const onYOutlet = y === outletY;
          const dYSponge = dirY === 0 ? Math.min(y, ny - 1 - y) - 1 : dirY > 0 ? ny - 1 - y : y;
          const dYZSponge = dYSponge < dZSponge ? dYSponge : dZSponge;

          for (let x = 0; x < nx; x++) {
            const idx = yzBase + x;
            if (mask[idx] !== 0) {
              for (let i = 0; i < D3Q19_Q; i++) {
                dst[i][idx] = W[i];
              }
              continue;
            }

            const onXWall = x === 0 || x === nx - 1;
            const onXLateral = dirX === 0 && onXWall;
            const onBoundary = onXWall || onYWall || onZWall;

            const dXSponge = dirX === 0 ? Math.min(x, nx - 1 - x) - 1 : dirX > 0 ? nx - 1 - x : x;
            const spongeDist = dXSponge < dYZSponge ? dXSponge : dYZSponge;
            let tauLocal = tau;
            if (spongeDist < SPONGE_LAYERS) {
              const rawFrac = (SPONGE_LAYERS - spongeDist) / SPONGE_LAYERS;
              const frac = rawFrac > 1.0 ? 1.0 : rawFrac < 0.0 ? 0.0 : rawFrac;
              tauLocal = tau + SPONGE_MAX_EXTRA_TAU * frac * frac;
            }

            if (!onBoundary) {
              this.pullAndCollideCell(idx, idx, tauLocal, src, dst);
              continue;
            }

            const onLateral = onXLateral || onYLateral || onZLateral;
            const onOutlet = (x === outletX || onYOutlet || onZOutlet) && !onLateral;

            if (onOutlet && flowDim >= 3) {
              const adjIdx = idx - adjOffset;
              if (mask[adjIdx] === 0) {
                this.pullAndCollideCell(adjIdx, idx, tauLocal, src, dst);
                continue;
              }
            }

            // Inlet face, 4 lateral tunnel walls, or degenerate outlet fallback -> freestream equilibrium.
            for (let i = 0; i < D3Q19_Q; i++) {
              dst[i][idx] = inletEq[i];
            }
          }
        }
      }

      this.ping = dst;
      this.pong = src;
    }
  }

  extractFlowField(): FlowField {
    const { nx, ny, nz, totalCells, flowAxis, inletSpeed } = this.cfg;
    const vx = new Float32Array(totalCells);
    const vy = new Float32Array(totalCells);
    const vz = new Float32Array(totalCells);
    const rho = new Float32Array(totalCells);
    const pressure = new Float32Array(totalCells);

    const src = this.ping;
    const mask = this.mask;

    for (let idx = 0; idx < totalCells; idx++) {
      if (mask[idx] !== 0) {
        vx[idx] = 0;
        vy[idx] = 0;
        vz[idx] = 0;
        rho[idx] = 1.0;
        continue;
      }

      let r = 0;
      let mx = 0;
      let my = 0;
      let mz = 0;
      for (let i = 0; i < D3Q19_Q; i++) {
        const fi = src[i][idx];
        const [ex, ey, ez] = E[i];
        r += fi;
        mx += ex * fi;
        my += ey * fi;
        mz += ez * fi;
      }

      const invR = r > 1e-6 ? 1.0 / r : 0;
      vx[idx] = mx * invR;
      vy[idx] = my * invR;
      vz[idx] = mz * invR;
      rho[idx] = r;
    }

    normalizePressureField(rho, mask, pressure, nx, ny, nz, flowAxis, inletSpeed);
    return { nx, ny, nz, vx, vy, vz, pressure };
  }
}

export interface AtlasLayout {
  sliceCols: number;
  sliceRows: number;
  atlasWidth: number;
  atlasHeight: number;
}

export function computeAtlasLayout(nx: number, ny: number, nz: number): AtlasLayout {
  const sliceCols = Math.ceil(Math.sqrt(nz));
  const sliceRows = Math.ceil(nz / sliceCols);
  return {
    sliceCols,
    sliceRows,
    atlasWidth: nx * sliceCols,
    atlasHeight: ny * sliceRows,
  };
}

const COMP_NAMES = ['r', 'g', 'b', 'a'] as const;

function buildPullGlslLines(): string {
  const lines: string[] = ['  float f0 = s0.r;'];
  for (let i = 1; i < D3Q19_Q; i++) {
    const [ex, ey, ez] = E[i];
    const texIdx = Math.floor(i / 4);
    const comp = COMP_NAMES[i % 4];
    const oppIdx = OPP[i];
    const oppTex = Math.floor(oppIdx / 4);
    const oppComp = COMP_NAMES[oppIdx % 4];
    lines.push(
      `  ivec2 a${i} = toAtlas(p - ivec3(${ex}, ${ey}, ${ez}));`,
      `  float f${i} = (texelFetch(uMask, a${i}, 0).r > 0.5) ? s${oppTex}.${oppComp} : texelFetch(uF${texIdx}, a${i}, 0).${comp};`
    );
  }
  return lines.join('\n');
}

function buildMacroscopicMomentGlsl(prefix: string): string {
  const sumAll = Array.from({ length: D3Q19_Q }, (_, i) => `${prefix}${i}`).join(' + ');
  const pxTerms: string[] = [];
  const nxTerms: string[] = [];
  const pyTerms: string[] = [];
  const nyTerms: string[] = [];
  const pzTerms: string[] = [];
  const nzTerms: string[] = [];

  for (let i = 0; i < D3Q19_Q; i++) {
    const [ex, ey, ez] = E[i];
    const name = `${prefix}${i}`;
    if (ex > 0) pxTerms.push(name);
    else if (ex < 0) nxTerms.push(name);
    if (ey > 0) pyTerms.push(name);
    else if (ey < 0) nyTerms.push(name);
    if (ez > 0) pzTerms.push(name);
    else if (ez < 0) nzTerms.push(name);
  }

  return [
    `  float rho = ${sumAll};`,
    `  float mx = (${pxTerms.join(' + ')}) - (${nxTerms.join(' + ')});`,
    `  float my = (${pyTerms.join(' + ')}) - (${nyTerms.join(' + ')});`,
    `  float mz = (${pzTerms.join(' + ')}) - (${nzTerms.join(' + ')});`,
    '  float invRho = (rho > 1e-6) ? (1.0 / rho) : 0.0;',
    '  vec3 u = vec3(mx, my, mz) * invRho;',
  ].join('\n');
}

function buildEuExpr(ex: number, ey: number, ez: number, velVar: string): string {
  const dotTerms: string[] = [];
  if (ex === 1) dotTerms.push(`${velVar}.x`);
  else if (ex === -1) dotTerms.push(`-${velVar}.x`);
  if (ey === 1) dotTerms.push(`${velVar}.y`);
  else if (ey === -1) dotTerms.push(`-${velVar}.y`);
  if (ez === 1) dotTerms.push(`${velVar}.z`);
  else if (ez === -1) dotTerms.push(`-${velVar}.z`);
  return dotTerms.length === 0 ? '0.0' : dotTerms.join(' + ').replace(/\+ -/g, '- ');
}

function weightLiteralGlsl(i: number): string {
  return i === 0 ? '(1.0 / 3.0)' : i <= 6 ? '(1.0 / 18.0)' : '(1.0 / 36.0)';
}

function buildInletEquilibriumGlsl(): string {
  const lines: string[] = ['    float inUU = 1.5 * dot(uInlet, uInlet);'];
  for (let i = 0; i < D3Q19_Q; i++) {
    const [ex, ey, ez] = E[i];
    const euExpr = buildEuExpr(ex, ey, ez, 'uInlet');
    const wLiteral = weightLiteralGlsl(i);
    lines.push(
      `    float inEu${i} = ${euExpr};`,
      `    float inF${i} = ${wLiteral} * (1.0 + 3.0 * inEu${i} + 4.5 * inEu${i} * inEu${i} - inUU);`
    );
  }
  lines.push(
    '    outF0 = vec4(inF0, inF1, inF2, inF3);',
    '    outF1 = vec4(inF4, inF5, inF6, inF7);',
    '    outF2 = vec4(inF8, inF9, inF10, inF11);',
    '    outF3 = vec4(inF12, inF13, inF14, inF15);',
    '    outF4 = vec4(inF16, inF17, inF18, 0.0);'
  );
  return lines.join('\n');
}

function buildBgkCollisionGlsl(): string {
  const smagCoeffLiteral = SMAGORINSKY_COEFF.toFixed(10);
  const minTauLiteral = MIN_EFFECTIVE_TAU.toFixed(3);
  const spongeLayersLiteral = SPONGE_LAYERS.toFixed(1);
  const spongeMaxExtraLiteral = SPONGE_MAX_EXTRA_TAU.toFixed(4);
  const lines: string[] = ['  float uuTerm = 1.5 * dot(u, u);'];
  for (let i = 0; i < D3Q19_Q; i++) {
    const [ex, ey, ez] = E[i];
    const euExpr = buildEuExpr(ex, ey, ez, 'u');
    const wLiteral = weightLiteralGlsl(i);

    lines.push(
      `  float eu${i} = ${euExpr};`,
      `  float feq${i} = ${wLiteral} * rho * (1.0 + 3.0 * eu${i} + 4.5 * eu${i} * eu${i} - uuTerm);`,
      `  float d${i} = f${i} - feq${i};`
    );
  }
  lines.push(
    '  float pxx = d1 + d2 + d7 + d8 + d9 + d10 + d11 + d12 + d13 + d14;',
    '  float pyy = d3 + d4 + d7 + d8 + d9 + d10 + d15 + d16 + d17 + d18;',
    '  float pzz = d5 + d6 + d11 + d12 + d13 + d14 + d15 + d16 + d17 + d18;',
    '  float pxy = (d7 + d8) - (d9 + d10);',
    '  float pxz = (d11 + d12) - (d13 + d14);',
    '  float pyz = (d15 + d16) - (d17 + d18);',
    '  float qNorm = sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz));',
    '  float safeRho = max(rho, 0.1);',
    '  int dX = (uFlowDir.x != 0) ? ((uFlowDir.x > 0) ? (uDims.x - 1 - x) : x) : (min(x, uDims.x - 1 - x) - 1);',
    '  int dY = (uFlowDir.y != 0) ? ((uFlowDir.y > 0) ? (uDims.y - 1 - y) : y) : (min(y, uDims.y - 1 - y) - 1);',
    '  int dZ = (uFlowDir.z != 0) ? ((uFlowDir.z > 0) ? (uDims.z - 1 - z) : z) : (min(z, uDims.z - 1 - z) - 1);',
    '  int spongeDist = min(dX, min(dY, dZ));',
    `  float spongeFrac = clamp((${spongeLayersLiteral} - float(spongeDist)) / ${spongeLayersLiteral}, 0.0, 1.0);`,
    `  float tauLocal = uTau + ${spongeMaxExtraLiteral} * spongeFrac * spongeFrac;`,
    `  float tauEff = 0.5 * (tauLocal + sqrt(tauLocal * tauLocal + ${smagCoeffLiteral} * qNorm / safeRho));`,
    `  float omegaEff = 1.0 / max(tauEff, ${minTauLiteral});`,
    '  float oneMinusOmega = 1.0 - omegaEff;'
  );
  for (let i = 0; i < D3Q19_Q; i++) {
    lines.push(`  float o${i} = oneMinusOmega * f${i} + omegaEff * feq${i};`);
  }
  lines.push(
    '  outF0 = vec4(o0, o1, o2, o3);',
    '  outF1 = vec4(o4, o5, o6, o7);',
    '  outF2 = vec4(o8, o9, o10, o11);',
    '  outF3 = vec4(o12, o13, o14, o15);',
    '  outF4 = vec4(o16, o17, o18, 0.0);'
  );
  return lines.join('\n');
}

export const VERTEX_SHADER_SOURCE = [
  '#version 300 es',
  'precision highp float;',
  'void main() {',
  '  float x = float((gl_VertexID & 1) << 2) - 1.0;',
  '  float y = float((gl_VertexID & 2) << 1) - 1.0;',
  '  gl_Position = vec4(x, y, 0.0, 1.0);',
  '}',
].join('\n');

export const LBM_STEP_SHADER_SOURCE = [
  '#version 300 es',
  'precision highp float;',
  'precision highp int;',
  'precision highp sampler2D;',
  'uniform sampler2D uF0;',
  'uniform sampler2D uF1;',
  'uniform sampler2D uF2;',
  'uniform sampler2D uF3;',
  'uniform sampler2D uF4;',
  'uniform sampler2D uMask;',
  'uniform ivec3 uDims;',
  'uniform int uSliceCols;',
  'uniform ivec3 uFlowDir;',
  'uniform ivec3 uOutletCoord;',
  'uniform float uTau;',
  'uniform vec3 uInlet;',
  'layout(location = 0) out vec4 outF0;',
  'layout(location = 1) out vec4 outF1;',
  'layout(location = 2) out vec4 outF2;',
  'layout(location = 3) out vec4 outF3;',
  'layout(location = 4) out vec4 outF4;',
  'ivec2 toAtlas(ivec3 c) {',
  '  int row = c.z / uSliceCols;',
  '  int col = c.z - row * uSliceCols;',
  '  return ivec2(col * uDims.x + c.x, row * uDims.y + c.y);',
  '}',
  'void main() {',
  '  ivec2 ac = ivec2(gl_FragCoord.xy);',
  '  int sliceCol = ac.x / uDims.x;',
  '  int sliceRow = ac.y / uDims.y;',
  '  int x = ac.x - sliceCol * uDims.x;',
  '  int y = ac.y - sliceRow * uDims.y;',
  '  int z = sliceRow * uSliceCols + sliceCol;',
  '  if (z >= uDims.z) {',
  '    outF0 = vec4(0.0);',
  '    outF1 = vec4(0.0);',
  '    outF2 = vec4(0.0);',
  '    outF3 = vec4(0.0);',
  '    outF4 = vec4(0.0);',
  '    return;',
  '  }',
  '  if (texelFetch(uMask, ac, 0).r > 0.5) {',
  '    const float w0 = 1.0 / 3.0;',
  '    const float w1 = 1.0 / 18.0;',
  '    const float w2 = 1.0 / 36.0;',
  '    outF0 = vec4(w0, w1, w1, w1);',
  '    outF1 = vec4(w1, w1, w1, w2);',
  '    outF2 = vec4(w2, w2, w2, w2);',
  '    outF3 = vec4(w2, w2, w2, w2);',
  '    outF4 = vec4(w2, w2, w2, 0.0);',
  '    return;',
  '  }',
  '  ivec3 coord = ivec3(x, y, z);',
  '  bool onXWall = (x == 0 || x == uDims.x - 1);',
  '  bool onYWall = (y == 0 || y == uDims.y - 1);',
  '  bool onZWall = (z == 0 || z == uDims.z - 1);',
  '  bool onBoundary = onXWall || onYWall || onZWall;',
  '  ivec3 p = coord;',
  '  ivec2 atlasP = ac;',
  '  bool useInletEq = false;',
  '  if (onBoundary) {',
  '    bool onLateral = ((uFlowDir.x == 0) && onXWall) || ((uFlowDir.y == 0) && onYWall) || ((uFlowDir.z == 0) && onZWall);',
  '    bool onOutlet = (x == uOutletCoord.x || y == uOutletCoord.y || z == uOutletCoord.z) && !onLateral;',
  '    int flowDim = (uFlowDir.x != 0) ? uDims.x : ((uFlowDir.y != 0) ? uDims.y : uDims.z);',
  '    if (!onOutlet || flowDim < 3) {',
  '      useInletEq = true;',
  '    } else {',
  '      p = coord - uFlowDir;',
  '      atlasP = toAtlas(p);',
  '      if (texelFetch(uMask, atlasP, 0).r > 0.5) {',
  '        useInletEq = true;',
  '      }',
  '    }',
  '  }',
  '  if (useInletEq) {',
  buildInletEquilibriumGlsl(),
  '    return;',
  '  }',
  '  vec4 s0 = texelFetch(uF0, atlasP, 0);',
  '  vec4 s1 = texelFetch(uF1, atlasP, 0);',
  '  vec4 s2 = texelFetch(uF2, atlasP, 0);',
  '  vec4 s3 = texelFetch(uF3, atlasP, 0);',
  '  vec4 s4 = texelFetch(uF4, atlasP, 0);',
  buildPullGlslLines(),
  buildMacroscopicMomentGlsl('f'),
  buildBgkCollisionGlsl(),
  '}',
].join('\n');

export const MACROSCOPIC_SHADER_SOURCE = [
  '#version 300 es',
  'precision highp float;',
  'precision highp int;',
  'precision highp sampler2D;',
  'uniform sampler2D uF0;',
  'uniform sampler2D uF1;',
  'uniform sampler2D uF2;',
  'uniform sampler2D uF3;',
  'uniform sampler2D uF4;',
  'uniform sampler2D uMask;',
  'uniform ivec3 uDims;',
  'uniform int uSliceCols;',
  'layout(location = 0) out vec4 outMacro;',
  'void main() {',
  '  ivec2 ac = ivec2(gl_FragCoord.xy);',
  '  int sliceCol = ac.x / uDims.x;',
  '  int sliceRow = ac.y / uDims.y;',
  '  int z = sliceRow * uSliceCols + sliceCol;',
  '  if (z >= uDims.z || texelFetch(uMask, ac, 0).r > 0.5) {',
  '    outMacro = vec4(0.0, 0.0, 0.0, 1.0);',
  '    return;',
  '  }',
  '  vec4 s0 = texelFetch(uF0, ac, 0);',
  '  vec4 s1 = texelFetch(uF1, ac, 0);',
  '  vec4 s2 = texelFetch(uF2, ac, 0);',
  '  vec4 s3 = texelFetch(uF3, ac, 0);',
  '  vec4 s4 = texelFetch(uF4, ac, 0);',
  '  float m0 = s0.r;',
  '  float m1 = s0.g;',
  '  float m2 = s0.b;',
  '  float m3 = s0.a;',
  '  float m4 = s1.r;',
  '  float m5 = s1.g;',
  '  float m6 = s1.b;',
  '  float m7 = s1.a;',
  '  float m8 = s2.r;',
  '  float m9 = s2.g;',
  '  float m10 = s2.b;',
  '  float m11 = s2.a;',
  '  float m12 = s3.r;',
  '  float m13 = s3.g;',
  '  float m14 = s3.b;',
  '  float m15 = s3.a;',
  '  float m16 = s4.r;',
  '  float m17 = s4.g;',
  '  float m18 = s4.b;',
  buildMacroscopicMomentGlsl('m'),
  '  outMacro = vec4(u, rho);',
  '}',
].join('\n');

function halfToFloat(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits & 0x7c00) >> 10;
  const frac = bits & 0x03ff;

  if (exp === 0) {
    return frac === 0 ? sign * 0 : sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) {
    return frac === 0 ? sign * Infinity : NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string, label: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error(`Failed to create WebGL2 ${label} shader.`);
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) ?? 'unknown compilation error';
    gl.deleteShader(shader);
    throw new Error(`WebGL2 ${label} shader compilation failed: ${log}`);
  }
  return shader;
}

function linkProgram(gl: WebGL2RenderingContext, vertexSource: string, fragmentSource: string, label: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertexSource, `${label}-vertex`);
  let fs: WebGLShader | null = null;
  const program = gl.createProgram();
  try {
    fs = compileShader(gl, gl.FRAGMENT_SHADER, fragmentSource, `${label}-fragment`);
    if (!program) {
      throw new Error(`Failed to create WebGL2 ${label} program.`);
    }
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program) ?? 'unknown link error';
      gl.deleteProgram(program);
      throw new Error(`WebGL2 ${label} program link failed: ${log}`);
    }
    return program;
  } catch (err) {
    if (program) {
      gl.deleteProgram(program);
    }
    throw err;
  } finally {
    gl.deleteShader(vs);
    if (fs) {
      gl.deleteShader(fs);
    }
  }
}

function createNearestTexture2D(
  gl: WebGL2RenderingContext,
  internalFormat: number,
  width: number,
  height: number,
  format: number,
  type: number,
  data: ArrayBufferView | null
): WebGLTexture {
  const tex = gl.createTexture();
  if (!tex) {
    throw new Error('Failed to create WebGL2 texture.');
  }
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, data);
  return tex;
}

/**
 * WebGL2 MRT 2D-atlas D3Q19 Lattice Boltzmann external-airflow solver.
 */
export class WebGLLbmSolver implements LbmSolver {
  private readonly gl: WebGL2RenderingContext;
  private readonly cfg: ResolvedSolverConfig;
  private readonly mask: Uint8Array;
  private readonly atlas: AtlasLayout;
  private readonly pingPongTextures: [WebGLTexture[], WebGLTexture[]];
  private readonly fbos: [WebGLFramebuffer, WebGLFramebuffer];
  private readonly maskTexture: WebGLTexture;
  private readonly macroTexture: WebGLTexture;
  private readonly macroFbo: WebGLFramebuffer;
  private readonly stepProgram: WebGLProgram;
  private readonly macroProgram: WebGLProgram;
  private readonly vao: WebGLVertexArrayObject;
  private readonly drawBuffers5: number[];
  private readonly useHalfFloatReadback: boolean;
  private readonly floatReadBuffer: Float32Array;
  private readonly halfReadBuffer: Uint16Array | null;
  private currentPing = 0;
  private disposed = false;

  constructor(gl: WebGL2RenderingContext, grid: VoxelGrid, options: SolverOptions) {
    this.gl = gl;
    this.cfg = resolveSolverConfig(grid, options);
    this.mask = grid.mask;

    const { nx, ny, nz, strideZ, dirX, dirY, dirZ, uxInlet, uyInlet, uzInlet, outletX, outletY, outletZ, tau, inletEq } = this.cfg;
    this.atlas = computeAtlasLayout(nx, ny, nz);
    const { sliceCols, atlasWidth, atlasHeight } = this.atlas;

    const maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number | null | undefined;
    if (typeof maxTexSize === 'number' && (atlasWidth > maxTexSize || atlasHeight > maxTexSize)) {
      throw new Error(
        `Packed 3D atlas (${atlasWidth}x${atlasHeight}) exceeds WebGL MAX_TEXTURE_SIZE (${maxTexSize}).`
      );
    }

    const maxDrawBuffers = gl.getParameter(gl.MAX_DRAW_BUFFERS) as number | null | undefined;
    if (typeof maxDrawBuffers === 'number' && maxDrawBuffers < 5) {
      throw new Error(`WebGL2 MAX_DRAW_BUFFERS (${maxDrawBuffers}) < 5 required for D3Q19 MRT pass.`);
    }

    const hasFloatColorBuffer = Boolean(gl.getExtension('EXT_color_buffer_float'));
    const hasHalfFloatColorBuffer = hasFloatColorBuffer || Boolean(gl.getExtension('EXT_color_buffer_half_float'));
    if (!hasFloatColorBuffer && !hasHalfFloatColorBuffer) {
      throw new Error('Neither EXT_color_buffer_float nor EXT_color_buffer_half_float is supported by this WebGL2 context.');
    }

    const internalFormat = hasFloatColorBuffer ? gl.RGBA32F : gl.RGBA16F;
    const atlasTexels = atlasWidth * atlasHeight;
    this.drawBuffers5 = [
      gl.COLOR_ATTACHMENT0,
      gl.COLOR_ATTACHMENT1,
      gl.COLOR_ATTACHMENT2,
      gl.COLOR_ATTACHMENT3,
      gl.COLOR_ATTACHMENT4,
    ];

    const createdTextures: WebGLTexture[] = [];
    const createdFbos: WebGLFramebuffer[] = [];
    const createdPrograms: WebGLProgram[] = [];
    let createdVao: WebGLVertexArrayObject | null = null;

    try {
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);

      // Pack mask into 2D R8 atlas (0 -> 0, non-zero -> 255 for exact normalized 0.0 / 1.0 texelFetch).
      const maskAtlasData = new Uint8Array(atlasTexels);
      for (let z = 0; z < nz; z++) {
        const sliceCol = z % sliceCols;
        const sliceRow = Math.floor(z / sliceCols);
        const zOffset = z * strideZ;
        const baseX = sliceCol * nx;
        const baseY = sliceRow * ny;
        for (let y = 0; y < ny; y++) {
          const rowMaskOffset = zOffset + y * nx;
          const rowAtlasOffset = (baseY + y) * atlasWidth + baseX;
          for (let x = 0; x < nx; x++) {
            if (this.mask[rowMaskOffset + x] !== 0) {
              maskAtlasData[rowAtlasOffset + x] = 255;
            }
          }
        }
      }

      this.maskTexture = createNearestTexture2D(
        gl,
        gl.R8,
        atlasWidth,
        atlasHeight,
        gl.RED,
        gl.UNSIGNED_BYTE,
        maskAtlasData
      );
      createdTextures.push(this.maskTexture);

      // Prepare initial 5 RGBA float buffers.
      const initBuffers = Array.from({ length: 5 }, () => new Float32Array(atlasTexels * 4));
      for (let z = 0; z < nz; z++) {
        const sliceCol = z % sliceCols;
        const sliceRow = Math.floor(z / sliceCols);
        const zOffset = z * strideZ;
        const baseX = sliceCol * nx;
        const baseY = sliceRow * ny;
        for (let y = 0; y < ny; y++) {
          const rowMaskOffset = zOffset + y * nx;
          const rowAtlasOffset = (baseY + y) * atlasWidth + baseX;
          for (let x = 0; x < nx; x++) {
            const solid = this.mask[rowMaskOffset + x] !== 0;
            const out4 = (rowAtlasOffset + x) * 4;
            for (let t = 0; t < 5; t++) {
              const buf = initBuffers[t];
              for (let c = 0; c < 4; c++) {
                const k = t * 4 + c;
                buf[out4 + c] = k < D3Q19_Q ? (solid ? W[k] : inletEq[k]) : 0.0;
              }
            }
          }
        }
      }

      const makePingSet = (buffers: (Float32Array | null)[]): WebGLTexture[] =>
        buffers.map((buf) => {
          const tex = createNearestTexture2D(gl, internalFormat, atlasWidth, atlasHeight, gl.RGBA, gl.FLOAT, buf);
          createdTextures.push(tex);
          return tex;
        });

      // Ping 1 is overwritten on step 0 before ever being read, so allocate GPU storage without uploading initBuffers twice.
      this.pingPongTextures = [
        makePingSet(initBuffers),
        makePingSet([null, null, null, null, null]),
      ];

      const makeMrtFbo = (textures: WebGLTexture[]): WebGLFramebuffer => {
        const fbo = gl.createFramebuffer();
        if (!fbo) {
          throw new Error('Failed to create WebGL2 MRT framebuffer.');
        }
        createdFbos.push(fbo);
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        for (let i = 0; i < 5; i++) {
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, textures[i], 0);
        }
        gl.drawBuffers(this.drawBuffers5);
        const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        if (status !== gl.FRAMEBUFFER_COMPLETE) {
          throw new Error(`Incomplete WebGL2 LBM MRT framebuffer (status 0x${status.toString(16)}).`);
        }
        return fbo;
      };

      this.fbos = [makeMrtFbo(this.pingPongTextures[0]), makeMrtFbo(this.pingPongTextures[1])];

      this.macroTexture = createNearestTexture2D(gl, internalFormat, atlasWidth, atlasHeight, gl.RGBA, gl.FLOAT, null);
      createdTextures.push(this.macroTexture);

      const macroFbo = gl.createFramebuffer();
      if (!macroFbo) {
        throw new Error('Failed to create WebGL2 macroscopic framebuffer.');
      }
      createdFbos.push(macroFbo);
      this.macroFbo = macroFbo;
      gl.bindFramebuffer(gl.FRAMEBUFFER, macroFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.macroTexture, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      const macroStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (macroStatus !== gl.FRAMEBUFFER_COMPLETE) {
        throw new Error(`Incomplete WebGL2 macroscopic framebuffer (status 0x${macroStatus.toString(16)}).`);
      }

      const implReadType = gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_TYPE) as number | null | undefined;
      this.useHalfFloatReadback = !hasFloatColorBuffer && implReadType !== gl.FLOAT;
      this.floatReadBuffer = new Float32Array(atlasTexels * 4);
      this.halfReadBuffer = this.useHalfFloatReadback ? new Uint16Array(atlasTexels * 4) : null;

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);

      this.stepProgram = linkProgram(gl, VERTEX_SHADER_SOURCE, LBM_STEP_SHADER_SOURCE, 'lbm-step');
      createdPrograms.push(this.stepProgram);

      this.macroProgram = linkProgram(gl, VERTEX_SHADER_SOURCE, MACROSCOPIC_SHADER_SOURCE, 'lbm-macro');
      createdPrograms.push(this.macroProgram);

      const vao = gl.createVertexArray();
      if (!vao) {
        throw new Error('Failed to create WebGL2 VAO.');
      }
      createdVao = vao;
      this.vao = vao;

      // Bind static uniforms once per program.
      gl.useProgram(this.stepProgram);
      for (let t = 0; t < 5; t++) {
        gl.uniform1i(gl.getUniformLocation(this.stepProgram, `uF${t}`), t);
      }
      gl.uniform1i(gl.getUniformLocation(this.stepProgram, 'uMask'), 5);
      gl.uniform3i(gl.getUniformLocation(this.stepProgram, 'uDims'), nx, ny, nz);
      gl.uniform1i(gl.getUniformLocation(this.stepProgram, 'uSliceCols'), sliceCols);
      gl.uniform3i(gl.getUniformLocation(this.stepProgram, 'uFlowDir'), dirX, dirY, dirZ);
      gl.uniform3i(gl.getUniformLocation(this.stepProgram, 'uOutletCoord'), outletX, outletY, outletZ);
      gl.uniform1f(gl.getUniformLocation(this.stepProgram, 'uTau'), tau);
      gl.uniform3f(gl.getUniformLocation(this.stepProgram, 'uInlet'), uxInlet, uyInlet, uzInlet);

      gl.useProgram(this.macroProgram);
      for (let t = 0; t < 5; t++) {
        gl.uniform1i(gl.getUniformLocation(this.macroProgram, `uF${t}`), t);
      }
      gl.uniform1i(gl.getUniformLocation(this.macroProgram, 'uMask'), 5);
      gl.uniform3i(gl.getUniformLocation(this.macroProgram, 'uDims'), nx, ny, nz);
      gl.uniform1i(gl.getUniformLocation(this.macroProgram, 'uSliceCols'), sliceCols);
      gl.useProgram(null);
    } catch (err) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.useProgram(null);
      if (createdVao) {
        gl.deleteVertexArray(createdVao);
      }
      for (const prog of createdPrograms) {
        gl.deleteProgram(prog);
      }
      for (const fbo of createdFbos) {
        gl.deleteFramebuffer(fbo);
      }
      for (const tex of createdTextures) {
        gl.deleteTexture(tex);
      }
      throw err;
    }
  }

  private assertNotDisposed(): void {
    if (this.disposed) {
      throw new Error('WebGLLbmSolver has already been disposed.');
    }
  }

  private prepareQuadPassState(): void {
    const gl = this.gl;
    gl.viewport(0, 0, this.atlas.atlasWidth, this.atlas.atlasHeight);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this.vao);
  }

  private bindInputTextures(pingIndex: number): void {
    const gl = this.gl;
    const set = this.pingPongTextures[pingIndex];
    for (let t = 0; t < 5; t++) {
      gl.activeTexture(gl.TEXTURE0 + t);
      gl.bindTexture(gl.TEXTURE_2D, set[t]);
    }
    gl.activeTexture(gl.TEXTURE0 + 5);
    gl.bindTexture(gl.TEXTURE_2D, this.maskTexture);
  }

  stepBatch(numSteps: number): void {
    this.assertNotDisposed();
    validateStepCount(numSteps);
    if (numSteps === 0) {
      return;
    }

    const gl = this.gl;
    this.prepareQuadPassState();
    gl.useProgram(this.stepProgram);

    for (let step = 0; step < numSteps; step++) {
      const readIndex = this.currentPing;
      const writeIndex = 1 - readIndex;

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos[writeIndex]);
      gl.drawBuffers(this.drawBuffers5);
      this.bindInputTextures(readIndex);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      this.currentPing = writeIndex;
    }

    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.useProgram(null);
  }

  extractFlowField(): FlowField {
    this.assertNotDisposed();

    const gl = this.gl;
    const { nx, ny, nz, totalCells, strideZ, flowAxis, inletSpeed } = this.cfg;
    const { sliceCols, atlasWidth, atlasHeight } = this.atlas;

    this.prepareQuadPassState();
    gl.useProgram(this.macroProgram);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.macroFbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    this.bindInputTextures(this.currentPing);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const readBuffer = this.floatReadBuffer;
    if (this.useHalfFloatReadback && this.halfReadBuffer) {
      gl.readPixels(0, 0, atlasWidth, atlasHeight, gl.RGBA, gl.HALF_FLOAT, this.halfReadBuffer);
      for (let i = 0; i < this.halfReadBuffer.length; i++) {
        readBuffer[i] = halfToFloat(this.halfReadBuffer[i]);
      }
    } else {
      gl.readPixels(0, 0, atlasWidth, atlasHeight, gl.RGBA, gl.FLOAT, readBuffer);
    }

    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.useProgram(null);

    const vx = new Float32Array(totalCells);
    const vy = new Float32Array(totalCells);
    const vz = new Float32Array(totalCells);
    const rho = new Float32Array(totalCells);
    const pressure = new Float32Array(totalCells);
    const mask = this.mask;

    for (let z = 0; z < nz; z++) {
      const sliceCol = z % sliceCols;
      const sliceRow = Math.floor(z / sliceCols);
      const zOffset = z * strideZ;
      const baseX = sliceCol * nx;
      const baseY = sliceRow * ny;

      for (let y = 0; y < ny; y++) {
        const rowOffset = zOffset + y * nx;
        const atlasRowOffset = (baseY + y) * atlasWidth + baseX;
        for (let x = 0; x < nx; x++) {
          const idx = rowOffset + x;
          if (mask[idx] !== 0) {
            vx[idx] = 0;
            vy[idx] = 0;
            vz[idx] = 0;
            rho[idx] = 1.0;
          } else {
            const p4 = (atlasRowOffset + x) * 4;
            vx[idx] = readBuffer[p4];
            vy[idx] = readBuffer[p4 + 1];
            vz[idx] = readBuffer[p4 + 2];
            rho[idx] = readBuffer[p4 + 3];
          }
        }
      }
    }

    normalizePressureField(rho, mask, pressure, nx, ny, nz, flowAxis, inletSpeed);
    return { nx, ny, nz, vx, vy, vz, pressure };
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
    gl.useProgram(null);

    for (const tex of this.pingPongTextures[0]) {
      gl.deleteTexture(tex);
    }
    for (const tex of this.pingPongTextures[1]) {
      gl.deleteTexture(tex);
    }
    gl.deleteTexture(this.maskTexture);
    gl.deleteTexture(this.macroTexture);

    gl.deleteFramebuffer(this.fbos[0]);
    gl.deleteFramebuffer(this.fbos[1]);
    gl.deleteFramebuffer(this.macroFbo);

    gl.deleteProgram(this.stepProgram);
    gl.deleteProgram(this.macroProgram);
    gl.deleteVertexArray(this.vao);
  }
}
