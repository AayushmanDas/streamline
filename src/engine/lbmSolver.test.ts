import { describe, expect, it } from 'vitest';
import { voxelizeExternalMesh, type VoxelGrid } from './voxelizer.js';
import {
  CpuLbmSolver,
  D3Q19_Q,
  E,
  OPP,
  W,
  WebGLLbmSolver,
  computeAtlasLayout,
  computeInletDirectionVector,
  computeSolverParamsFromFlow,
  normalizePressureField,
  type WindDirection,
} from './lbmSolver.js';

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

function voxelIndex(nx: number, ny: number, x: number, y: number, z: number): number {
  return x + nx * (y + ny * z);
}

interface MockWebGLTracker {
  gl: WebGL2RenderingContext;
  shaderSources: Array<{ type: number; source: string }>;
  createdTextures: number;
  deletedTextures: number;
  createdFbos: number;
  deletedFbos: number;
  createdPrograms: number;
  deletedPrograms: number;
  createdShaders: number;
  deletedShaders: number;
  createdVaos: number;
  deletedVaos: number;
  drawCalls: number;
  readPixelsCalls: number;
  maxDrawBuffersSeen: number;
  uploadedInternalFormats: number[];
}

function createMockWebGL2Context(options?: {
  hasFloatColorBuffer?: boolean;
  hasHalfFloatColorBuffer?: boolean;
  implReadType?: number;
}): MockWebGLTracker {
  const hasFloat = options?.hasFloatColorBuffer ?? true;
  const hasHalfFloat = options?.hasHalfFloatColorBuffer ?? true;

  const tracker: Omit<MockWebGLTracker, 'gl'> = {
    shaderSources: [],
    createdTextures: 0,
    deletedTextures: 0,
    createdFbos: 0,
    deletedFbos: 0,
    createdPrograms: 0,
    deletedPrograms: 0,
    createdShaders: 0,
    deletedShaders: 0,
    createdVaos: 0,
    deletedVaos: 0,
    drawCalls: 0,
    readPixelsCalls: 0,
    maxDrawBuffersSeen: 0,
    uploadedInternalFormats: [],
  };

  let nextId = 1;

  const glConstants = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    TEXTURE_2D: 0x0de1,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    CLAMP_TO_EDGE: 0x812f,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_FLIP_Y_WEBGL: 0x9240,
    UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241,
    R8: 0x8229,
    RED: 0x1903,
    UNSIGNED_BYTE: 0x1401,
    RGBA32F: 0x8814,
    RGBA16F: 0x881a,
    RGBA: 0x1908,
    FLOAT: 0x1406,
    HALF_FLOAT: 0x140b,
    FRAMEBUFFER: 0x8d40,
    COLOR_ATTACHMENT0: 0x8ce0,
    COLOR_ATTACHMENT1: 0x8ce1,
    COLOR_ATTACHMENT2: 0x8ce2,
    COLOR_ATTACHMENT3: 0x8ce3,
    COLOR_ATTACHMENT4: 0x8ce4,
    FRAMEBUFFER_COMPLETE: 0x8cd5,
    MAX_TEXTURE_SIZE: 0x0d33,
    MAX_DRAW_BUFFERS: 0x8824,
    IMPLEMENTATION_COLOR_READ_TYPE: 0x8b9a,
    TEXTURE0: 0x84c0,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    CULL_FACE: 0x0b44,
    SCISSOR_TEST: 0x0c11,
    TRIANGLES: 0x0004,
  };

  const shaders = new Map<object, { type: number; source: string }>();

  const mockGl = {
    ...glConstants,

    getParameter(pname: number): unknown {
      if (pname === glConstants.MAX_TEXTURE_SIZE) return 4096;
      if (pname === glConstants.MAX_DRAW_BUFFERS) return 8;
      if (pname === glConstants.IMPLEMENTATION_COLOR_READ_TYPE) {
        return options?.implReadType ?? (hasFloat ? glConstants.FLOAT : glConstants.HALF_FLOAT);
      }
      return null;
    },

    getExtension(name: string): object | null {
      if (name === 'EXT_color_buffer_float') return hasFloat ? {} : null;
      if (name === 'EXT_color_buffer_half_float') return hasHalfFloat ? {} : null;
      return null;
    },

    pixelStorei(): void {},

    createTexture(): WebGLTexture {
      tracker.createdTextures++;
      return { id: nextId++ } as unknown as WebGLTexture;
    },
    deleteTexture(tex: WebGLTexture | null): void {
      if (tex) tracker.deletedTextures++;
    },
    bindTexture(): void {},
    activeTexture(): void {},
    texParameteri(): void {},
    texImage2D(_target: number, _level: number, internalformat: number): void {
      tracker.uploadedInternalFormats.push(internalformat);
    },

    createFramebuffer(): WebGLFramebuffer {
      tracker.createdFbos++;
      return { id: nextId++ } as unknown as WebGLFramebuffer;
    },
    deleteFramebuffer(fbo: WebGLFramebuffer | null): void {
      if (fbo) tracker.deletedFbos++;
    },
    bindFramebuffer(): void {},
    framebufferTexture2D(): void {},
    checkFramebufferStatus(): number {
      return glConstants.FRAMEBUFFER_COMPLETE;
    },
    drawBuffers(buffers: number[]): void {
      tracker.maxDrawBuffersSeen = Math.max(tracker.maxDrawBuffersSeen, buffers.length);
    },

    createShader(type: number): WebGLShader {
      tracker.createdShaders++;
      const handle = { id: nextId++, type };
      shaders.set(handle, { type, source: '' });
      return handle as unknown as WebGLShader;
    },
    deleteShader(shader: WebGLShader | null): void {
      if (shader) tracker.deletedShaders++;
    },
    shaderSource(shader: WebGLShader, source: string): void {
      const record = shaders.get(shader as unknown as object);
      if (record) {
        record.source = source;
        tracker.shaderSources.push({ type: record.type, source });
      }
    },
    compileShader(): void {},
    getShaderParameter(_shader: WebGLShader, pname: number): unknown {
      return pname === glConstants.COMPILE_STATUS ? true : null;
    },
    getShaderInfoLog(): string {
      return '';
    },

    createProgram(): WebGLProgram {
      tracker.createdPrograms++;
      return { id: nextId++ } as unknown as WebGLProgram;
    },
    deleteProgram(prog: WebGLProgram | null): void {
      if (prog) tracker.deletedPrograms++;
    },
    attachShader(): void {},
    linkProgram(): void {},
    getProgramParameter(_prog: WebGLProgram, pname: number): unknown {
      return pname === glConstants.LINK_STATUS ? true : null;
    },
    getProgramInfoLog(): string {
      return '';
    },
    useProgram(): void {},

    getUniformLocation(_prog: WebGLProgram, name: string): WebGLUniformLocation {
      return { name } as unknown as WebGLUniformLocation;
    },
    uniform1i(): void {},
    uniform1f(): void {},
    uniform3f(): void {},
    uniform3i(): void {},
    uniform4f(): void {},

    createVertexArray(): WebGLVertexArrayObject {
      tracker.createdVaos++;
      return { id: nextId++ } as unknown as WebGLVertexArrayObject;
    },
    deleteVertexArray(vao: WebGLVertexArrayObject | null): void {
      if (vao) tracker.deletedVaos++;
    },
    bindVertexArray(): void {},

    viewport(): void {},
    disable(): void {},
    drawArrays(): void {
      tracker.drawCalls++;
    },
    readPixels(
      _x: number,
      _y: number,
      width: number,
      height: number,
      _format: number,
      type: number,
      pixels: ArrayBufferView
    ): void {
      tracker.readPixelsCalls++;
      if (type === glConstants.FLOAT && pixels instanceof Float32Array) {
        for (let i = 0; i < width * height; i++) {
          pixels[i * 4] = 0.08;
          pixels[i * 4 + 1] = 0.0;
          pixels[i * 4 + 2] = 0.0;
          pixels[i * 4 + 3] = 1.001;
        }
      } else if (type === glConstants.HALF_FLOAT && pixels instanceof Uint16Array) {
        // IEEE-754 half-float: 0.0 -> 0x0000, 1.0 -> 0x3c00
        for (let i = 0; i < width * height; i++) {
          pixels[i * 4] = 0x2d1f; // ~0.08
          pixels[i * 4 + 1] = 0x0000;
          pixels[i * 4 + 2] = 0x0000;
          pixels[i * 4 + 3] = 0x3c00; // 1.0
        }
      }
    },
  };

  return {
    ...tracker,
    get shaderSources() {
      return tracker.shaderSources;
    },
    get createdTextures() {
      return tracker.createdTextures;
    },
    get deletedTextures() {
      return tracker.deletedTextures;
    },
    get createdFbos() {
      return tracker.createdFbos;
    },
    get deletedFbos() {
      return tracker.deletedFbos;
    },
    get createdPrograms() {
      return tracker.createdPrograms;
    },
    get deletedPrograms() {
      return tracker.deletedPrograms;
    },
    get createdShaders() {
      return tracker.createdShaders;
    },
    get deletedShaders() {
      return tracker.deletedShaders;
    },
    get createdVaos() {
      return tracker.createdVaos;
    },
    get deletedVaos() {
      return tracker.deletedVaos;
    },
    get drawCalls() {
      return tracker.drawCalls;
    },
    get readPixelsCalls() {
      return tracker.readPixelsCalls;
    },
    get maxDrawBuffersSeen() {
      return tracker.maxDrawBuffersSeen;
    },
    get uploadedInternalFormats() {
      return tracker.uploadedInternalFormats;
    },
    gl: mockGl as unknown as WebGL2RenderingContext,
  };
}

/**
 * Validates structural and GLSL ES 3.00 syntax invariants for vertex and fragment shaders.
 */
function assertValidGlslEs300(source: string, isFragment: boolean): void {
  expect(source.startsWith('#version 300 es\n')).toBe(true);
  expect(source).toContain('precision highp float;');
  expect(source).toContain('void main()');

  // Ensure no legacy GLSL ES 1.00 tokens remain.
  expect(source).not.toMatch(/\bgl_FragColor\b/);
  expect(source).not.toMatch(/\battribute\b/);
  expect(source).not.toMatch(/\bvarying\b/);
  expect(source).not.toMatch(/\btexture2D\b/);

  // Ensure balanced delimiters (), [], {} across the shader.
  let parenDepth = 0;
  let bracketDepth = 0;
  let braceDepth = 0;
  for (let i = 0; i < source.length; i++) {
    const ch = source[i];
    if (ch === '(') parenDepth++;
    else if (ch === ')') parenDepth--;
    else if (ch === '[') bracketDepth++;
    else if (ch === ']') bracketDepth--;
    else if (ch === '{') braceDepth++;
    else if (ch === '}') braceDepth--;

    expect(parenDepth).toBeGreaterThanOrEqual(0);
    expect(bracketDepth).toBeGreaterThanOrEqual(0);
    expect(braceDepth).toBeGreaterThanOrEqual(0);
  }
  expect(parenDepth).toBe(0);
  expect(bracketDepth).toBe(0);
  expect(braceDepth).toBe(0);

  // Every statement line inside braces must end with '{', '}', ';' or be a preprocessor/blank line.
  const lines = source.split('\n');
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) {
      continue;
    }
    expect(line.endsWith('{') || line.endsWith('}') || line.endsWith(';')).toBe(true);
  }

  if (isFragment) {
    expect(source).toMatch(/layout\(location\s*=\s*0\)\s+out\s+vec4\s+/);
    // Reject non-constant sampler array indexing, which violates GLSL ES 3.00 rules.
    expect(source).not.toMatch(/sampler2D\s+\w+\s*\[/);
  }
}

describe('D3Q19 lattice constants', () => {
  it('defines exact D3Q19 velocity vectors, weights, and opposite indices', () => {
    expect(E).toHaveLength(D3Q19_Q);
    expect(W).toHaveLength(D3Q19_Q);
    expect(OPP).toHaveLength(D3Q19_Q);

    expect(W[0]).toBeCloseTo(1 / 3, 12);
    for (let i = 1; i <= 6; i++) {
      expect(W[i]).toBeCloseTo(1 / 18, 12);
    }
    for (let i = 7; i <= 18; i++) {
      expect(W[i]).toBeCloseTo(1 / 36, 12);
    }

    const weightSum = W.reduce((acc, w) => acc + w, 0);
    expect(weightSum).toBeCloseTo(1.0, 12);

    // Check OPP involution and symmetry, plus second-order lattice isotropy sum_i w_i e_ia e_ib = (1/3) delta_ab.
    let cxx = 0;
    let cyy = 0;
    let czz = 0;
    let cxy = 0;
    let cxz = 0;
    let cyz = 0;

    for (let i = 0; i < D3Q19_Q; i++) {
      const opp = OPP[i];
      expect(OPP[opp]).toBe(i);
      expect(E[opp]).toEqual([
        E[i][0] === 0 ? 0 : -E[i][0],
        E[i][1] === 0 ? 0 : -E[i][1],
        E[i][2] === 0 ? 0 : -E[i][2],
      ]);

      const [ex, ey, ez] = E[i];
      cxx += W[i] * ex * ex;
      cyy += W[i] * ey * ey;
      czz += W[i] * ez * ez;
      cxy += W[i] * ex * ey;
      cxz += W[i] * ex * ez;
      cyz += W[i] * ey * ez;
    }

    expect(cxx).toBeCloseTo(1 / 3, 12);
    expect(cyy).toBeCloseTo(1 / 3, 12);
    expect(czz).toBeCloseTo(1 / 3, 12);
    expect(cxy).toBeCloseTo(0, 12);
    expect(cxz).toBeCloseTo(0, 12);
    expect(cyz).toBeCloseTo(0, 12);
  });
});

describe('CpuLbmSolver external aerodynamics', () => {
  it('simulates +x flow around a centered cube on [24, 16, 16] with valid stagnation pressure and side speedup', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, [24, 16, 16]);
    const inletSpeed = 0.08;

    const solver = new CpuLbmSolver(grid, {
      direction: '+x',
      inletSpeed,
    });
    solver.stepBatch(120);

    const flow = solver.extractFlowField();
    expect(flow.nx).toBe(24);
    expect(flow.ny).toBe(16);
    expect(flow.nz).toBe(16);
    expect(flow.vx.length).toBe(24 * 16 * 16);
    expect(flow.vy.length).toBe(24 * 16 * 16);
    expect(flow.vz.length).toBe(24 * 16 * 16);
    expect(flow.pressure.length).toBe(24 * 16 * 16);

    // 1. Assert no NaN or Infinity anywhere in vx, vy, vz, or pressure.
    for (let i = 0; i < flow.vx.length; i++) {
      expect(Number.isFinite(flow.vx[i])).toBe(true);
      expect(Number.isFinite(flow.vy[i])).toBe(true);
      expect(Number.isFinite(flow.vz[i])).toBe(true);
      expect(Number.isFinite(flow.pressure[i])).toBe(true);
      expect(flow.pressure[i]).toBeGreaterThanOrEqual(-1);
      expect(flow.pressure[i]).toBeLessThanOrEqual(1);

      if (grid.mask[i] === 1) {
        expect(flow.vx[i]).toBe(0);
        expect(flow.vy[i]).toBe(0);
        expect(flow.vz[i]).toBe(0);
        expect(flow.pressure[i]).toBe(0);
      }
    }

    // 2. Velocity inside the solid cube center (12, 8, 8) is strictly 0.
    const centerIdx = voxelIndex(24, 16, 12, 8, 8);
    expect(grid.mask[centerIdx]).toBe(1);
    expect(flow.vx[centerIdx]).toBe(0);
    expect(flow.vy[centerIdx]).toBe(0);
    expect(flow.vz[centerIdx]).toBe(0);

    // Find the first solid voxel along the centerline (x, 8, 8) moving in +x, and inspect its upstream neighbor.
    let frontSolidX = -1;
    for (let x = 0; x < 24; x++) {
      if (grid.mask[voxelIndex(24, 16, x, 8, 8)] === 1) {
        frontSolidX = x;
        break;
      }
    }
    expect(frontSolidX).toBeGreaterThan(1);

    const upstreamIdx = voxelIndex(24, 16, frontSolidX - 1, 8, 8);
    expect(grid.mask[upstreamIdx]).toBe(0);
    // 3a. Stagnation pressure immediately upstream of the cube's front face is strictly positive (> 0.1).
    expect(flow.pressure[upstreamIdx]).toBeGreaterThan(0.1);

    // Find fluid voxels immediately above and below the cube along x = 12, z = 8 and check lateral speedup.
    let minSolidY = 16;
    let maxSolidY = -1;
    for (let y = 0; y < 16; y++) {
      if (grid.mask[voxelIndex(24, 16, 12, y, 8)] === 1) {
        minSolidY = Math.min(minSolidY, y);
        maxSolidY = Math.max(maxSolidY, y);
      }
    }
    expect(minSolidY).toBeGreaterThan(1);
    expect(maxSolidY).toBeLessThan(14);

    let maxAboveVx = -Infinity;
    for (let y = maxSolidY + 1; y < 15; y++) {
      maxAboveVx = Math.max(maxAboveVx, flow.vx[voxelIndex(24, 16, 12, y, 8)]);
    }
    let maxBelowVx = -Infinity;
    for (let y = 1; y < minSolidY; y++) {
      maxBelowVx = Math.max(maxBelowVx, flow.vx[voxelIndex(24, 16, 12, y, 8)]);
    }

    // 3b. Fluid speeds up around the cube's lateral sides above and below (vx > inletSpeed),
    // and stagnation pressure in front exceeds wake pressure behind the cube.
    expect(maxAboveVx).toBeGreaterThan(inletSpeed);
    expect(maxBelowVx).toBeGreaterThan(inletSpeed);

    let backSolidX = frontSolidX;
    for (let x = 23; x >= 0; x--) {
      if (grid.mask[voxelIndex(24, 16, x, 8, 8)] === 1) {
        backSolidX = x;
        break;
      }
    }
    const wakeIdx = voxelIndex(24, 16, backSolidX + 1, 8, 8);
    expect(grid.mask[wakeIdx]).toBe(0);
    expect(flow.pressure[upstreamIdx]).toBeGreaterThan(flow.pressure[wakeIdx]);
    expect(flow.pressure[wakeIdx]).toBeLessThan(0);
  });

  it('produces identical results whether stepped in one batch or split batches', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, [16, 12, 12]);

    const singleBatch = new CpuLbmSolver(grid, { direction: '+x', inletSpeed: 0.08 });
    singleBatch.stepBatch(40);
    const flowA = singleBatch.extractFlowField();

    const splitBatch = new CpuLbmSolver(grid, { direction: '+x', inletSpeed: 0.08 });
    splitBatch.stepBatch(15);
    splitBatch.stepBatch(25);
    const flowB = splitBatch.extractFlowField();

    expect(flowA.vx).toEqual(flowB.vx);
    expect(flowA.vy).toEqual(flowB.vy);
    expect(flowA.vz).toEqual(flowB.vz);
    expect(flowA.pressure).toEqual(flowB.pressure);
  });

  it('handles all 6 wind directions consistently around a centered cube', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, [16, 16, 16]);
    const dirs: WindDirection[] = ['+x', '-x', '+y', '-y', '+z', '-z'];

    for (const direction of dirs) {
      const solver = new CpuLbmSolver(grid, { direction, inletSpeed: 0.06, tau: 0.65 });
      solver.stepBatch(50);
      const flow = solver.extractFlowField();

      const centerIdx = voxelIndex(16, 16, 8, 8, 8);
      expect(flow.vx[centerIdx]).toBe(0);
      expect(flow.vy[centerIdx]).toBe(0);
      expect(flow.vz[centerIdx]).toBe(0);

      // Verify upstream stagnation point along the flow axis has positive pressure.
      const sign = direction[0] === '+' ? 1 : -1;
      const axis = direction[1];
      let firstSolid = -1;
      for (let t = 0; t < 16; t++) {
        const coord = sign > 0 ? t : 15 - t;
        const x = axis === 'x' ? coord : 8;
        const y = axis === 'y' ? coord : 8;
        const z = axis === 'z' ? coord : 8;
        if (grid.mask[voxelIndex(16, 16, x, y, z)] === 1) {
          firstSolid = coord;
          break;
        }
      }
      const upCoord = firstSolid - sign;
      const ux = axis === 'x' ? upCoord : 8;
      const uy = axis === 'y' ? upCoord : 8;
      const uz = axis === 'z' ? upCoord : 8;
      expect(flow.pressure[voxelIndex(16, 16, ux, uy, uz)]).toBeGreaterThan(0.1);
    }
  });

  it('preserves uniform freestream when the domain contains no obstacles', () => {
    const grid: VoxelGrid = {
      nx: 12,
      ny: 10,
      nz: 10,
      mask: new Uint8Array(12 * 10 * 10),
      boundsMin: [0, 0, 0],
      boundsMax: [0, 0, 0],
    };
    const solver = new CpuLbmSolver(grid, { direction: '+x', inletSpeed: 0.08 });
    solver.stepBatch(30);
    const flow = solver.extractFlowField();

    for (let i = 0; i < flow.vx.length; i++) {
      expect(flow.vx[i]).toBeCloseTo(0.08, 5);
      expect(flow.vy[i]).toBeCloseTo(0, 6);
      expect(flow.vz[i]).toBeCloseTo(0, 6);
      expect(flow.pressure[i]).toBeCloseTo(0, 2);
    }
  });

  it('maintains stability with Smagorinsky LES at low tau (0.512) around sharp edges', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, [24, 16, 16]);

    const solver = new CpuLbmSolver(grid, {
      direction: '+x',
      inletSpeed: 0.065,
      tau: 0.512,
    });
    solver.stepBatch(160);
    const flow = solver.extractFlowField();

    for (let i = 0; i < flow.vx.length; i++) {
      expect(Number.isFinite(flow.vx[i])).toBe(true);
      expect(Number.isFinite(flow.vy[i])).toBe(true);
      expect(Number.isFinite(flow.vz[i])).toBe(true);
      expect(Number.isFinite(flow.pressure[i])).toBe(true);
      expect(Math.hypot(flow.vx[i], flow.vy[i], flow.vz[i])).toBeLessThan(0.45);
      expect(flow.pressure[i]).toBeGreaterThanOrEqual(-1);
      expect(flow.pressure[i]).toBeLessThanOrEqual(1);
    }

    let frontSolidX = -1;
    for (let x = 0; x < 24; x++) {
      if (grid.mask[voxelIndex(24, 16, x, 8, 8)] === 1) {
        frontSolidX = x;
        break;
      }
    }
    expect(flow.pressure[voxelIndex(24, 16, frontSolidX - 1, 8, 8)]).toBeGreaterThan(0.1);
  });

  it('applies angled inflow (angleDeg: 10) consistently in obstacle-free and obstacle domains', () => {
    const emptyGrid: VoxelGrid = {
      nx: 12,
      ny: 10,
      nz: 10,
      mask: new Uint8Array(12 * 10 * 10),
      boundsMin: [0, 0, 0],
      boundsMax: [0, 0, 0],
    };

    const rad = (10 * Math.PI) / 180;
    const expectedVx = 0.065 * Math.cos(rad);
    const expectedVy = 0.065 * Math.sin(rad);

    const freeSolver = new CpuLbmSolver(emptyGrid, {
      direction: '+x',
      inletSpeed: 0.065,
      tau: 0.55,
      angleDeg: 10,
    });
    freeSolver.stepBatch(30);
    const freeFlow = freeSolver.extractFlowField();

    for (let i = 0; i < freeFlow.vx.length; i++) {
      expect(freeFlow.vx[i]).toBeCloseTo(expectedVx, 5);
      expect(freeFlow.vy[i]).toBeCloseTo(expectedVy, 5);
      expect(freeFlow.vz[i]).toBeCloseTo(0, 6);
    }

    const { positions, indices } = createHollowUnitCube();
    const cubeGrid = voxelizeExternalMesh(positions, indices, [24, 16, 16]);
    const cubeSolver = new CpuLbmSolver(cubeGrid, {
      direction: '+x',
      inletSpeed: 0.065,
      tau: 0.512,
      angleDeg: 10,
    });
    cubeSolver.stepBatch(80);
    const cubeFlow = cubeSolver.extractFlowField();

    const inletCellIdx = voxelIndex(24, 16, 0, 12, 8);
    expect(cubeGrid.mask[inletCellIdx]).toBe(0);
    expect(cubeFlow.vx[inletCellIdx]).toBeCloseTo(expectedVx, 5);
    expect(cubeFlow.vy[inletCellIdx]).toBeCloseTo(expectedVy, 5);

    const upstreamSampleIdx = voxelIndex(24, 16, 2, 12, 8);
    expect(cubeGrid.mask[upstreamSampleIdx]).toBe(0);
    expect(cubeFlow.vx[upstreamSampleIdx]).toBeGreaterThan(0.05);
    expect(cubeFlow.vy[upstreamSampleIdx]).toBeGreaterThan(0.008);
  });
});

describe('computeSolverParamsFromFlow & computeInletDirectionVector', () => {
  it('maps physical airspeed, density, and Re overrides into stable lattice viscosity parameters', () => {
    const seaLevel = computeSolverParamsFromFlow(
      { airspeed: 25, density: 1.225, angleDeg: 0, reynoldsOverride: null, domainScale: 1.0 },
      18.2
    );
    expect(seaLevel.inletSpeed).toBe(0.065);
    expect(seaLevel.effectiveRe).toBe(Math.round((1.225 * 25 * 1.0) / 1.81e-5));
    expect(seaLevel.tau).toBeCloseTo(0.512, 6);

    const midRe = computeSolverParamsFromFlow(
      { airspeed: 25, density: 1.225, angleDeg: 10, reynoldsOverride: 500, domainScale: 1.0 },
      25
    );
    expect(midRe.effectiveRe).toBe(500);
    expect(midRe.inletSpeed).toBe(0.065);
    expect(midRe.tau).toBeCloseTo(0.512, 6);

    const viscousRe = computeSolverParamsFromFlow(
      { airspeed: 10, density: 0.5, angleDeg: -10, reynoldsOverride: 200, domainScale: 1.0 },
      20
    );
    expect(viscousRe.effectiveRe).toBe(200);
    // nu = (0.065 * 20) / 200 = 0.0065 -> tau = 0.5 + 3 * 0.0065 = 0.5195
    expect(viscousRe.tau).toBeCloseTo(0.5195, 6);

    const upperClamp = computeSolverParamsFromFlow(
      { airspeed: 5, density: 0.2, angleDeg: 0, reynoldsOverride: 10, domainScale: 1.0 },
      20
    );
    expect(upperClamp.tau).toBeCloseTo(0.5 + 3 * 0.08, 6);
  });

  it('tilts inflow unit vector properly across all 6 axes', () => {
    const rad = (10 * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);

    expect(computeInletDirectionVector('+x', 10)[0]).toBeCloseTo(c, 6);
    expect(computeInletDirectionVector('+x', 10)[1]).toBeCloseTo(s, 6);
    expect(computeInletDirectionVector('-x', 10)[0]).toBeCloseTo(-c, 6);
    expect(computeInletDirectionVector('-x', 10)[1]).toBeCloseTo(s, 6);
    expect(computeInletDirectionVector('+z', 10)[1]).toBeCloseTo(s, 6);
    expect(computeInletDirectionVector('+z', 10)[2]).toBeCloseTo(c, 6);
    expect(computeInletDirectionVector('-z', 10)[1]).toBeCloseTo(s, 6);
    expect(computeInletDirectionVector('-z', 10)[2]).toBeCloseTo(-c, 6);
    expect(computeInletDirectionVector('+y', 10)[0]).toBeCloseTo(s, 6);
    expect(computeInletDirectionVector('+y', 10)[1]).toBeCloseTo(c, 6);
    expect(computeInletDirectionVector('-y', 10)[0]).toBeCloseTo(s, 6);
    expect(computeInletDirectionVector('-y', 10)[1]).toBeCloseTo(-c, 6);
  });
});

describe('WebGLLbmSolver', () => {
  it('compiles valid GLSL ES 3.00 shaders, runs MRT ping-pong steps, extracts flow field, and disposes cleanly', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, [24, 16, 16]);
    const mock = createMockWebGL2Context({ hasFloatColorBuffer: true });

    const solver = new WebGLLbmSolver(mock.gl, grid, { direction: '+x', inletSpeed: 0.08 });

    // Check atlas layout geometry formula.
    const layout = computeAtlasLayout(24, 16, 16);
    expect(layout.sliceCols).toBe(4);
    expect(layout.sliceRows).toBe(4);
    expect(layout.atlasWidth).toBe(96);
    expect(layout.atlasHeight).toBe(64);

    // Check captured vertex & fragment shaders from constructor compilation.
    expect(mock.shaderSources).toHaveLength(4);
    for (const entry of mock.shaderSources) {
      assertValidGlslEs300(entry.source, entry.type === mock.gl.FRAGMENT_SHADER);
    }

    const fragmentShaders = mock.shaderSources.filter((s) => s.type === mock.gl.FRAGMENT_SHADER);
    expect(fragmentShaders).toHaveLength(2);
    const stepFs = fragmentShaders[0].source;
    const macroFs = fragmentShaders[1].source;

    // Verify step shader contains all 5 MRT outputs, LES relaxation, uInlet, and D3Q19 populations f0..f18 and o0..o18.
    for (let loc = 0; loc < 5; loc++) {
      expect(stepFs).toContain(`layout(location = ${loc}) out vec4 outF${loc};`);
    }
    expect(stepFs).toContain('uniform float uTau;');
    expect(stepFs).toContain('uniform vec3 uInlet;');
    expect(stepFs).toContain('float spongeFrac =');
    expect(stepFs).toContain('float tauLocal = uTau + 0.3500 * spongeFrac * spongeFrac;');
    expect(stepFs).toContain('float tauEff =');
    expect(stepFs).toContain('float omegaEff =');
    for (let k = 0; k < D3Q19_Q; k++) {
      expect(stepFs).toContain(`float f${k} =`);
      expect(stepFs).toContain(`float feq${k} =`);
      expect(stepFs).toContain(`float o${k} =`);
      expect(macroFs).toContain(`m${k}`);
    }

    // Verify RGBA32F was selected when EXT_color_buffer_float is available.
    expect(mock.uploadedInternalFormats).toContain(mock.gl.RGBA32F);
    expect(mock.uploadedInternalFormats).toContain(mock.gl.R8);

    solver.stepBatch(10);
    expect(mock.drawCalls).toBe(10);
    expect(mock.maxDrawBuffersSeen).toBe(5);

    const flow = solver.extractFlowField();
    expect(mock.drawCalls).toBe(11);
    expect(mock.readPixelsCalls).toBe(1);
    expect(flow.vx.length).toBe(24 * 16 * 16);

    // Solid center remains strictly 0 velocity & 0 pressure.
    const centerIdx = voxelIndex(24, 16, 12, 8, 8);
    expect(grid.mask[centerIdx]).toBe(1);
    expect(flow.vx[centerIdx]).toBe(0);
    expect(flow.vy[centerIdx]).toBe(0);
    expect(flow.vz[centerIdx]).toBe(0);
    expect(flow.pressure[centerIdx]).toBe(0);

    // Dispose cleans up all allocated WebGL2 resources and is idempotent.
    solver.dispose();
    solver.dispose();
    expect(mock.deletedTextures).toBe(mock.createdTextures);
    expect(mock.deletedFbos).toBe(mock.createdFbos);
    expect(mock.deletedPrograms).toBe(mock.createdPrograms);
    expect(mock.deletedShaders).toBe(mock.createdShaders);
    expect(mock.deletedVaos).toBe(mock.createdVaos);
    expect(() => solver.stepBatch(1)).toThrow(/disposed/i);
  });

  it('falls back to EXT_color_buffer_half_float (RGBA16F) when EXT_color_buffer_float is unavailable', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, [16, 12, 12]);
    const mock = createMockWebGL2Context({
      hasFloatColorBuffer: false,
      hasHalfFloatColorBuffer: true,
      implReadType: 0x140b, // HALF_FLOAT
    });

    const solver = new WebGLLbmSolver(mock.gl, grid, { direction: '-y' });
    expect(mock.uploadedInternalFormats).toContain(mock.gl.RGBA16F);
    expect(mock.uploadedInternalFormats).not.toContain(mock.gl.RGBA32F);

    solver.stepBatch(2);
    const flow = solver.extractFlowField();
    expect(flow.vx[0]).toBeCloseTo(0.08, 2);

    solver.dispose();
    expect(mock.deletedTextures).toBe(mock.createdTextures);
  });

  it('rejects unsupported WebGL float extensions and invalid solver parameters without leaking', () => {
    const { positions, indices } = createHollowUnitCube();
    const grid = voxelizeExternalMesh(positions, indices, [16, 12, 10]);

    const layout = computeAtlasLayout(16, 12, 10);
    expect(layout).toEqual({
      sliceCols: 4,
      sliceRows: 3,
      atlasWidth: 64,
      atlasHeight: 36,
    });

    const noFloatMock = createMockWebGL2Context({
      hasFloatColorBuffer: false,
      hasHalfFloatColorBuffer: false,
    });
    expect(() => new WebGLLbmSolver(noFloatMock.gl, grid, { direction: '+x' })).toThrow(/EXT_color_buffer/);

    expect(() => new CpuLbmSolver(grid, { direction: '+x', tau: 0.5 })).toThrow(/tau/);
    expect(() => new CpuLbmSolver(grid, { direction: '+x', inletSpeed: -0.01 })).toThrow(/inletSpeed/);
  });
});

describe('normalizePressureField detrending and Cp scaling', () => {
  it('removes linear axial background pressure drop and scales Cp stagnation/suction cleanly', () => {
    const nx = 16;
    const ny = 8;
    const nz = 8;
    const total = nx * ny * nz;
    const mask = new Uint8Array(total);
    const rho = new Float32Array(total);
    const pressure = new Float32Array(total);

    // Solid obstacle in center slices x = 7..8
    for (let z = 3; z <= 4; z++) {
      for (let y = 3; y <= 4; y++) {
        for (let x = 7; x <= 8; x++) {
          mask[voxelIndex(nx, ny, x, y, z)] = 1;
        }
      }
    }

    // Background linear axial drop along +x: 1.008 at x=0 down to 1.000 at x=15
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const idx = voxelIndex(nx, ny, x, y, z);
          rho[idx] = mask[idx] !== 0 ? 1.0 : 1.008 - 0.0005 * x;
        }
      }
    }

    // Pure linear axial gradient with obstacle must vanish to ~0 across fluid cells
    normalizePressureField(rho, mask, pressure, nx, ny, nz, 'x', 0.08);
    expect(Math.abs(pressure[voxelIndex(nx, ny, 2, 1, 1)])).toBeLessThan(1e-4);
    expect(Math.abs(pressure[voxelIndex(nx, ny, 13, 1, 1)])).toBeLessThan(1e-4);

    const u0 = 0.08;
    const cp021RhoDelta = 0.21 * 3.0 * (0.5 * 1.0 * u0 * u0); // realistic nose/intake Cp = +0.21 / -0.21
    const stagIdx = voxelIndex(nx, ny, 6, 4, 4);
    const wakeIdx = voxelIndex(nx, ny, 9, 4, 4);
    rho[stagIdx] += cp021RhoDelta;
    rho[wakeIdx] -= cp021RhoDelta;

    normalizePressureField(rho, mask, pressure, nx, ny, nz, 'x', u0);

    // Undisturbed upstream and downstream freestream cells remain neutral (~0) despite axial slope
    expect(Math.abs(pressure[voxelIndex(nx, ny, 2, 1, 1)])).toBeLessThan(0.01);
    expect(Math.abs(pressure[voxelIndex(nx, ny, 13, 1, 1)])).toBeLessThan(0.01);

    // Realistic Cp = ±0.21 stagnation/wake peaks map cleanly into vivid red (>0.85) and deep blue (<-0.85)
    expect(pressure[stagIdx]).toBeGreaterThan(0.85);
    expect(pressure[wakeIdx]).toBeLessThan(-0.85);
    expect(pressure[voxelIndex(nx, ny, 7, 3, 3)]).toBe(0);
  });

  it('guards against zero freestream speed u0 = 0 without NaN or Infinity', () => {
    const nx = 6;
    const ny = 4;
    const nz = 4;
    const total = nx * ny * nz;
    const mask = new Uint8Array(total);
    const rho = new Float32Array(total).fill(1.0);
    const pressure = new Float32Array(total);
    rho[voxelIndex(nx, ny, 2, 2, 2)] = 1.002;
    mask[voxelIndex(nx, ny, 3, 2, 2)] = 1;

    normalizePressureField(rho, mask, pressure, nx, ny, nz, 'y', 0);

    for (let i = 0; i < total; i++) {
      expect(Number.isFinite(pressure[i])).toBe(true);
      expect(pressure[i]).toBeGreaterThanOrEqual(-1);
      expect(pressure[i]).toBeLessThanOrEqual(1);
    }
    expect(pressure[voxelIndex(nx, ny, 3, 2, 2)]).toBe(0);
  });
});
