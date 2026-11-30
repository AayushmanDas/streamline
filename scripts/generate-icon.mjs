import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const SIZE = 256;
const BUILD_DIR = path.resolve(process.cwd(), 'build');

// CRC32 lookup table for PNG chunk encoding
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC_TABLE[n] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type, data) {
  const typeBuf = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);

  const crcInput = Buffer.concat([typeBuf, data]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);

  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function encodePngRgba(width, height, rgba) {
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type RGBA
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    const rowStart = y * (stride + 1);
    raw[rowStart] = 0; // filter type None
    rgba.copy(raw, rowStart + 1, y * stride, (y + 1) * stride);
  }

  const compressed = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    signature,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', compressed),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
}

function encodeIcoFromPng(pngBuffer) {
  // Single 256x256 PNG-compressed Windows ICO image
  const header = Buffer.alloc(6);
  header.writeUInt16LE(0, 0); // reserved
  header.writeUInt16LE(1, 2); // type: 1 = ICO
  header.writeUInt16LE(1, 4); // count: 1 image

  const entry = Buffer.alloc(16);
  entry[0] = 0; // width: 0 represents 256px
  entry[1] = 0; // height: 0 represents 256px
  entry[2] = 0; // color palette count
  entry[3] = 0; // reserved
  entry.writeUInt16LE(1, 4); // color planes
  entry.writeUInt16LE(32, 6); // bits per pixel
  entry.writeUInt32LE(pngBuffer.length, 8);
  entry.writeUInt32LE(22, 12); // image data offset (6 + 16)

  return Buffer.concat([header, entry, pngBuffer]);
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function mixColor(a, b, t) {
  const u = clamp(t, 0, 1);
  return [
    a[0] + (b[0] - a[0]) * u,
    a[1] + (b[1] - a[1]) * u,
    a[2] + (b[2] - a[2]) * u,
  ];
}

function blendOver(dst, srcRgb, alpha) {
  const a = clamp(alpha, 0, 1);
  dst[0] = srcRgb[0] * a + dst[0] * (1 - a);
  dst[1] = srcRgb[1] * a + dst[1] * (1 - a);
  dst[2] = srcRgb[2] * a + dst[2] * (1 - a);
}

function sdRoundedBox(px, py, halfW, halfH, radius) {
  const qx = Math.abs(px) - (halfW - radius);
  const qy = Math.abs(py) - (halfH - radius);
  const outDist = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
  const inDist = Math.min(Math.max(qx, qy), 0);
  return outDist + inDist - radius;
}

// Build closed NACA-4412 style airfoil polygon in pixel space
function buildAirfoilPolygon() {
  const m = 0.045;
  const p = 0.4;
  const t = 0.14;
  const steps = 64;

  const chord = 152;
  const originX = 52;
  const originY = 174;
  const aoaRad = (-8 * Math.PI) / 180;
  const cosA = Math.cos(aoaRad);
  const sinA = Math.sin(aoaRad);

  const upper = [];
  const lower = [];

  for (let i = 0; i <= steps; i++) {
    // Cosine clustering for smooth leading edge curvature
    const beta = (i / steps) * Math.PI;
    const x = 0.5 * (1 - Math.cos(beta));
    const yt =
      5 *
      t *
      (0.2969 * Math.sqrt(x) -
        0.126 * x -
        0.3516 * x * x +
        0.2843 * x * x * x -
        0.1036 * x * x * x * x);

    let yc = 0;
    let dyc = 0;
    if (x < p) {
      yc = (m / (p * p)) * (2 * p * x - x * x);
      dyc = ((2 * m) / (p * p)) * (p - x);
    } else {
      yc = (m / ((1 - p) * (1 - p))) * (1 - 2 * p + 2 * p * x - x * x);
      dyc = ((2 * m) / ((1 - p) * (1 - p))) * (p - x);
    }

    const theta = Math.atan(dyc);
    const xu = x - yt * Math.sin(theta);
    const yu = -(yc + yt * Math.cos(theta)); // negative = upward in pixel coordinates
    const xl = x + yt * Math.sin(theta);
    const yl = -(yc - yt * Math.cos(theta));

    const toPx = (nx, ny) => {
      const lx = nx * chord;
      const ly = ny * chord;
      return [originX + lx * cosA - ly * sinA, originY + lx * sinA + ly * cosA];
    };

    upper.push(toPx(xu, yu));
    if (i > 0 && i < steps) {
      lower.push(toPx(xl, yl));
    }
  }

  return [...upper, ...lower.reverse()];
}

function signedDistancePolygon(px, py, poly) {
  let d2 = Infinity;
  let inside = false;
  const n = poly.length;

  for (let i = 0, j = n - 1; i < n; j = i++) {
    const [ax, ay] = poly[j];
    const [bx, by] = poly[i];

    const ex = bx - ax;
    const ey = by - ay;
    const wx = px - ax;
    const wy = py - ay;
    const denom = ex * ex + ey * ey;
    const proj = denom > 0 ? clamp((wx * ex + wy * ey) / denom, 0, 1) : 0;
    const dx = wx - ex * proj;
    const dy = wy - ey * proj;
    const segD2 = dx * dx + dy * dy;
    if (segD2 < d2) d2 = segD2;

    if ((ay > py) !== (by > py) && px < ((bx - ax) * (py - ay)) / (by - ay) + ax) {
      inside = !inside;
    }
  }

  const dist = Math.sqrt(d2);
  return inside ? -dist : dist;
}

// Sample three smooth aerodynamic streamline curves curving over the airfoil
function buildStreamlines() {
  const numSamples = 140;
  const xStart = 34;
  const xEnd = 222;

  const specs = [
    {
      yBase: 86,
      liftAmp: 20,
      liftCenter: 0.34,
      liftWidth: 0.25,
      wakeDip: 10,
      halfWidth: 4.2,
    },
    {
      yBase: 112,
      liftAmp: 25,
      liftCenter: 0.36,
      liftWidth: 0.23,
      wakeDip: 12,
      halfWidth: 4.8,
    },
    {
      yBase: 138,
      liftAmp: 29,
      liftCenter: 0.38,
      liftWidth: 0.22,
      wakeDip: 12,
      halfWidth: 4.5,
    },
  ];

  return specs.map((spec) => {
    const pts = [];
    for (let i = 0; i <= numSamples; i++) {
      const u = i / numSamples;
      const x = xStart + (xEnd - xStart) * u;
      const upwash = Math.exp(-Math.pow((u - spec.liftCenter) / spec.liftWidth, 2));
      const downwash = smoothstep(0.45, 0.96, u) * spec.wakeDip;
      const wakeRipple = Math.sin((u - 0.5) * Math.PI * 1.4) * (u > 0.5 ? 2.2 : 0);
      const y = spec.yBase - spec.liftAmp * upwash + downwash + wakeRipple;
      pts.push([x, y, u]);
    }
    return { pts, halfWidth: spec.halfWidth };
  });
}

function closestPointOnCurve(px, py, pts) {
  let minD2 = Infinity;
  let bestU = 0;

  for (let i = 0; i < pts.length - 1; i++) {
    const [ax, ay, au] = pts[i];
    const [bx, by, bu] = pts[i + 1];
    const ex = bx - ax;
    const ey = by - ay;
    const denom = ex * ex + ey * ey;
    const t = denom > 0 ? clamp(((px - ax) * ex + (py - ay) * ey) / denom, 0, 1) : 0;
    const dx = px - (ax + ex * t);
    const dy = py - (ay + ey * t);
    const d2 = dx * dx + dy * dy;
    if (d2 < minD2) {
      minD2 = d2;
      bestU = au + (bu - au) * t;
    }
  }

  return { dist: Math.sqrt(minD2), u: bestU };
}

function streamlineGradientColor(u) {
  const orange = [249, 115, 22]; // #f97316
  const gold = [251, 146, 60]; // warm bridge
  const cyan = [56, 189, 248]; // #38bdf8
  const emerald = [34, 197, 94]; // #22c55e

  if (u < 0.22) {
    return mixColor(orange, gold, smoothstep(0.05, 0.22, u));
  }
  if (u < 0.52) {
    return mixColor(gold, cyan, smoothstep(0.22, 0.52, u));
  }
  return mixColor(cyan, emerald, smoothstep(0.52, 0.92, u));
}

function renderIcon() {
  const rgba = Buffer.alloc(SIZE * SIZE * 4);
  const airfoilPoly = buildAirfoilPolygon();
  const streamlines = buildStreamlines();

  const bgColor = [13, 16, 21]; // #0d1015
  const borderColor = [30, 41, 59]; // #1e293b
  const center = (SIZE - 1) * 0.5;
  const halfBox = 114;
  const cornerRadius = 46;
  const borderThickness = 2.6;

  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const boxDist = sdRoundedBox(x - center, y - center, halfBox, halfBox, cornerRadius);
      const outerAlpha = 1 - smoothstep(-0.75, 0.75, boxDist);

      if (outerAlpha <= 0.001) {
        continue;
      }

      // Base dark background with faint cool radial depth near center
      const rad = Math.hypot(x - center, y - center) / 145;
      const bgShade = [
        bgColor[0] + Math.max(0, 1 - rad) * 6,
        bgColor[1] + Math.max(0, 1 - rad) * 9,
        bgColor[2] + Math.max(0, 1 - rad) * 14,
      ];
      const rgb = [...bgShade];

      // Subtle aerodynamic ambient glow under streamlines
      for (const stream of streamlines) {
        const { dist, u } = closestPointOnCurve(x, y, stream.pts);
        if (dist < 22) {
          const tipFade = smoothstep(0, 0.08, u) * (1 - smoothstep(0.88, 1, u));
          const glow = Math.exp(-Math.pow(dist / 9.5, 2)) * 0.16 * tipFade;
          const col = streamlineGradientColor(u);
          blendOver(rgb, col, glow);
        }
      }

      // Sleek airfoil silhouette
      const wingDist = signedDistancePolygon(x, y, airfoilPoly);
      if (wingDist < 2.0) {
        const fillCov = 1 - smoothstep(-0.75, 0.75, wingDist);
        const rimFactor = 1 - smoothstep(0, 1.8, Math.abs(wingDist + 0.35));
        const wingGrad = clamp((y - 120) / 56, 0, 1);
        const wingBody = mixColor([36, 48, 68], [21, 28, 40], wingGrad);
        const wingRim = [100, 116, 139];
        const wingColor = mixColor(wingBody, wingRim, rimFactor * 0.65);
        blendOver(rgb, wingColor, fillCov);
      }

      // Crisp anti-aliased streamline ribbons
      for (const stream of streamlines) {
        const { dist, u } = closestPointOnCurve(x, y, stream.pts);
        const taper = 0.65 + 0.35 * Math.sin(u * Math.PI);
        const hw = stream.halfWidth * taper;
        if (dist < hw + 1.5) {
          const endFade = smoothstep(0, 0.05, u) * (1 - smoothstep(0.94, 1, u));
          const cov = (1 - smoothstep(hw - 0.85, hw + 0.85, dist)) * endFade;
          const coreHighlight = 1 - smoothstep(0, hw * 0.65, dist);
          const baseCol = streamlineGradientColor(u);
          const brightCol = mixColor(baseCol, [248, 250, 252], coreHighlight * 0.28);
          blendOver(rgb, brightCol, cov);
        }
      }

      // Subtle rounded-square border (#1e293b)
      const innerEdge = boxDist + borderThickness;
      if (innerEdge > -1.0) {
        const borderMask = smoothstep(-0.85, 0.65, innerEdge);
        blendOver(rgb, borderColor, borderMask * 0.95);
      }

      const idx = (y * SIZE + x) * 4;
      rgba[idx] = Math.round(clamp(rgb[0], 0, 255));
      rgba[idx + 1] = Math.round(clamp(rgb[1], 0, 255));
      rgba[idx + 2] = Math.round(clamp(rgb[2], 0, 255));
      rgba[idx + 3] = Math.round(clamp(outerAlpha * 255, 0, 255));
    }
  }

  return rgba;
}

fs.mkdirSync(BUILD_DIR, { recursive: true });
const rgba = renderIcon();
const pngBuffer = encodePngRgba(SIZE, SIZE, rgba);
const icoBuffer = encodeIcoFromPng(pngBuffer);

const pngPath = path.join(BUILD_DIR, 'icon.png');
const icoPath = path.join(BUILD_DIR, 'icon.ico');

fs.writeFileSync(pngPath, pngBuffer);
fs.writeFileSync(icoPath, icoBuffer);

console.log(`Generated ${pngPath} (${pngBuffer.length} bytes)`);
console.log(`Generated ${icoPath} (${icoBuffer.length} bytes)`);
