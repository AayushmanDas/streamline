<div align="center">

<img src="electron/icon.png" alt="Streamline Logo" width="84" />

# STREAMLINE

**Zero-meshing, GPU-accelerated 3D Lattice Boltzmann wind tunnel for `.STEP` / `.STP` CAD assemblies.**

[![Download](https://img.shields.io/badge/Download-v1.1.0%20(.exe)-10b981?style=flat-square)](../../releases/latest)
[![Electron](https://img.shields.io/badge/Electron-Desktop-111114?style=flat-square&logo=electron&logoColor=white)](https://www.electronjs.org/)
[![Three.js](https://img.shields.io/badge/Three.js-WebGL2-111114?style=flat-square&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3b82f6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20x64-52525b?style=flat-square)](#download--run)

<br />

<img src="docs/cobra-maneuver.png" alt="Streamline Cobra Maneuver CFD" width="90%" />

</div>

---

## Download & Run

1. Go to the **[Releases](../../releases/latest)** page on the right side of this repository.
2. Download **`Streamline 1.1.0.exe`** (portable Windows x64 executable—no installer required).
3. Double-click to launch, drag and drop any `.step` or `.stp` file onto the viewport (or click **Sample Wing**), and hit **Start Airflow**.

> **Note:** Requires Windows 10/11 (x64) with a WebGL2-capable GPU. Because the binary is unsigned, Windows SmartScreen may prompt once on first launch—click **More info → Run anyway**.

---

## Why Streamline?

Traditional CFD workflows force you through geometry repair, watertight surface stitching, and manual volume meshing before you ever see a single streamline. **Streamline** skips that overhead: drop in a raw `.step` or `.stp` assembly, orient it in the tunnel, and inspect steady-state airflow, wake vortices, and relative pressure ($C_p$) in seconds—all running locally on your GPU via WebGL2.

---

## Key Features

| Category | Capabilities |
| :--- | :--- |
| **GPU Fluid Solver** | Custom **WebGL2 D3Q19 LBM** engine (`MRT` 2D-atlas layout) with **BGK + Smagorinsky LES** subgrid turbulence ($C_s = 0.14$) and an automatic `CpuLbmSolver` fallback. |
| **Pressure & Boundaries** | Axial pressure detrending for symmetric $C_p$ scaling (`-1.0` low pressure to `+1.0` stagnation) paired with 4-layer sponge boundaries to damp outlet reflections. |
| **Smoke-Release Streamlines** | Silhouette-seeded continuous flow ribbons with progressive inlet-to-wake reveal on start, smooth inlet-to-outlet dissipation on stop, and adjustable trail brightness. |
| **3D Orientation & Pitch** | Interactive Three.js rotation gizmo (`TransformControls`) + `±90°` X/Y/Z snaps baked into the mesh prior to voxelization, combinable with `-25°` to `+25°` inflow pitch for extreme AoA setups. |
| **Tunnel & Flow Controls** | Selectable inflow axis (`±X`, `±Y`, `±Z`), airspeed (`5–100 m/s`), air density (`0.2–2.5 kg/m³`), auto/manual Reynolds number, and `100%–300%` uniform wind-tunnel volume scaling. |
| **Obsidian CAD Viewport** | Pitch-black `#09090b` studio canvas, 3-point lighting with `RoomEnvironment`, gunmetal `MeshPhysicalMaterial` + Fresnel rim, optional Crease Lines, real-time **Section Cut** (`X`/`Y`/`Z` + flip), and collapsible GPU-composited docks. |

---

## Solver Pipeline

```text
  .STEP / .STP File
         │
         ▼
  [ occt-import-js (WASM) ] ──▶ Triangulated Mesh + Euler Rotation
         │
         ▼
  [ Cartesian Voxelizer ]   ──▶ Solid Mask + Extended Upstream Lead-In
         │
         ▼
  [ WebGL2 D3Q19 LBM ]      ──▶ BGK + Smagorinsky LES + 4-Layer Sponge BC
         │
         ▼
  [ Ribbon Advection ]      ──▶ Silhouette-Seeded Streamlines + Detrended Cp
         │
         ▼
  [ Three.js Viewport ]     ──▶ Progressive Smoke Reveal / Clear-Out + Section Cut
```

<details>
<summary><strong>GPU Quality Tiers & High Fidelity Override</strong></summary>

Streamline automatically profiles your WebGL2 renderer at startup and selects a grid resolution, with an explicit **High Fidelity** override in the left dock:

| Tier | Lattice Resolution | Streamline Ribbons | Solver Steps |
| :--- | :---: | :---: | :---: |
| **Compatibility** | `64 × 40 × 40` | Auto | Auto |
| **Balanced** | `88 × 52 × 52` | Auto | Auto |
| **High** | `120 × 68 × 68` | Auto | Auto |
| **High Fidelity** *(Manual)* | `160 × 90 × 90` | `560` | `900` |

</details>

---

## Controls

| Action | Input |
| :--- | :--- |
| **Load CAD Model** | Drag & drop `.step` / `.stp` onto the viewport, click **Import .STEP / .STP**, or load **Sample Wing** |
| **Orbit / Pan / Zoom** | `Left-Drag` to orbit · `Right-Drag` (or `Shift + Left-Drag`) to pan · `Scroll` to zoom |
| **Reset Camera** | Press `R` |
| **Pause / Resume Flow** | Press `Space` (or click **Pause** / **Resume**) |
| **Skip Intro / Close Modal** | Click anywhere or press `Esc` |

---

<details>
<summary><strong>Building from Source (Developers)</strong></summary>

### Prerequisites
- **Node.js** `v20+` and `npm`
- A **WebGL2-capable GPU**

### Install & Run Locally
```bash
npm install
npm run dev
```

### Run Tests & Build Portable `.exe`
```bash
npm run typecheck        # TypeScript check (tsc --noEmit)
npm test                 # Unit test suite (vitest run)
npm run electron:build   # Outputs release/Streamline 1.1.0.exe
```

</details>

---

## Scope & Limitations

Streamline solves incompressible flow on a **uniform Cartesian voxel grid** using stair-stepped bounce-back solid boundaries rather than a body-fitted unstructured mesh. It is built for rapid aerodynamic intuition—spotting stagnation zones, flow separation, wake roll-up, and relative pressure gradients—rather than certified quantitative $C_L / C_D$ validation.