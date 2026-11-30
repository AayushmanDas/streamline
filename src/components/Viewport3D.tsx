import { useCallback, useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  computeInletDirectionVector,
  type FlowParameters,
  type WindDirection,
} from '../engine/lbmSolver';
import type { SimulationResult } from '../engine/simulationRunner';
import type { NormalizedMeshData } from '../engine/stepLoader';
import { buildContinuousStreamlineRibbons } from '../engine/streamlineRibbons';
import type { GpuTier, SimulationPreset } from '../utils/gpuTier';

export interface SectionPlaneState {
  enabled: boolean;
  axis: 'x' | 'y' | 'z';
  /** World-space cut position along the chosen axis, range [-1.25, 1.25] */
  position: number;
  flipped: boolean;
}

export interface Viewport3DProps {
  mesh: NormalizedMeshData | null;
  direction: WindDirection;
  simulationResult: SimulationResult | null;
  preset: SimulationPreset;
  isPlaying: boolean;
  isExitingFlow?: boolean;
  onExitComplete?: () => void;
  flowParams: FlowParameters;
  trailBrightness: number;
  sectionPlane: SectionPlaneState;
  showCreaseLines?: boolean;
  modelRotation: [number, number, number];
  isRotateMode: boolean;
  onModelRotationChange: (rot: [number, number, number]) => void;
  isFlowLocked?: boolean;
}

const DEFAULT_CAMERA_POS = new THREE.Vector3(2.85, 1.85, 3.05);
const DEFAULT_CAMERA_TARGET = new THREE.Vector3(0, 0, 0);
const BG_COLOR = '#09090b';
const DEFAULT_FLOOR_Y = -1.15;
const WIND_ARROW_COLOR = '#38bdf8';
const SECTION_GUIDE_COLOR = '#60a5fa';
const SECTION_GUIDE_SIZE = 2.6;
const RIBBON_WORLD_WIDTH = 0.018;
const RIBBON_REVEAL_DURATION_SECONDS = 3.2;
const RIBBON_EXIT_DURATION_SECONDS = 1.4;

const TIER_RIBBON_COUNTS: Record<GpuTier, number> = {
  'high-fidelity': 560,
  high: 380,
  balanced: 260,
  compatibility: 160,
};

const RIBBON_VERTEX_SHADER = `
uniform float uRibbonWidth;

attribute vec3 aTangent;
attribute vec3 color;
attribute vec4 ribbonMeta;
attribute float aRevealProgress;

varying vec3 vColor;
varying vec3 vWorldPos;
varying float vArcLength;
varying float vSide;
varying float vSeedPhase;
varying float vFadeEnd;
varying float vRevealProgress;

void main() {
  vec3 worldPos = (modelMatrix * vec4(position, 1.0)).xyz;
  vec3 worldTangent = normalize(mat3(modelMatrix) * aTangent);

  vec3 viewVec = cameraPosition - worldPos;
  float viewLenSq = dot(viewVec, viewVec);
  vec3 viewDir = viewLenSq > 1e-8 ? viewVec * inversesqrt(viewLenSq) : vec3(0.0, 0.0, 1.0);

  vec3 rawSide = cross(worldTangent, viewDir);
  float sideLenSq = dot(rawSide, rawSide);
  vec3 sideDir;
  if (sideLenSq > 1e-6) {
    sideDir = rawSide * inversesqrt(sideLenSq);
  } else {
    vec3 fallbackAxis = abs(worldTangent.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    sideDir = normalize(cross(worldTangent, fallbackAxis));
  }

  float side = ribbonMeta.y;
  vec3 displacedPos = worldPos + sideDir * (side * uRibbonWidth);

  vColor = color;
  vWorldPos = displacedPos;
  vArcLength = ribbonMeta.x;
  vSide = side;
  vSeedPhase = ribbonMeta.z;
  vFadeEnd = ribbonMeta.w;
  vRevealProgress = aRevealProgress;

  gl_Position = projectionMatrix * viewMatrix * vec4(displacedPos, 1.0);
}
`;

const FLOOR_GRID_VERTEX_SHADER = `
varying vec3 vWorldPos;

void main() {
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vWorldPos = worldPosition.xyz;
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

const FLOOR_GRID_FRAGMENT_SHADER = `
varying vec3 vWorldPos;

float gridLine(vec2 coord, float spacing) {
  vec2 scaled = coord / spacing;
  vec2 deriv = max(fwidth(scaled), vec2(1e-5));
  vec2 grid = abs(fract(scaled - 0.5) - 0.5) / deriv;
  float dist = min(grid.x, grid.y);
  return 1.0 - clamp(dist, 0.0, 1.0);
}

void main() {
  vec2 xz = vWorldPos.xz;
  float minorLine = gridLine(xz, 0.5);
  float majorLine = gridLine(xz, 2.0);

  vec2 axisDeriv = max(fwidth(xz), vec2(1e-5));
  float xAxisMask = 1.0 - clamp(abs(xz.y) / (axisDeriv.y * 1.25), 0.0, 1.0);
  float zAxisMask = 1.0 - clamp(abs(xz.x) / (axisDeriv.x * 1.25), 0.0, 1.0);

  vec3 col = vec3(0.24, 0.245, 0.275);
  vec3 xAxisColor = vec3(0.82, 0.27, 0.29);
  vec3 zAxisColor = vec3(0.24, 0.68, 0.42);

  float alpha = max(minorLine * 0.06, majorLine * 0.16);

  col = mix(col, xAxisColor, xAxisMask);
  alpha = max(alpha, xAxisMask * 0.30);

  col = mix(col, zAxisColor, zAxisMask);
  alpha = max(alpha, zAxisMask * 0.30);

  float radialFade = 1.0 - smoothstep(2.4, 9.5, length(xz));
  alpha *= radialFade;

  if (alpha <= 0.001) {
    discard;
  }

  gl_FragColor = vec4(col, alpha);
}
`;

const RIBBON_FRAGMENT_SHADER = `
uniform float uTime;
uniform float uBrightness;
uniform float uClipEnabled;
uniform vec4 uClipPlane;
uniform float uReveal;
uniform float uExit;

varying vec3 vColor;
varying vec3 vWorldPos;
varying float vArcLength;
varying float vSide;
varying float vSeedPhase;
varying float vFadeEnd;
varying float vRevealProgress;

void main() {
  if (uClipEnabled > 0.5 && dot(vWorldPos, uClipPlane.xyz) + uClipPlane.w < 0.0) {
    discard;
  }

  if (vRevealProgress > uReveal || vRevealProgress < uExit) {
    discard;
  }

  float frontDist = uReveal - vRevealProgress;
  float frontActive = 1.0 - smoothstep(0.99, 1.0, uReveal);
  float tipFeather = mix(1.0, smoothstep(0.0, 0.02, frontDist), frontActive);
  float tipGlow = smoothstep(0.0, 0.015, frontDist) * (1.0 - smoothstep(0.015, 0.06, frontDist)) * frontActive;

  float exitActive = smoothstep(0.0, 0.02, uExit);
  float tailFeather = mix(1.0, smoothstep(uExit, uExit + 0.10, vRevealProgress), exitActive);

  float crossFade = pow(clamp(1.0 - abs(vSide), 1e-5, 1.0), 1.75);
  float wave1 = clamp(0.5 + 0.5 * sin(vArcLength * 5.2 - uTime * 4.8 + vSeedPhase), 1e-5, 1.0);
  float wave2 = clamp(0.5 + 0.5 * sin(vArcLength * 11.5 - uTime * 7.2 + vSeedPhase * 1.7), 1e-5, 1.0);
  float crest = pow(wave1, 2.4) * 0.7 + pow(wave2, 4.0) * 0.3;
  float baseAlpha = mix(0.14, 0.52, crest) * crossFade * vFadeEnd * mix(0.45, 1.25, clamp(uBrightness, 0.2, 1.8) / 1.8);
  float alpha = clamp((baseAlpha + 0.16 * crossFade * vFadeEnd * tipGlow) * tipFeather * tailFeather, 0.0, 1.0);
  vec3 col = vColor * (0.85 + 0.55 * crest + 0.45 * tipGlow) * uBrightness;

  if (alpha <= 0.002) {
    discard;
  }

  gl_FragColor = vec4(col, alpha);
}
`;

const _rotEuler = new THREE.Euler();
const _rotVec = new THREE.Vector3();

function computeRotatedBounds(
  boundsMin: readonly [number, number, number],
  boundsMax: readonly [number, number, number],
  rotation: readonly [number, number, number]
): { min: [number, number, number]; max: [number, number, number] } {
  const [rx, ry, rz] = rotation;
  if (rx === 0 && ry === 0 && rz === 0) {
    return {
      min: [boundsMin[0], boundsMin[1], boundsMin[2]],
      max: [boundsMax[0], boundsMax[1], boundsMax[2]],
    };
  }

  _rotEuler.set(rx, ry, rz, 'XYZ');
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let ix = 0; ix < 2; ix++) {
    const x = ix === 0 ? boundsMin[0] : boundsMax[0];
    for (let iy = 0; iy < 2; iy++) {
      const y = iy === 0 ? boundsMin[1] : boundsMax[1];
      for (let iz = 0; iz < 2; iz++) {
        const z = iz === 0 ? boundsMin[2] : boundsMax[2];
        _rotVec.set(x, y, z).applyEuler(_rotEuler);
        if (_rotVec.x < minX) minX = _rotVec.x;
        if (_rotVec.y < minY) minY = _rotVec.y;
        if (_rotVec.z < minZ) minZ = _rotVec.z;
        if (_rotVec.x > maxX) maxX = _rotVec.x;
        if (_rotVec.y > maxY) maxY = _rotVec.y;
        if (_rotVec.z > maxZ) maxZ = _rotVec.z;
      }
    }
  }

  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

function createWindArrowObject(
  mesh: NormalizedMeshData,
  direction: WindDirection,
  angleDeg: number,
  modelRotation: readonly [number, number, number]
): {
  group: THREE.Group;
  dispose: () => void;
} {
  const [dx, dy, dz] = computeInletDirectionVector(direction, angleDeg);
  const dirVec = new THREE.Vector3(dx, dy, dz).normalize();
  const group = new THREE.Group();

  const shaftLength = 0.62;
  const headLength = 0.24;
  const totalLength = shaftLength + headLength;
  const gapFromModel = 0.3;

  // Exact signed AABB support distance along the upstream direction (-dirVec)
  const rotatedBounds = computeRotatedBounds(mesh.boundsMin, mesh.boundsMax, modelRotation);
  const upX = -dirVec.x;
  const upY = -dirVec.y;
  const upZ = -dirVec.z;
  const upstreamExtent =
    (upX >= 0 ? rotatedBounds.max[0] : rotatedBounds.min[0]) * upX +
    (upY >= 0 ? rotatedBounds.max[1] : rotatedBounds.min[1]) * upY +
    (upZ >= 0 ? rotatedBounds.max[2] : rotatedBounds.min[2]) * upZ;
  const tailDistance = upstreamExtent + gapFromModel + totalLength;

    const material = new THREE.MeshStandardMaterial({
      color: WIND_ARROW_COLOR,
      emissive: WIND_ARROW_COLOR,
      emissiveIntensity: 0.45,
      roughness: 0.3,
      metalness: 0.1,
    });

    const shaftGeom = new THREE.CylinderGeometry(0.028, 0.028, shaftLength, 20);
    const headGeom = new THREE.ConeGeometry(0.085, headLength, 24);

    // Cylinder and cone both default to pointing along +Y; stack them along local +Y from 0..totalLength.
    const shaftMesh = new THREE.Mesh(shaftGeom, material);
    shaftMesh.position.set(0, shaftLength * 0.5, 0);

    const headMesh = new THREE.Mesh(headGeom, material);
    headMesh.position.set(0, shaftLength + headLength * 0.5, 0);

    group.add(shaftMesh, headMesh);
    group.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dirVec);
    group.position.copy(dirVec).multiplyScalar(-tailDistance);

    return {
      group,
      dispose: () => {
        shaftGeom.dispose();
        headGeom.dispose();
        material.dispose();
      },
    };
  }

function disposeObjectSubtree(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const renderable = obj as THREE.Mesh | THREE.LineSegments;
    if (renderable.geometry) {
      renderable.geometry.dispose();
    }
    const mat = renderable.material;
    if (Array.isArray(mat)) {
      for (const m of mat) {
        m.dispose();
      }
    } else if (mat) {
      mat.dispose();
    }
  });
}

const _clipNormal = new THREE.Vector3();
const _clipCoplanarPoint = new THREE.Vector3();

function updateSectionClipPlane(plane: THREE.Plane, section: SectionPlaneState): void {
  const sign = section.flipped ? -1 : 1;
  _clipNormal.set(
    section.axis === 'x' ? sign : 0,
    section.axis === 'y' ? sign : 0,
    section.axis === 'z' ? sign : 0
  );
  _clipCoplanarPoint.set(
    section.axis === 'x' ? section.position : 0,
    section.axis === 'y' ? section.position : 0,
    section.axis === 'z' ? section.position : 0
  );
  plane.setFromNormalAndCoplanarPoint(_clipNormal, _clipCoplanarPoint);
}

function updateSectionGuideTransform(
  guide: THREE.LineSegments,
  section: SectionPlaneState
): void {
  guide.visible = section.enabled;
  if (section.axis === 'x') {
    guide.rotation.set(0, Math.PI / 2, 0);
    guide.position.set(section.position, 0, 0);
  } else if (section.axis === 'y') {
    guide.rotation.set(-Math.PI / 2, 0, 0);
    guide.position.set(0, section.position, 0);
  } else {
    guide.rotation.set(0, 0, 0);
    guide.position.set(0, 0, section.position);
  }
}

export function Viewport3D({
  mesh,
  direction,
  simulationResult,
  preset,
  isPlaying,
  isExitingFlow = false,
  onExitComplete,
  flowParams,
  trailBrightness = 1.0,
  sectionPlane,
  showCreaseLines = false,
  modelRotation,
  isRotateMode,
  onModelRotationChange,
  isFlowLocked = false,
}: Viewport3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  const isPlayingRef = useRef<boolean>(isPlaying);
  isPlayingRef.current = isPlaying;

  const isExitingFlowRef = useRef<boolean>(isExitingFlow);
  isExitingFlowRef.current = isExitingFlow;

  const onExitCompleteRef = useRef<(() => void) | undefined>(onExitComplete);
  onExitCompleteRef.current = onExitComplete;

  const nullExitNotifiedRef = useRef<boolean>(false);

  const airspeedRef = useRef<number>(flowParams.airspeed);
  airspeedRef.current = flowParams.airspeed;

  const trailBrightnessRef = useRef<number>(trailBrightness);
  trailBrightnessRef.current = trailBrightness;

  const sectionPlaneRef = useRef<SectionPlaneState>(sectionPlane);
  sectionPlaneRef.current = sectionPlane;

  const showCreaseLinesRef = useRef<boolean>(showCreaseLines);
  showCreaseLinesRef.current = showCreaseLines;

  const modelRotationRef = useRef<[number, number, number]>(modelRotation);
  modelRotationRef.current = modelRotation;

  const onModelRotationChangeRef = useRef<(rot: [number, number, number]) => void>(
    onModelRotationChange
  );
  onModelRotationChangeRef.current = onModelRotationChange;

  const clipPlaneRef = useRef<THREE.Plane>(new THREE.Plane(new THREE.Vector3(0, 0, 1), 0));

  const sceneRef = useRef<THREE.Scene | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const orbitControlsRef = useRef<OrbitControls | null>(null);
  const transformControlsRef = useRef<TransformControls | null>(null);
  const floorGridRef = useRef<THREE.Mesh | null>(null);
  const sectionGuideRef = useRef<THREE.LineSegments | null>(null);
  const cadGroupRef = useRef<THREE.Group | null>(null);
  const featureEdgesRef = useRef<THREE.LineSegments | null>(null);
  const cadMaterialsRef = useRef<{
    surface: THREE.MeshPhysicalMaterial;
    edges: THREE.LineBasicMaterial;
  } | null>(null);
  const arrowGroupRef = useRef<{ group: THREE.Group; dispose: () => void } | null>(null);
  const ribbonRef = useRef<{
    mesh: THREE.Mesh;
    geometry: THREE.BufferGeometry;
    material: THREE.ShaderMaterial;
    revealElapsed: number;
    exitElapsed: number;
    exitCompleted: boolean;
  } | null>(null);
  const triggerCameraResetRef = useRef<(() => void) | null>(null);

  const syncSectionClip = useCallback((section: SectionPlaneState) => {
    const plane = clipPlaneRef.current;
    updateSectionClipPlane(plane, section);

    const cadMats = cadMaterialsRef.current;
    if (cadMats) {
      const planes = section.enabled ? [plane] : [];
      cadMats.surface.clippingPlanes = planes;
      cadMats.edges.clippingPlanes = planes;
    }

    const activeRibbons = ribbonRef.current;
    if (activeRibbons) {
      activeRibbons.material.uniforms.uClipEnabled.value = section.enabled ? 1.0 : 0.0;
      (activeRibbons.material.uniforms.uClipPlane.value as THREE.Vector4).set(
        plane.normal.x,
        plane.normal.y,
        plane.normal.z,
        plane.constant
      );
    }

    const guide = sectionGuideRef.current;
    if (guide) {
      updateSectionGuideTransform(guide, section);
    }
  }, []);

  // Initialize Three.js WebGLRenderer, scene, studio lights, floor grid, and OrbitControls once.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(BG_COLOR);
    sceneRef.current = scene;

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 100);
    camera.position.copy(DEFAULT_CAMERA_POS);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, preset.maxPixelRatio));
    renderer.setSize(width, height, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.98;
    renderer.localClippingEnabled = true;
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    pmremGenerator.compileEquirectangularShader();
    const roomEnvironment = new RoomEnvironment();
    const envRenderTarget = pmremGenerator.fromScene(roomEnvironment, 0.04);
    roomEnvironment.dispose();
    scene.environment = envRenderTarget.texture;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 0.8;
    controls.maxDistance = 28;
    controls.target.copy(DEFAULT_CAMERA_TARGET);
    controls.update();
    orbitControlsRef.current = controls;

    const transformControls = new TransformControls(camera, renderer.domElement);
    transformControls.setMode('rotate');
    transformControls.setSize(0.85);
    transformControls.detach();
    transformControls.enabled = false;
    const gizmoHelper = transformControls.getHelper();
    scene.add(gizmoHelper);
    transformControlsRef.current = transformControls;

    const handleTransformDraggingChanged = (event: { value: unknown }) => {
      const dragging = Boolean(event.value);
      controls.enabled = !dragging;
      if (!dragging && cadGroupRef.current) {
        const rot = cadGroupRef.current.rotation;
        onModelRotationChangeRef.current([rot.x, rot.y, rot.z]);
      }
    };
    const handleTransformObjectChange = () => {
      if (cadGroupRef.current) {
        const rot = cadGroupRef.current.rotation;
        onModelRotationChangeRef.current([rot.x, rot.y, rot.z]);
      }
    };
    transformControls.addEventListener('dragging-changed', handleTransformDraggingChanged);
    transformControls.addEventListener('objectChange', handleTransformObjectChange);

    // Blender-style radial-fading studio floor grid
    const floorGeom = new THREE.PlaneGeometry(40, 40);
    floorGeom.rotateX(-Math.PI / 2);
    const floorMat = new THREE.ShaderMaterial({
      vertexShader: FLOOR_GRID_VERTEX_SHADER,
      fragmentShader: FLOOR_GRID_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const floorMesh = new THREE.Mesh(floorGeom, floorMat);
    floorMesh.position.y = DEFAULT_FLOOR_Y;
    floorMesh.renderOrder = 0;
    scene.add(floorMesh);
    floorGridRef.current = floorMesh;

    // Subtle 2.6 x 2.6 section cut plane guide outline
    const guidePlaneGeom = new THREE.PlaneGeometry(SECTION_GUIDE_SIZE, SECTION_GUIDE_SIZE);
    const sectionGuideGeom = new THREE.EdgesGeometry(guidePlaneGeom);
    guidePlaneGeom.dispose();
    const sectionGuideMat = new THREE.LineBasicMaterial({
      color: SECTION_GUIDE_COLOR,
      transparent: true,
      opacity: 0.25,
      depthWrite: false,
    });
    const sectionGuideMesh = new THREE.LineSegments(sectionGuideGeom, sectionGuideMat);
    sectionGuideMesh.visible = false;
    sectionGuideMesh.renderOrder = 3;
    scene.add(sectionGuideMesh);
    sectionGuideRef.current = sectionGuideMesh;
    syncSectionClip(sectionPlaneRef.current);

      // Dramatic 3-point studio lighting paired with subtle RoomEnvironment reflections
      const hemiLight = new THREE.HemisphereLight(0xe4e8f0, 0x121216, 0.04);
      scene.add(hemiLight);

      const keyLight = new THREE.DirectionalLight(0xffffff, 1.8);
      keyLight.position.set(4.2, 7.2, 4.6);
      scene.add(keyLight);

      const fillLight = new THREE.DirectionalLight(0xcbd8ec, 0.18);
      fillLight.position.set(-5.0, 2.2, 3.5);
      scene.add(fillLight);

      const rimLight = new THREE.DirectionalLight(0xe2e8f0, 0.65);
      rimLight.position.set(-1.5, 3.5, -6.0);
      scene.add(rimLight);

      let resettingCamera = false;
      const cancelReset = () => {
        resettingCamera = false;
      };
      controls.addEventListener('start', cancelReset);

      triggerCameraResetRef.current = () => {
        resettingCamera = true;
      };

      const handleKeyDown = (event: KeyboardEvent) => {
        const target = event.target as HTMLElement | null;
        if (
          target &&
          (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)
        ) {
          return;
        }
        if (event.key === 'r' || event.key === 'R') {
          resettingCamera = true;
        }
      };
      window.addEventListener('keydown', handleKeyDown);

      const resizeObserver = new ResizeObserver((entries) => {
        const entry = entries[0];
        if (!entry) return;
        const w = Math.max(Math.floor(entry.contentRect.width), 1);
        const h = Math.max(Math.floor(entry.contentRect.height), 1);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, preset.maxPixelRatio));
        renderer.setSize(w, h, false);
      });
      resizeObserver.observe(container);

      let rafId = 0;
      let lastTimeMs = performance.now();

      const animate = (nowMs: number) => {
        rafId = requestAnimationFrame(animate);

        const dtSeconds = Math.min(Math.max((nowMs - lastTimeMs) / 1000, 0), 0.05);
        lastTimeMs = nowMs;

        if (resettingCamera) {
          const lerpAlpha = 1 - Math.exp(-9 * Math.max(dtSeconds, 1 / 120));
          camera.position.lerp(DEFAULT_CAMERA_POS, lerpAlpha);
          controls.target.lerp(DEFAULT_CAMERA_TARGET, lerpAlpha);
          if (
            camera.position.distanceToSquared(DEFAULT_CAMERA_POS) < 1e-4 &&
            controls.target.distanceToSquared(DEFAULT_CAMERA_TARGET) < 1e-4
          ) {
            camera.position.copy(DEFAULT_CAMERA_POS);
            controls.target.copy(DEFAULT_CAMERA_TARGET);
            resettingCamera = false;
          }
        }

        controls.update();

          const activeRibbons = ribbonRef.current;
          const speedScale = Math.sqrt(Math.max(airspeedRef.current, 1) / 25.0);
          const exiting = isExitingFlowRef.current;
          if (!exiting) {
            nullExitNotifiedRef.current = false;
          }

          if (activeRibbons) {
            if ((isPlayingRef.current || exiting) && dtSeconds > 0) {
              activeRibbons.material.uniforms.uTime.value += dtSeconds * speedScale;
              if (activeRibbons.revealElapsed < RIBBON_REVEAL_DURATION_SECONDS) {
                activeRibbons.revealElapsed = Math.min(
                  RIBBON_REVEAL_DURATION_SECONDS,
                  activeRibbons.revealElapsed + dtSeconds
                );
                const linearT = activeRibbons.revealElapsed / RIBBON_REVEAL_DURATION_SECONDS;
                const quadEaseOut = linearT * (2.0 - linearT);
                activeRibbons.material.uniforms.uReveal.value = 0.5 * (linearT + quadEaseOut);
              }
            }

            if (exiting && !activeRibbons.exitCompleted) {
              activeRibbons.exitElapsed = Math.min(
                RIBBON_EXIT_DURATION_SECONDS,
                activeRibbons.exitElapsed + dtSeconds
              );
              activeRibbons.material.uniforms.uExit.value =
                activeRibbons.exitElapsed / RIBBON_EXIT_DURATION_SECONDS;
              if (activeRibbons.exitElapsed >= RIBBON_EXIT_DURATION_SECONDS) {
                activeRibbons.exitCompleted = true;
                onExitCompleteRef.current?.();
              }
            }
          } else if (exiting && !nullExitNotifiedRef.current) {
            nullExitNotifiedRef.current = true;
            onExitCompleteRef.current?.();
          }

          renderer.render(scene, camera);
        };

        rafId = requestAnimationFrame(animate);

        return () => {
          cancelAnimationFrame(rafId);
          resizeObserver.disconnect();
          window.removeEventListener('keydown', handleKeyDown);
          transformControls.removeEventListener('dragging-changed', handleTransformDraggingChanged);
          transformControls.removeEventListener('objectChange', handleTransformObjectChange);
          transformControls.detach();
          scene.remove(gizmoHelper);
          transformControls.dispose();
          transformControlsRef.current = null;
          controls.removeEventListener('start', cancelReset);
          controls.dispose();
          orbitControlsRef.current = null;
          triggerCameraResetRef.current = null;

          if (cadGroupRef.current) {
            scene.remove(cadGroupRef.current);
            disposeObjectSubtree(cadGroupRef.current);
            cadGroupRef.current = null;
          }
          if (arrowGroupRef.current) {
            scene.remove(arrowGroupRef.current.group);
            arrowGroupRef.current.dispose();
            arrowGroupRef.current = null;
          }
            if (ribbonRef.current) {
              scene.remove(ribbonRef.current.mesh);
              ribbonRef.current.geometry.dispose();
              ribbonRef.current.material.dispose();
              ribbonRef.current = null;
            }

            scene.remove(sectionGuideMesh);
            sectionGuideGeom.dispose();
            sectionGuideMat.dispose();
            sectionGuideRef.current = null;
            cadMaterialsRef.current = null;

            scene.remove(floorMesh);
            floorGeom.dispose();
            floorMat.dispose();
            floorGridRef.current = null;

            scene.environment = null;
            envRenderTarget.dispose();
            pmremGenerator.dispose();

            renderer.dispose();
            if (renderer.domElement.parentNode === container) {
              container.removeChild(renderer.domElement);
            }
            rendererRef.current = null;
            sceneRef.current = null;
          };
        }, [syncSectionClip]);

        // Keep renderer pixel ratio in sync if preset changes.
        useEffect(() => {
          const renderer = rendererRef.current;
          const container = containerRef.current;
          if (!renderer || !container) return;
          renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, preset.maxPixelRatio));
          const w = Math.max(container.clientWidth, 1);
          const h = Math.max(container.clientHeight, 1);
          renderer.setSize(w, h, false);
        }, [preset.maxPixelRatio]);

        // Mount or replace CAD mesh and reposition floor grid.
        useEffect(() => {
          const scene = sceneRef.current;
          if (!scene) return;

          if (cadGroupRef.current) {
            scene.remove(cadGroupRef.current);
            disposeObjectSubtree(cadGroupRef.current);
            cadGroupRef.current = null;
          }
          featureEdgesRef.current = null;
          cadMaterialsRef.current = null;

          const floorGrid = floorGridRef.current;
          if (!mesh) {
            if (floorGrid) {
              floorGrid.position.y = DEFAULT_FLOOR_Y;
            }
            return;
          }

          const rotatedBounds = computeRotatedBounds(
            mesh.boundsMin,
            mesh.boundsMax,
            modelRotationRef.current
          );
          if (floorGrid) {
            floorGrid.position.y = rotatedBounds.min[1] - 0.15;
          }

          const group = new THREE.Group();
          const [rx, ry, rz] = modelRotationRef.current;
          group.rotation.set(rx, ry, rz);

          const geometry = new THREE.BufferGeometry();
          geometry.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
          geometry.setAttribute('normal', new THREE.BufferAttribute(mesh.normals, 3));
          geometry.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
          geometry.computeBoundingSphere();

          const surfaceMaterial = new THREE.MeshPhysicalMaterial({
            color: '#4a505c',
            metalness: 0.35,
            roughness: 0.38,
            clearcoat: 0.12,
            clearcoatRoughness: 0.42,
            envMapIntensity: 0.14,
            side: THREE.DoubleSide,
            polygonOffset: true,
            polygonOffsetFactor: 1,
            polygonOffsetUnits: 1,
          });
          surfaceMaterial.onBeforeCompile = (shader) => {
            shader.fragmentShader = shader.fragmentShader.replace(
              '#include <opaque_fragment>',
              `
              float ndotv = clamp(dot(normalize(normal), normalize(vViewPosition)), 0.0, 1.0);
              float rimFresnel = pow(max(1.0 - ndotv, 1e-4), 3.0) * 0.09;
              outgoingLight += vec3(0.84, 0.87, 0.92) * rimFresnel;
              #include <opaque_fragment>
              `
            );
          };
          surfaceMaterial.customProgramCacheKey = () => 'obsidian-gunmetal-clearcoat-v3';

          const cadMesh = new THREE.Mesh(geometry, surfaceMaterial);
          group.add(cadMesh);

          const edgesGeometry = new THREE.EdgesGeometry(geometry, 28);
          const edgesMaterial = new THREE.LineBasicMaterial({
            color: '#09090b',
            transparent: true,
            opacity: 0.28,
            depthWrite: false,
          });
          const featureEdges = new THREE.LineSegments(edgesGeometry, edgesMaterial);
          featureEdges.visible = showCreaseLinesRef.current;
          group.add(featureEdges);
          featureEdgesRef.current = featureEdges;

          const cadMaterials = { surface: surfaceMaterial, edges: edgesMaterial };
          cadMaterialsRef.current = cadMaterials;
          syncSectionClip(sectionPlaneRef.current);

          scene.add(group);
          cadGroupRef.current = group;

          triggerCameraResetRef.current?.();

          return () => {
            if (transformControlsRef.current?.object === group) {
              transformControlsRef.current.detach();
            }
            scene.remove(group);
            disposeObjectSubtree(group);
            if (featureEdgesRef.current === featureEdges) {
              featureEdgesRef.current = null;
            }
            if (cadGroupRef.current === group) {
              cadGroupRef.current = null;
            }
            if (cadMaterialsRef.current === cadMaterials) {
              cadMaterialsRef.current = null;
            }
          };
        }, [mesh, syncSectionClip]);

        // Toggle optional structural crease-line overlay visibility without rebuilding geometry.
        useEffect(() => {
          if (featureEdgesRef.current) {
            featureEdgesRef.current.visible = showCreaseLines;
          }
        }, [showCreaseLines]);

        // Keep CAD group Euler rotation and floor grid clearance synced with modelRotation.
        useEffect(() => {
          const group = cadGroupRef.current;
          const [rx, ry, rz] = modelRotation;
          if (group) {
            if (
              Math.abs(group.rotation.x - rx) > 1e-6 ||
              Math.abs(group.rotation.y - ry) > 1e-6 ||
              Math.abs(group.rotation.z - rz) > 1e-6
            ) {
              group.rotation.set(rx, ry, rz);
            }
          }

          const floorGrid = floorGridRef.current;
          if (floorGrid && mesh) {
            const rotatedBounds = computeRotatedBounds(mesh.boundsMin, mesh.boundsMax, modelRotation);
            floorGrid.position.y = rotatedBounds.min[1] - 0.15;
          }
        }, [mesh, modelRotation]);

        // Attach or detach rotation TransformControls gizmo cleanly.
        useEffect(() => {
          const transformControls = transformControlsRef.current;
          const orbitControls = orbitControlsRef.current;
          const group = cadGroupRef.current;
          if (!transformControls) return;

          const shouldShowGizmo = Boolean(
            mesh && group && isRotateMode && !isFlowLocked && simulationResult === null
          );
          if (shouldShowGizmo && group) {
            transformControls.enabled = true;
            transformControls.attach(group);
          } else {
            transformControls.detach();
            transformControls.enabled = false;
            if (orbitControls) {
              orbitControls.enabled = true;
            }
          }
        }, [mesh, isRotateMode, isFlowLocked, simulationResult]);

        // Mount 3D upstream wind arrow when a mesh is loaded and no streamlines are displayed.
        useEffect(() => {
          const scene = sceneRef.current;
          if (!scene) return;

          if (arrowGroupRef.current) {
            scene.remove(arrowGroupRef.current.group);
            arrowGroupRef.current.dispose();
            arrowGroupRef.current = null;
          }

          if (!mesh || simulationResult) {
            return;
          }

          const arrow = createWindArrowObject(mesh, direction, flowParams.angleDeg, modelRotation);
          scene.add(arrow.group);
          arrowGroupRef.current = arrow;

          return () => {
            scene.remove(arrow.group);
            arrow.dispose();
            if (arrowGroupRef.current === arrow) {
              arrowGroupRef.current = null;
            }
          };
        }, [mesh, direction, flowParams.angleDeg, modelRotation, simulationResult]);

        // Mount GPU-billboarded continuous pressure-colored streamline ribbons when simulationResult is ready.
        useEffect(() => {
          const scene = sceneRef.current;
          if (!scene) return;

            if (ribbonRef.current) {
              scene.remove(ribbonRef.current.mesh);
              ribbonRef.current.geometry.dispose();
              ribbonRef.current.material.dispose();
              ribbonRef.current = null;
            }

            if (!simulationResult) {
              return;
            }

    const targetCount = preset.ribbonCount ?? TIER_RIBBON_COUNTS[preset.tier];
            const ribbonData = buildContinuousStreamlineRibbons(
              simulationResult.flowField,
              simulationResult.voxelGrid,
              simulationResult.direction,
      targetCount
            );

            if (ribbonData.streamlineCount === 0 || ribbonData.indices.length === 0) {
              return;
            }

            const geometry = new THREE.BufferGeometry();
            geometry.setAttribute('position', new THREE.BufferAttribute(ribbonData.positions, 3));
            geometry.setAttribute('aTangent', new THREE.BufferAttribute(ribbonData.tangents, 3));
            geometry.setAttribute('color', new THREE.BufferAttribute(ribbonData.colors, 3));
            geometry.setAttribute('ribbonMeta', new THREE.BufferAttribute(ribbonData.ribbonMeta, 4));
            geometry.setAttribute(
              'aRevealProgress',
              new THREE.BufferAttribute(ribbonData.revealProgress, 1)
            );
            geometry.setIndex(new THREE.BufferAttribute(ribbonData.indices, 1));
            geometry.computeBoundingSphere();

            const material = new THREE.ShaderMaterial({
              uniforms: {
                uTime: { value: 0 },
                uRibbonWidth: { value: RIBBON_WORLD_WIDTH },
                uBrightness: { value: trailBrightnessRef.current },
                uClipEnabled: { value: 0.0 },
                uClipPlane: { value: new THREE.Vector4(0, 0, 1, 0) },
                uReveal: { value: 0.0 },
                uExit: { value: 0.0 },
              },
              vertexShader: RIBBON_VERTEX_SHADER,
              fragmentShader: RIBBON_FRAGMENT_SHADER,
              side: THREE.DoubleSide,
              transparent: true,
              depthWrite: false,
              blending: THREE.AdditiveBlending,
            });

            const ribbonMesh = new THREE.Mesh(geometry, material);
            ribbonMesh.frustumCulled = false;
            ribbonMesh.renderOrder = 2;
            scene.add(ribbonMesh);

            const entry = {
              mesh: ribbonMesh,
              geometry,
              material,
              revealElapsed: 0,
              exitElapsed: 0,
              exitCompleted: false,
            };
            ribbonRef.current = entry;
            syncSectionClip(sectionPlaneRef.current);

            return () => {
              scene.remove(ribbonMesh);
              geometry.dispose();
              material.dispose();
                if (ribbonRef.current === entry) {
                  ribbonRef.current = null;
                }
              };
      }, [simulationResult, preset.tier, preset.ribbonCount, syncSectionClip]);

  // Update streamline brightness live without rebuilding geometry or re-running the solver.
  useEffect(() => {
    const activeRibbons = ribbonRef.current;
    if (activeRibbons) {
      activeRibbons.material.uniforms.uBrightness.value = trailBrightness;
    }
  }, [trailBrightness]);

  // Sync local clipping plane, shader clip uniforms, and cut guide wireframe live.
  useEffect(() => {
    syncSectionClip(sectionPlane);
  }, [sectionPlane, syncSectionClip]);

      return <div ref={containerRef} className="viewport-layer" />;
    }
