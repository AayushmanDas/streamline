import {
  AlertTriangle,
  ArrowLeftRight,
  Box,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  Rotate3d,
  Square,
  Upload,
  Wind,
  X,
} from 'lucide-react';
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type CSSProperties,
  type DragEvent,
} from 'react';
import { StartupSplash } from './components/StartupSplash';
import { Viewport3D, type SectionPlaneState } from './components/Viewport3D';
import {
  computeSolverParamsFromFlow,
  DEFAULT_FLOW_PARAMETERS,
  type FlowParameters,
  type WindDirection,
} from './engine/lbmSolver';
import { runSteadyStateSimulation, type SimulationResult } from './engine/simulationRunner';
import {
  createSampleWingMesh,
  loadStepBuffer,
  type NormalizedMeshData,
} from './engine/stepLoader';
import { detectGpuPreset, HIGH_FIDELITY_PRESET } from './utils/gpuTier';

const WIND_DIRECTIONS: readonly { value: WindDirection; label: string }[] = [
  { value: '+x', label: '+X' },
  { value: '-x', label: '-X' },
  { value: '+y', label: '+Y' },
  { value: '-y', label: '-Y' },
  { value: '+z', label: '+Z' },
  { value: '-z', label: '-Z' },
];

const SECTION_AXES: readonly SectionPlaneState['axis'][] = ['x', 'y', 'z'];

const DEFAULT_TRAIL_BRIGHTNESS = 1.0;

const DEFAULT_MODEL_ROTATION: [number, number, number] = [0, 0, 0];

const ROTATION_AXES: readonly {
  index: 0 | 1 | 2;
  label: string;
  toneClass: 'axis-x' | 'axis-y' | 'axis-z';
}[] = [
  { index: 0, label: 'X', toneClass: 'axis-x' },
  { index: 1, label: 'Y', toneClass: 'axis-y' },
  { index: 2, label: 'Z', toneClass: 'axis-z' },
];

const DEFAULT_SECTION_PLANE: SectionPlaneState = {
  enabled: false,
  axis: 'z',
  position: 0,
  flipped: false,
};

function normalizeAngleRad(rad: number): number {
  let wrapped = (((rad + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  if (Math.abs(wrapped + Math.PI) < 1e-6) wrapped = Math.PI;
  return Math.abs(wrapped) < 1e-6 ? 0 : wrapped;
}

function formatRotationDegrees(rad: number): string {
  const deg = Math.round((normalizeAngleRad(rad) * 180) / Math.PI);
  return `${Object.is(deg, -0) ? 0 : deg}°`;
}

function isStepFilename(name: string): boolean {
  return /\.(step|stp)$/i.test(name.trim());
}

function getSliderFillStyle(value: number, min: number, max: number): CSSProperties {
  const span = max - min;
  const pct = span > 0 ? Math.min(100, Math.max(0, ((value - min) / span) * 100)) : 0;
  return { '--slider-pct': `${pct.toFixed(2)}%` } as CSSProperties;
}

function StreamlineMark() {
  return (
    <svg
      className="brand-mark"
      width="16"
      height="16"
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M1.5 4.75H9.25C10.9 4.75 12 3.85 12 2.75C12 1.85 11.2 1.25 10.25 1.25"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinecap="round"
      />
      <path
        d="M1.5 8H12.5C13.75 8 14.5 7.2 14.5 6.2"
        stroke="#60a5fa"
        strokeWidth="1.45"
        strokeLinecap="round"
      />
      <path
        d="M1.5 11.25H10.5C12.05 11.25 13 12.1 13 13.15C13 14.05 12.2 14.75 11.25 14.75"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinecap="round"
      />
    </svg>
  );
}

export default function App() {
  const detectedPreset = useMemo(() => detectGpuPreset(), []);
  const [highFidelity, setHighFidelity] = useState<boolean>(false);
  const [isHighFidelityModalOpen, setIsHighFidelityModalOpen] = useState<boolean>(false);

  const preset = useMemo(
    () =>
      highFidelity
        ? { ...HIGH_FIDELITY_PRESET, rendererName: detectedPreset.rendererName }
        : detectedPreset,
    [highFidelity, detectedPreset]
  );

  const [mesh, setMesh] = useState<NormalizedMeshData | null>(null);
  const [modelName, setModelName] = useState<string | null>(null);
  const [modelRotation, setModelRotation] = useState<[number, number, number]>(
    DEFAULT_MODEL_ROTATION
  );
  const [isRotateMode, setIsRotateMode] = useState<boolean>(false);
  const [direction, setDirection] = useState<WindDirection>('+x');
  const [flowParams, setFlowParams] = useState<FlowParameters>(DEFAULT_FLOW_PARAMETERS);
  const [trailBrightness, setTrailBrightness] = useState<number>(DEFAULT_TRAIL_BRIGHTNESS);
  const [sectionPlane, setSectionPlane] = useState<SectionPlaneState>(DEFAULT_SECTION_PLANE);
  const [showCreaseLines, setShowCreaseLines] = useState<boolean>(false);
  const [isLeftDockCollapsed, setIsLeftDockCollapsed] = useState<boolean>(false);
  const [isRightDockCollapsed, setIsRightDockCollapsed] = useState<boolean>(false);
  const [showSplash, setShowSplash] = useState<boolean>(true);
  const [simulationResult, setSimulationResult] = useState<SimulationResult | null>(null);
  const [isExitingFlow, setIsExitingFlow] = useState<boolean>(false);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [isSolving, setIsSolving] = useState<boolean>(false);
  const [progress, setProgress] = useState<number>(0);
  const [isImporting, setIsImporting] = useState<boolean>(false);
  const [isDraggingFile, setIsDraggingFile] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const dragDepthRef = useRef<number>(0);
  const hadMeshRef = useRef<boolean>(false);

  const isFlowLocked = isSolving || simulationResult !== null;

  const charLengthVoxels = useMemo(
    () =>
      (Math.min(preset.gridDims[0], preset.gridDims[1], preset.gridDims[2]) * 0.35) /
      Math.max(1.0, flowParams.domainScale),
    [preset.gridDims, flowParams.domainScale]
  );

  const { effectiveRe } = useMemo(
    () => computeSolverParamsFromFlow(flowParams, charLengthVoxels),
    [flowParams, charLengthVoxels]
  );

  const autoRe = useMemo(
    () =>
      computeSolverParamsFromFlow({ ...flowParams, reynoldsOverride: null }, charLengthVoxels)
        .effectiveRe,
    [flowParams, charLengthVoxels]
  );

  useEffect(() => {
    if (isFlowLocked) {
      setIsRotateMode(false);
      setIsHighFidelityModalOpen(false);
    }
  }, [isFlowLocked]);

  useEffect(() => {
    if (showSplash || (!isHighFidelityModalOpen && !isRotateMode)) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      if (isHighFidelityModalOpen) {
        setIsHighFidelityModalOpen(false);
      } else if (isRotateMode) {
        setIsRotateMode(false);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showSplash, isHighFidelityModalOpen, isRotateMode]);

  const handleSplashComplete = useCallback(() => {
    setShowSplash(false);
  }, []);

  const cancelRunningSimulation = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      cancelRunningSimulation();
    };
  }, [cancelRunningSimulation]);

  // Bind Space key to Play/Pause streamlines when a solved result exists.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.code !== 'Space') return;
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)
      ) {
        return;
      }
      if (showSplash || !simulationResult || isSolving || isExitingFlow) return;
      event.preventDefault();
      setIsPlaying((prev) => !prev);
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showSplash, simulationResult, isSolving, isExitingFlow]);

  const applyLoadedMesh = useCallback((nextMesh: NormalizedMeshData, nextName: string) => {
    if (!hadMeshRef.current) {
      setIsLeftDockCollapsed(false);
      setIsRightDockCollapsed(false);
      hadMeshRef.current = true;
    }
    setMesh(nextMesh);
    setModelName(nextName);
    setModelRotation(DEFAULT_MODEL_ROTATION);
    setIsRotateMode(false);
    setSimulationResult(null);
    setIsPlaying(true);
  }, []);

  const handleLoadStepFile = useCallback(
    async (file: File) => {
      if (!isStepFilename(file.name)) {
        setErrorMessage('Unsupported file format. Select a .step or .stp CAD file.');
        return;
      }

      cancelRunningSimulation();
      setIsExitingFlow(false);
      setIsSolving(false);
      setProgress(0);
      setErrorMessage(null);
      setIsImporting(true);

      try {
        const buffer = await file.arrayBuffer();
        const loadedMesh = await loadStepBuffer(buffer);
        applyLoadedMesh(loadedMesh, file.name);
      } catch (err) {
        const message =
          err instanceof Error ? err.message : 'Failed to parse the .STEP / .STP file.';
        setErrorMessage(message);
      } finally {
        setIsImporting(false);
      }
    },
    [applyLoadedMesh, cancelRunningSimulation]
  );

  const handleLoadSampleWing = useCallback(() => {
    cancelRunningSimulation();
    setIsExitingFlow(false);
    setIsSolving(false);
    setProgress(0);
    setErrorMessage(null);
    applyLoadedMesh(createSampleWingMesh(), 'Sample Wing');
  }, [applyLoadedMesh, cancelRunningSimulation]);

  const handleDirectionChange = useCallback(
    (nextDir: WindDirection) => {
      if (isFlowLocked || isImporting) return;
      setDirection(nextDir);
      setSimulationResult(null);
      setErrorMessage(null);
    },
    [isFlowLocked, isImporting]
  );

  const handleStopAirflow = useCallback(() => {
    if (!simulationResult || isExitingFlow) return;
    setIsExitingFlow(true);
  }, [simulationResult, isExitingFlow]);

  const handleExitComplete = useCallback(() => {
    setIsExitingFlow(false);
    setSimulationResult(null);
    setIsPlaying(false);
    setProgress(0);
  }, []);

  const handleSnapRotation = useCallback(
    (axisIndex: 0 | 1 | 2, deltaDeg: -90 | 90) => {
      if (isFlowLocked || !mesh) return;
      const deltaRad = (deltaDeg * Math.PI) / 180;
      setModelRotation((prev) => {
        const next: [number, number, number] = [prev[0], prev[1], prev[2]];
        next[axisIndex] = normalizeAngleRad(next[axisIndex] + deltaRad);
        return next;
      });
    },
    [isFlowLocked, mesh]
  );

  const handleRunAirflow = useCallback(async () => {
    if (!mesh || isSolving || isImporting) return;

    cancelRunningSimulation();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsRotateMode(false);
    setIsExitingFlow(false);
    setErrorMessage(null);
    setSimulationResult(null);
    setProgress(0);
    setIsSolving(true);

    try {
      const result = await runSteadyStateSimulation(
        mesh,
        direction,
        preset,
        (fraction) => {
          setProgress(Math.max(0, Math.min(1, fraction)));
        },
        controller.signal,
        flowParams,
        modelRotation
      );

      if (!controller.signal.aborted) {
        setSimulationResult(result);
        setIsPlaying(true);
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        return;
      }
      const message =
        err instanceof Error ? err.message : 'Airflow solver failed to complete.';
      setErrorMessage(message);
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setIsSolving(false);
    }
  }, [mesh, isSolving, isImporting, cancelRunningSimulation, direction, preset, flowParams, modelRotation]);

  const handleFileInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (file) {
      void handleLoadStepFile(file);
    }
  };

  const handleDragEnter = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    dragDepthRef.current += 1;
    if (event.dataTransfer.types.includes('Files')) {
      setIsDraggingFile(true);
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDraggingFile(false);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    dragDepthRef.current = 0;
    setIsDraggingFile(false);

    const file = event.dataTransfer.files?.[0];
    if (file) {
      void handleLoadStepFile(file);
    }
  };

  const progressPercent = Math.round(progress * 100);
  const displaySectionPosition = Math.abs(sectionPlane.position) < 0.005 ? 0 : sectionPlane.position;

  return (
    <div
      className="app-shell"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <Viewport3D
        mesh={mesh}
        direction={direction}
        simulationResult={simulationResult}
        preset={preset}
        isPlaying={isPlaying}
        isExitingFlow={isExitingFlow}
        onExitComplete={handleExitComplete}
        flowParams={flowParams}
        trailBrightness={trailBrightness}
        sectionPlane={sectionPlane}
        showCreaseLines={showCreaseLines}
        modelRotation={modelRotation}
        isRotateMode={isRotateMode}
        onModelRotationChange={setModelRotation}
        isFlowLocked={isFlowLocked}
      />

      <input
        ref={fileInputRef}
        type="file"
        accept=".step,.stp"
        style={{ display: 'none' }}
        onChange={handleFileInputChange}
      />

      {/* Top-Center Floating Command Bar */}
      <div className="top-command-anchor">
        <header className="top-command-bar cad-panel">
          <div className="brand-group">
            <StreamlineMark />
            <h1 className="brand-title">Streamline</h1>
          </div>

          <div className="bar-separator" />

          <button
            type="button"
            className="cad-btn cad-btn-secondary"
            disabled={isImporting}
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} />
            <span>{isImporting ? 'Importing…' : 'Import .STEP / .STP'}</span>
          </button>

          <button
            type="button"
            className="cad-btn cad-btn-ghost"
            disabled={isImporting}
            onClick={handleLoadSampleWing}
          >
            Sample Wing
          </button>

          {mesh && modelName && (
            <>
              <div className="bar-separator" />
              <div className="model-badge" title={modelName}>
                <Box size={13} className="model-badge-icon" />
                <span className="model-badge-name">{modelName}</span>
              </div>
            </>
          )}

          <div className="bar-separator" />

          <button
            type="button"
            className={`cad-btn cad-btn-secondary cad-btn-rotate${isRotateMode ? ' active' : ''}`}
            disabled={!mesh || isFlowLocked}
            aria-label="Rotate model"
            aria-pressed={isRotateMode}
            title="Rotate Model (3D Gizmo)"
            onClick={() => {
              if (!mesh || isFlowLocked) return;
              setIsRotateMode((prev) => !prev);
            }}
          >
            <Rotate3d size={15} />
            <span>Rotate</span>
          </button>
        </header>
      </div>

      {/* Left Collapsible Inspector Dock ("Setup & Transform") */}
      <div
        className={`inspector-anchor inspector-left${
          !mesh ? ' dock-hidden' : isLeftDockCollapsed ? ' collapsed' : ''
        }`}
        aria-hidden={!mesh}
        inert={!mesh}
      >
        <aside
          className="inspector-dock cad-panel left-dock"
          aria-label="Setup and Transform"
          aria-hidden={!mesh || isLeftDockCollapsed}
        >
          <div className="inspector-header">
              <span className="inspector-title">Setup &amp; Transform</span>
              {isFlowLocked && <span className="lock-pill">Locked</span>}
            </div>

            <div className="inspector-body">
              <section className="inspector-section" aria-labelledby="section-flow-tunnel">
                <div className="section-header">
                  <h2 id="section-flow-tunnel" className="section-heading">
                    Flow &amp; Tunnel
                  </h2>
                  <button
                    type="button"
                    className="mini-action-btn"
                    disabled={isFlowLocked}
                    onClick={() => setFlowParams(DEFAULT_FLOW_PARAMETERS)}
                  >
                    Reset
                  </button>
                </div>

                <div className="control-block">
                  <div className="control-row">
                    <label htmlFor="flow-airspeed" className="control-label">
                      Airspeed
                    </label>
                    <span className="mono-readout">{flowParams.airspeed} m/s</span>
                  </div>
                  <input
                    id="flow-airspeed"
                    type="range"
                    className="cad-slider"
                    min={5}
                    max={100}
                    step={1}
                    disabled={isFlowLocked}
                    value={flowParams.airspeed}
                    style={getSliderFillStyle(flowParams.airspeed, 5, 100)}
                    onChange={(e) =>
                      setFlowParams((prev) => ({ ...prev, airspeed: Number(e.target.value) }))
                    }
                  />
                </div>

                <div className="control-block">
                  <div className="control-row">
                    <label htmlFor="flow-density" className="control-label">
                      Air Density ρ
                    </label>
                    <span className="mono-readout">{flowParams.density.toFixed(3)} kg/m³</span>
                  </div>
                  <input
                    id="flow-density"
                    type="range"
                    className="cad-slider"
                    min={0.2}
                    max={2.5}
                    step={0.025}
                    disabled={isFlowLocked}
                    value={flowParams.density}
                    style={getSliderFillStyle(flowParams.density, 0.2, 2.5)}
                    onChange={(e) =>
                      setFlowParams((prev) => ({ ...prev, density: Number(e.target.value) }))
                    }
                  />
                </div>

                <div className="control-block">
                  <div className="control-row">
                    <label htmlFor="flow-angle" className="control-label">
                      Inflow Angle
                    </label>
                    <span className="mono-readout">
                      {flowParams.angleDeg > 0 ? `+${flowParams.angleDeg}°` : `${flowParams.angleDeg}°`}
                    </span>
                  </div>
                  <input
                    id="flow-angle"
                    type="range"
                    className="cad-slider"
                    min={-25}
                    max={25}
                    step={1}
                    disabled={isFlowLocked}
                    value={flowParams.angleDeg}
                    style={getSliderFillStyle(flowParams.angleDeg, -25, 25)}
                    onChange={(e) =>
                      setFlowParams((prev) => ({ ...prev, angleDeg: Number(e.target.value) }))
                    }
                  />
                </div>

                <div className="control-block">
                  <div className="control-row">
                    <div className="control-label-pair">
                      <label htmlFor="flow-re-override" className="control-label">
                        Reynolds (Re)
                      </label>
                      <button
                        type="button"
                        className={`mini-pill-toggle${flowParams.reynoldsOverride != null ? ' active' : ''}`}
                        disabled={isFlowLocked}
                        aria-pressed={flowParams.reynoldsOverride != null}
                        onClick={() =>
                          setFlowParams((prev) => ({
                            ...prev,
                            reynoldsOverride:
                              prev.reynoldsOverride != null
                                ? null
                                : Math.min(50000, Math.max(500, Math.round(autoRe / 500) * 500)),
                          }))
                        }
                      >
                        {flowParams.reynoldsOverride != null ? 'Manual' : 'Auto'}
                      </button>
                    </div>
                    <span className="mono-readout">{effectiveRe.toLocaleString()}</span>
                  </div>
                  {flowParams.reynoldsOverride != null && (
                    <input
                      id="flow-re-override"
                      type="range"
                      className="cad-slider"
                      min={500}
                      max={50000}
                      step={500}
                      disabled={isFlowLocked}
                      value={flowParams.reynoldsOverride}
                      style={getSliderFillStyle(flowParams.reynoldsOverride, 500, 50000)}
                      onChange={(e) =>
                        setFlowParams((prev) => ({
                          ...prev,
                          reynoldsOverride: Number(e.target.value),
                        }))
                      }
                    />
                  )}
                </div>

                <div className="control-block">
                  <div className="control-row">
                    <div className="control-label-pair">
                      <label htmlFor="flow-domain-scale" className="control-label">
                        Tunnel Scale
                      </label>
                      <button
                        type="button"
                        className="mini-pill-toggle"
                        disabled={isFlowLocked}
                        onClick={() =>
                          setFlowParams((prev) => ({ ...prev, domainScale: 1.0 }))
                        }
                      >
                        Reset
                      </button>
                    </div>
                    <span className="mono-readout">{Math.round(flowParams.domainScale * 100)}%</span>
                  </div>
                  <input
                    id="flow-domain-scale"
                    type="range"
                    className="cad-slider"
                    min={1.0}
                    max={3.0}
                    step={0.1}
                    disabled={isFlowLocked}
                    value={flowParams.domainScale}
                    style={getSliderFillStyle(flowParams.domainScale, 1.0, 3.0)}
                    onChange={(e) =>
                      setFlowParams((prev) => ({ ...prev, domainScale: Number(e.target.value) }))
                    }
                  />
                </div>

                <div className="switch-row">
                  <div className="switch-label-stack">
                    <div className="control-label-pair">
                      <span id="high-fidelity-label" className="control-label">
                        High Fidelity
                      </span>
                      <span className={`hf-badge${highFidelity ? ' active' : ''}`}>
                        {highFidelity ? 'Active' : 'Hi-Fi'}
                      </span>
                    </div>
                    <span className="control-subtext">160×90×90 · 560 ribbons</span>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={highFidelity}
                    aria-labelledby="high-fidelity-label"
                    disabled={isFlowLocked}
                    className={`cad-switch cad-switch-amber${highFidelity ? ' checked' : ''}`}
                    onClick={() => {
                      if (isFlowLocked) return;
                      if (highFidelity) {
                        setHighFidelity(false);
                      } else {
                        setIsHighFidelityModalOpen(true);
                      }
                    }}
                  >
                    <span className="cad-switch-thumb" />
                  </button>
                </div>
              </section>

              <div className="section-divider" />

              <section className="inspector-section" aria-labelledby="section-transform-rotation">
                <div className="section-header">
                  <h2 id="section-transform-rotation" className="section-heading">
                    Transform / Rotation
                  </h2>
                  <button
                    type="button"
                    className="mini-action-btn"
                    disabled={!mesh || isFlowLocked}
                    onClick={() => setModelRotation(DEFAULT_MODEL_ROTATION)}
                  >
                    Reset
                  </button>
                </div>

                <div className="transform-rows">
                  {ROTATION_AXES.map(({ index, label, toneClass }) => (
                    <div key={label} className="transform-row">
                      <span className={`axis-badge ${toneClass}`}>{label}</span>
                      <span className="transform-value-well">
                        {formatRotationDegrees(modelRotation[index])}
                      </span>
                      <div className="transform-snap-group">
                        <button
                          type="button"
                          className="cad-seg-btn transform-snap-btn"
                          disabled={!mesh || isFlowLocked}
                          onClick={() => handleSnapRotation(index, -90)}
                        >
                          -90°
                        </button>
                        <button
                          type="button"
                          className="cad-seg-btn transform-snap-btn"
                          disabled={!mesh || isFlowLocked}
                          onClick={() => handleSnapRotation(index, 90)}
                        >
                          +90°
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            </div>
        </aside>

        <button
          type="button"
          className={`dock-collapse-tab dock-collapse-tab-left cad-panel${
            isLeftDockCollapsed ? ' collapsed' : ''
          }`}
          aria-label={
            isLeftDockCollapsed ? 'Expand Setup & Transform' : 'Collapse Setup & Transform'
          }
          title={
            isLeftDockCollapsed ? 'Expand Setup & Transform' : 'Collapse Setup & Transform'
          }
          onClick={() => {
            if (mesh) setIsLeftDockCollapsed((prev) => !prev);
          }}
        >
          {isLeftDockCollapsed ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
        </button>
      </div>

      {/* Right Collapsible Inspector Dock ("Viewport & Display") */}
      <div
        className={`inspector-anchor inspector-right${
          !mesh ? ' dock-hidden' : isRightDockCollapsed ? ' collapsed' : ''
        }`}
        aria-hidden={!mesh}
        inert={!mesh}
      >
        <aside
          className="inspector-dock cad-panel right-dock"
          aria-label="Viewport and Display"
          aria-hidden={!mesh || isRightDockCollapsed}
        >
          <div className="inspector-header">
              <span className="inspector-title">Viewport &amp; Display</span>
            </div>

            <div className="inspector-body">
              <section className="inspector-section" aria-labelledby="section-streamlines">
                <div className="section-header">
                  <h2 id="section-streamlines" className="section-heading">
                    Streamlines
                  </h2>
                  <button
                    type="button"
                    className="mini-action-btn"
                    onClick={() => setTrailBrightness(DEFAULT_TRAIL_BRIGHTNESS)}
                  >
                    Reset
                  </button>
                </div>

                <div className="control-block">
                  <div className="control-row">
                    <label htmlFor="trail-brightness" className="control-label">
                      Brightness
                    </label>
                    <span className="mono-readout">{Math.round(trailBrightness * 100)}%</span>
                  </div>
                  <input
                    id="trail-brightness"
                    type="range"
                    className="cad-slider"
                    min={0.2}
                    max={1.8}
                    step={0.01}
                    value={trailBrightness}
                    style={getSliderFillStyle(trailBrightness, 0.2, 1.8)}
                    onChange={(e) => setTrailBrightness(Number(e.target.value))}
                  />
                </div>
              </section>

              <div className="section-divider" />

              <section className="inspector-section" aria-labelledby="section-model-display">
                <div className="section-header">
                  <h2 id="section-model-display" className="section-heading">
                    Model
                  </h2>
                </div>

                <div className="switch-row">
                  <span id="crease-lines-label" className="control-label">
                    Crease Lines
                  </span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={showCreaseLines}
                    aria-labelledby="crease-lines-label"
                    className={`cad-switch${showCreaseLines ? ' checked' : ''}`}
                    onClick={() => setShowCreaseLines((prev) => !prev)}
                  >
                    <span className="cad-switch-thumb" />
                  </button>
                </div>
              </section>

              <div className="section-divider" />

              <section className="inspector-section" aria-labelledby="section-cut-controls">
                <div className="section-header">
                  <h2 id="section-cut-controls" className="section-heading">
                    Section Cut
                  </h2>
                  <button
                    type="button"
                    className="mini-action-btn"
                    onClick={() =>
                      setSectionPlane((prev) => ({
                        ...DEFAULT_SECTION_PLANE,
                        enabled: prev.enabled,
                      }))
                    }
                  >
                    Reset
                  </button>
                </div>

                <div className="switch-row">
                  <span id="section-enable-label" className="control-label">
                    Enable Slice
                  </span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={sectionPlane.enabled}
                    aria-labelledby="section-enable-label"
                    className={`cad-switch${sectionPlane.enabled ? ' checked' : ''}`}
                    onClick={() =>
                      setSectionPlane((prev) => ({ ...prev, enabled: !prev.enabled }))
                    }
                  >
                    <span className="cad-switch-thumb" />
                  </button>
                </div>

                <div className="control-row">
                  <span className="control-label">Axis</span>
                  <div className="section-axis-controls">
                    <div className="segmented-well" role="group" aria-label="Section axis">
                      {SECTION_AXES.map((axis) => (
                        <button
                          key={axis}
                          type="button"
                          className={`cad-seg-btn section-axis-btn${
                            sectionPlane.axis === axis ? ' active' : ''
                          }`}
                          aria-pressed={sectionPlane.axis === axis}
                          onClick={() => setSectionPlane((prev) => ({ ...prev, axis }))}
                        >
                          {axis.toUpperCase()}
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      className={`cad-btn cad-btn-secondary cad-btn-compact${
                        sectionPlane.flipped ? ' active' : ''
                      }`}
                      aria-pressed={sectionPlane.flipped}
                      title="Flip section side"
                      onClick={() =>
                        setSectionPlane((prev) => ({ ...prev, flipped: !prev.flipped }))
                      }
                    >
                      <ArrowLeftRight size={13} />
                      <span>Flip</span>
                    </button>
                  </div>
                </div>

                <div className="control-block">
                  <div className="control-row">
                    <label htmlFor="section-position" className="control-label">
                      Slice Position
                    </label>
                    <span className="mono-readout">
                      {displaySectionPosition > 0
                        ? `+${displaySectionPosition.toFixed(2)}`
                        : displaySectionPosition.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="section-position"
                    type="range"
                    className="cad-slider"
                    min={-1.25}
                    max={1.25}
                    step={0.01}
                    value={sectionPlane.position}
                    style={getSliderFillStyle(sectionPlane.position, -1.25, 1.25)}
                    onChange={(e) =>
                      setSectionPlane((prev) => ({ ...prev, position: Number(e.target.value) }))
                    }
                  />
                </div>
              </section>
          </div>
        </aside>

        <button
          type="button"
          className={`dock-collapse-tab dock-collapse-tab-right cad-panel${
            isRightDockCollapsed ? ' collapsed' : ''
          }`}
          aria-label={
            isRightDockCollapsed ? 'Expand Viewport & Display' : 'Collapse Viewport & Display'
          }
          title={
            isRightDockCollapsed ? 'Expand Viewport & Display' : 'Collapse Viewport & Display'
          }
          onClick={() => {
            if (mesh) setIsRightDockCollapsed((prev) => !prev);
          }}
        >
          {isRightDockCollapsed ? <ChevronLeft size={14} /> : <ChevronRight size={14} />}
        </button>
      </div>

      {/* Standalone Always-Visible Pressure (Cp) Scale Card */}
      <aside className="pressure-legend-card cad-panel" aria-label="Pressure scale legend">
        <div className="section-header">
          <h2 className="section-heading">Pressure (Cₚ) Scale</h2>
          <span className={`legend-status-tag${simulationResult ? ' live' : ''}`}>
            {simulationResult ? 'Active' : 'Idle'}
          </span>
        </div>
        <div className="legend-bar" />
        <div className="legend-labels">
          <span>Low</span>
          <span>Ambient</span>
          <span>High</span>
        </div>
      </aside>

      {/* Importing indicator */}
      {isImporting && (
        <div className="status-toast cad-panel" role="status">
          Parsing CAD geometry…
        </div>
      )}

      {/* Status / error banner */}
      {errorMessage && (
        <div className="status-toast cad-panel error" role="alert">
          <span>{errorMessage}</span>
          <button
            type="button"
            className="toast-dismiss-btn"
            aria-label="Dismiss error"
            onClick={() => setErrorMessage(null)}
          >
            <X size={13} />
          </button>
        </div>
      )}

      {/* Centered Empty State */}
      {!mesh && !isImporting && (
        <div className="empty-overlay">
          <div className="empty-card cad-panel">
            <div className="empty-icon">
              <Wind size={18} />
            </div>
            <p className="empty-title">Load CAD Geometry (.STEP / .STP)</p>
            <p className="empty-subtitle">
              Drop a 3D STEP assembly onto the canvas, import from disk, or open the sample wing
              to run steady-state aerodynamic flow streamlines.
            </p>
            <div className="empty-actions">
              <button
                type="button"
                className="cad-btn cad-btn-light"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={14} />
                <span>Import .STEP / .STP</span>
              </button>
              <button
                type="button"
                className="cad-btn cad-btn-secondary"
                onClick={handleLoadSampleWing}
              >
                Sample Wing
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Drag-and-drop highlight overlay */}
      {isDraggingFile && (
        <div className="drop-overlay">
          <span className="drop-overlay-text">Drop .STEP / .STP geometry to load</span>
        </div>
      )}

      {/* Bottom-Center Simulation Bar */}
      {mesh && (
        <div className="bottom-sim-anchor">
          <div className="bottom-sim-bar cad-panel">
            <div className="segmented-well dir-group" role="group" aria-label="Inflow direction">
              {WIND_DIRECTIONS.map((dir) => (
                <button
                  key={dir.value}
                  type="button"
                  className={`cad-seg-btn dir-btn${direction === dir.value ? ' active' : ''}`}
                  disabled={isFlowLocked || isImporting}
                  onClick={() => handleDirectionChange(dir.value)}
                >
                  {dir.label}
                </button>
              ))}
            </div>

            <div className="bar-separator" />

            {!isSolving ? (
              simulationResult ? (
                <button
                  type="button"
                  className="cad-btn cad-btn-danger"
                  disabled={isImporting || isExitingFlow}
                  onClick={handleStopAirflow}
                >
                  <Square size={14} />
                  <span>Stop Airflow</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="cad-btn cad-btn-emerald"
                  disabled={isImporting}
                  onClick={() => void handleRunAirflow()}
                >
                  <Wind size={14} />
                  <span>Start Airflow</span>
                </button>
              )
            ) : (
              <div className="progress-group">
                <div
                  className="progress-track"
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={progressPercent}
                >
                  <div
                    className="progress-fill"
                    style={{ width: `${progressPercent}%` }}
                  />
                </div>
                <span className="mono-readout progress-pct">{progressPercent}%</span>
                <button
                  type="button"
                  className="cad-btn cad-btn-danger"
                  onClick={cancelRunningSimulation}
                >
                  <X size={14} />
                  <span>Cancel</span>
                </button>
              </div>
            )}

            <button
              type="button"
              className={`cad-btn ${!isPlaying && simulationResult && !isSolving ? 'cad-btn-emerald' : 'cad-btn-secondary'}`}
              disabled={!simulationResult || isSolving || isExitingFlow}
              aria-label={isPlaying ? 'Pause streamlines' : 'Resume streamlines'}
              title="Pause / Resume (Space)"
              onClick={() => setIsPlaying((prev) => !prev)}
            >
              {isPlaying ? <Pause size={14} /> : <Play size={14} />}
              <span>{isPlaying ? 'Pause' : 'Resume'}</span>
            </button>
          </div>
        </div>
      )}

      {/* High Fidelity resource warning confirmation modal */}
      {isHighFidelityModalOpen && (
        <div
          className="modal-backdrop"
          onClick={(event) => {
            if (event.target === event.currentTarget) {
              setIsHighFidelityModalOpen(false);
            }
          }}
        >
          <div
            className="confirm-modal cad-panel"
            role="dialog"
            aria-modal="true"
            aria-labelledby="hf-modal-title"
          >
            <div className="confirm-modal-header">
              <div className="confirm-modal-icon">
                <AlertTriangle size={17} />
              </div>
              <h2 id="hf-modal-title" className="confirm-modal-title">
                High Fidelity Override
              </h2>
            </div>
            <p className="confirm-modal-body">
              High Fidelity overrides your auto-detected GPU preset (160×90×90 grid, 560 streamline
              ribbons) and will use a significant amount of system resources.
            </p>
            <p className="confirm-modal-quote">
              &ldquo;Are you sure whatever you&apos;re doing is worth it?&rdquo;
            </p>
            <div className="confirm-modal-actions">
              <button
                type="button"
                className="cad-btn cad-btn-secondary"
                onClick={() => setIsHighFidelityModalOpen(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="cad-btn cad-btn-warning"
                onClick={() => {
                  setHighFidelity(true);
                  setIsHighFidelityModalOpen(false);
                }}
              >
                Proceed
              </button>
            </div>
          </div>
        </div>
      )}

      {showSplash && <StartupSplash onComplete={handleSplashComplete} />}
    </div>
  );
}
