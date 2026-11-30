import { useCallback, useEffect, useRef, useState, type AnimationEvent } from 'react';

const SPLASH_INIT_SETTLE_MS = 120;
const SPLASH_INIT_FAILSAFE_MS = 1200;
const SPLASH_TOTAL_DURATION_MS = 1650;
const SPLASH_SKIP_DURATION_MS = 180;
const SPLASH_REDUCED_DURATION_MS = 230;

type SplashMode = 'playing' | 'skipping' | 'reduced';

export interface StartupSplashProps {
  onComplete: () => void;
}

function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export function StartupSplash({ onComplete }: StartupSplashProps) {
  const [mode, setMode] = useState<SplashMode>(() =>
    prefersReducedMotion() ? 'reduced' : 'playing'
  );
  const [isAnimating, setIsAnimating] = useState(false);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  const hasCompletedRef = useRef(false);

  const finish = useCallback(() => {
    if (hasCompletedRef.current) return;
    hasCompletedRef.current = true;
    onCompleteRef.current();
  }, []);

  const triggerSkip = useCallback(() => {
    if (hasCompletedRef.current) return;
    setMode((prev) => (prev === 'skipping' ? prev : 'skipping'));
  }, []);

  // Wait 2 frames + brief settle window so Three.js WebGL2 init and PMREM bake
  // complete before the CSS/SVG timeline begins animating.
  useEffect(() => {
    if (mode !== 'playing' || isAnimating || hasCompletedRef.current) return;

    let raf1 = 0;
    let raf2 = 0;
    let settleTimer = 0;
    let cancelled = false;

    const failsafeTimer = window.setTimeout(() => {
      if (!cancelled) {
        setIsAnimating(true);
      }
    }, SPLASH_INIT_FAILSAFE_MS);

    raf1 = window.requestAnimationFrame(() => {
      if (cancelled) return;
      raf2 = window.requestAnimationFrame(() => {
        if (cancelled) return;
        settleTimer = window.setTimeout(() => {
          if (!cancelled) {
            window.clearTimeout(failsafeTimer);
            setIsAnimating(true);
          }
        }, SPLASH_INIT_SETTLE_MS);
      });
    });

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(raf1);
      window.cancelAnimationFrame(raf2);
      window.clearTimeout(settleTimer);
      window.clearTimeout(failsafeTimer);
    };
  }, [mode, isAnimating]);

  useEffect(() => {
    if (hasCompletedRef.current) return;
    if (mode === 'playing' && !isAnimating) return;

    const fallbackDelayMs =
      mode === 'skipping'
        ? SPLASH_SKIP_DURATION_MS + 20
        : mode === 'reduced'
          ? SPLASH_REDUCED_DURATION_MS
          : SPLASH_TOTAL_DURATION_MS + 60;

    const timerId = window.setTimeout(() => {
      finish();
    }, fallbackDelayMs);

    return () => {
      window.clearTimeout(timerId);
    };
  }, [mode, isAnimating, finish]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' || event.code === 'Space' || event.key === ' ') {
        event.preventDefault();
        event.stopPropagation();
        triggerSkip();
      }
    };

    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [triggerSkip]);

  const handleRootAnimationEnd = (event: AnimationEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget) return;
    if (
      event.animationName === 'splash-fast-fade' ||
      event.animationName === 'splash-reduced-fade'
    ) {
      finish();
    }
  };

  const handleBackdropAnimationEnd = (event: AnimationEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget) return;
    if (mode === 'playing' && event.animationName === 'splash-backdrop-fade') {
      finish();
    }
  };

  const rootClassName = [
    'startup-splash',
    isAnimating ? 'is-animating' : '',
    mode === 'skipping' ? 'startup-splash--skipping' : '',
    mode === 'reduced' ? 'startup-splash--reduced' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div
      className={rootClassName}
      role="status"
      aria-label="Streamline v1.1.0 startup splash. Click or press Escape or Space to skip."
      onClick={triggerSkip}
      onAnimationEnd={handleRootAnimationEnd}
    >
      {/* Solid #09090b backdrop fading smoothly via GPU opacity */}
      <div
        className="startup-splash-backdrop"
        aria-hidden="true"
        onAnimationEnd={handleBackdropAnimationEnd}
      />

      {/* Subtle studio aura behind the mark */}
      <div className="startup-splash-aura" aria-hidden="true" />

      {/* Center droplet ignition + expanding shockwave ripple rings */}
      <div className="startup-splash-ripples" aria-hidden="true">
        <div className="splash-droplet-core" />
        <div className="splash-ripple-primary" />
        <div className="splash-ripple-secondary" />
      </div>

      {/* Centered Streamline emblem, wordmark, and version tag */}
      <div className="splash-lockup" aria-hidden="true">
        <div className="splash-emblem-wrap">
          <svg
            className="splash-emblem-svg"
            width="88"
            height="88"
            viewBox="0 0 16 16"
            fill="none"
          >
            <defs>
              <linearGradient
                id="splash-stroke-silver"
                x1="1"
                y1="1"
                x2="14.5"
                y2="15"
                gradientUnits="userSpaceOnUse"
              >
                <stop offset="0%" stopColor="#d4d4d8" />
                <stop offset="55%" stopColor="#f4f4f5" />
                <stop offset="100%" stopColor="#ffffff" />
              </linearGradient>

              <linearGradient
                id="splash-stroke-flow"
                x1="1.5"
                y1="8"
                x2="14.5"
                y2="6.2"
                gradientUnits="userSpaceOnUse"
              >
                <stop offset="0%" stopColor="#3b82f6" />
                <stop offset="65%" stopColor="#60a5fa" />
                <stop offset="100%" stopColor="#7dd3fc" />
              </linearGradient>

              <linearGradient
                id="splash-stroke-specular"
                x1="1.5"
                y1="2"
                x2="14.5"
                y2="14"
                gradientUnits="userSpaceOnUse"
              >
                <stop offset="0%" stopColor="#38bdf8" />
                <stop offset="55%" stopColor="#bae6fd" />
                <stop offset="100%" stopColor="#ffffff" />
              </linearGradient>
            </defs>

            {/* Primary Streamline strokes matching StreamlineMark geometry */}
            <path
              className="splash-stroke splash-stroke-1"
              d="M1.5 4.75H9.25C10.9 4.75 12 3.85 12 2.75C12 1.85 11.2 1.25 10.25 1.25"
              pathLength={1}
              stroke="url(#splash-stroke-silver)"
              strokeWidth="1.22"
              strokeLinecap="round"
            />
            <path
              className="splash-stroke splash-stroke-2"
              d="M1.5 8H12.5C13.75 8 14.5 7.2 14.5 6.2"
              pathLength={1}
              stroke="url(#splash-stroke-flow)"
              strokeWidth="1.32"
              strokeLinecap="round"
            />
            <path
              className="splash-stroke splash-stroke-3"
              d="M1.5 11.25H10.5C12.05 11.25 13 12.1 13 13.15C13 14.05 12.2 14.75 11.25 14.75"
              pathLength={1}
              stroke="url(#splash-stroke-silver)"
              strokeWidth="1.22"
              strokeLinecap="round"
            />

            {/* Cyan-to-white specular sweep tracing each drawn streamline */}
            <path
              className="splash-sweep splash-sweep-1"
              d="M1.5 4.75H9.25C10.9 4.75 12 3.85 12 2.75C12 1.85 11.2 1.25 10.25 1.25"
              pathLength={1}
              stroke="url(#splash-stroke-specular)"
              strokeWidth="1.3"
              strokeLinecap="round"
            />
            <path
              className="splash-sweep splash-sweep-2"
              d="M1.5 8H12.5C13.75 8 14.5 7.2 14.5 6.2"
              pathLength={1}
              stroke="url(#splash-stroke-specular)"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
            <path
              className="splash-sweep splash-sweep-3"
              d="M1.5 11.25H10.5C12.05 11.25 13 12.1 13 13.15C13 14.05 12.2 14.75 11.25 14.75"
              pathLength={1}
              stroke="url(#splash-stroke-specular)"
              strokeWidth="1.3"
              strokeLinecap="round"
            />
          </svg>
        </div>

        <div className="splash-wordmark-group">
          <div className="splash-wordmark">STREAMLINE</div>
          <div className="splash-version">v1.1.0</div>
        </div>
      </div>
    </div>
  );
}
