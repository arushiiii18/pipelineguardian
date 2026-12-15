import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { useLocation } from "react-router-dom";

export type PipelineVariant =
  | "home"
  | "product"
  | "how-it-works"
  | "research"
  | "evaluation"
  | "architecture"
  | "findings"
  | "docs"
  | "about"
  | "audit";

export type PipelineIntensity = "subtle" | "low" | "medium" | "high";

interface PipelineContextValue {
  variant: PipelineVariant;
  intensity: PipelineIntensity;
  activeStage: string | null;
  scrollProgress: number;
  setActiveStageOverride: (stage: string | null) => void;
}

const ROUTE_VARIANTS: Record<string, { variant: PipelineVariant; intensity: PipelineIntensity; defaultStage: string }> = {
  "/": { variant: "home", intensity: "medium", defaultStage: "code" },
  "/product": { variant: "product", intensity: "low", defaultStage: "source" },
  "/how-it-works": { variant: "how-it-works", intensity: "low", defaultStage: "parse" },
  "/research": { variant: "research", intensity: "low", defaultStage: "context" },
  "/evaluation": { variant: "evaluation", intensity: "low", defaultStage: "metric" },
  "/architecture": { variant: "architecture", intensity: "medium", defaultStage: "inspection" },
  "/findings": { variant: "findings", intensity: "low", defaultStage: "evidence" },
  "/docs": { variant: "docs", intensity: "subtle", defaultStage: "parse" },
  "/about": { variant: "about", intensity: "low", defaultStage: "pipelineguardian" },
  "/audit": { variant: "audit", intensity: "low", defaultStage: "upload" },
  "/auth": { variant: "audit", intensity: "subtle", defaultStage: "parse" },
};

const PipelineContext = createContext<PipelineContextValue | null>(null);

export function PipelineProvider({ children }: { children: ReactNode }) {
  const { pathname } = useLocation();
  const routeMeta = ROUTE_VARIANTS[pathname] ?? ROUTE_VARIANTS["/"];

  const [scrollStage, setScrollStage] = useState<string | null>(null);
  const [overrideStage, setOverrideStage] = useState<string | null>(null);
  const [scrollProgress, setScrollProgress] = useState(0);

  // Reset stage override and scroll stage when navigating between routes
  useEffect(() => {
    setOverrideStage(null);
    setScrollStage(routeMeta.defaultStage);
    setScrollProgress(0);
  }, [pathname, routeMeta.defaultStage]);

  // Subtle passive scroll progress tracking
  useEffect(() => {
    let raf = 0;
    const updateScroll = () => {
      raf = 0;
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      if (docHeight <= 0) {
        setScrollProgress(0);
        return;
      }
      setScrollProgress(Math.min(1, Math.max(0, window.scrollY / docHeight)));
    };
    const onScroll = () => {
      if (!raf) raf = window.requestAnimationFrame(updateScroll);
    };
    updateScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      if (raf) window.cancelAnimationFrame(raf);
    };
  }, [pathname]);

  // Observe any [data-pipeline-stage] sections so scrolling activates matching schematic nodes
  useEffect(() => {
    let observer: IntersectionObserver | null = null;
    const timer = window.setTimeout(() => {
      const elements = Array.from(document.querySelectorAll<HTMLElement>("[data-pipeline-stage]"));
      if (elements.length === 0 || typeof IntersectionObserver === "undefined") return;

      observer = new IntersectionObserver(
        (entries) => {
          const visible = entries
            .filter((e) => e.isIntersecting)
            .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
          if (visible[0]) {
            const stage = visible[0].target.getAttribute("data-pipeline-stage");
            if (stage) setScrollStage(stage);
          }
        },
        {
          rootMargin: "-20% 0px -45% 0px",
          threshold: [0.1, 0.35, 0.6],
        }
      );

      for (const el of elements) observer.observe(el);
    }, 180);

    return () => {
      window.clearTimeout(timer);
      observer?.disconnect();
    };
  }, [pathname]);

  const setActiveStageOverride = useCallback((stage: string | null) => {
    setOverrideStage(stage);
  }, []);

  const value = useMemo<PipelineContextValue>(
    () => ({
      variant: routeMeta.variant,
      intensity: routeMeta.intensity,
      activeStage: overrideStage ?? scrollStage ?? routeMeta.defaultStage,
      scrollProgress,
      setActiveStageOverride,
    }),
    [routeMeta.variant, routeMeta.intensity, routeMeta.defaultStage, overrideStage, scrollStage, scrollProgress, setActiveStageOverride]
  );

  return <PipelineContext.Provider value={value}>{children}</PipelineContext.Provider>;
}

export function usePipeline() {
  const ctx = useContext(PipelineContext);
  if (!ctx) {
    throw new Error("usePipeline must be used inside PipelineProvider");
  }
  return ctx;
}
