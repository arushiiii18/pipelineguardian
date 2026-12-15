import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes, Navigate } from "react-router-dom";
import { MotionConfig } from "motion/react";
import { BootProvider } from "./context/BootContext";
import { AuthProvider } from "./context/AuthContext";
import { PipelineProvider } from "./context/PipelineContext";
import { Layout } from "./components/Layout";
import { ProtectedRoute } from "./components/ProtectedRoute";
import { PipelineTraceBar } from "./components/PipelineBackground";
import { HomePage } from "./pages/HomePage";

const ProductPage = lazy(() =>
  import("./pages/ProductPage").then((m) => ({ default: m.ProductPage }))
);
const HowItWorksPage = lazy(() =>
  import("./pages/HowItWorksPage").then((m) => ({ default: m.HowItWorksPage }))
);
const ResearchPage = lazy(() =>
  import("./pages/ResearchPage").then((m) => ({ default: m.ResearchPage }))
);
const EvaluationPage = lazy(() =>
  import("./pages/EvaluationPage").then((m) => ({ default: m.EvaluationPage }))
);
const ArchitecturePage = lazy(() =>
  import("./pages/ArchitecturePage").then((m) => ({ default: m.ArchitecturePage }))
);
const FindingsPage = lazy(() =>
  import("./pages/FindingsPage").then((m) => ({ default: m.FindingsPage }))
);
const DocsPage = lazy(() =>
  import("./pages/DocsPage").then((m) => ({ default: m.DocsPage }))
);
const AboutPage = lazy(() =>
  import("./pages/AboutPage").then((m) => ({ default: m.AboutPage }))
);
const AuditPage = lazy(() =>
  import("./pages/AuditPage").then((m) => ({ default: m.AuditPage }))
);
const AuthPage = lazy(() =>
  import("./pages/AuthPage").then((m) => ({ default: m.AuthPage }))
);

const ROUTE_FALLBACK_STEPS = [
  { id: "parse", label: "PARSE" },
  { id: "inspect", label: "INSPECT" },
  { id: "evidence", label: "EVIDENCE" },
] as const;

function RouteFallback() {
  return (
    <div
      className="container"
      style={{
        minHeight: "42vh",
        display: "grid",
        placeItems: "center",
        paddingBlock: "4rem",
      }}
    >
      <PipelineTraceBar
        steps={ROUTE_FALLBACK_STEPS}
        activeStepId="inspect"
        completedStepIds={["parse"]}
        compact
      />
    </div>
  );
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <BootProvider>
          <AuthProvider>
            <PipelineProvider>
              <Suspense fallback={<RouteFallback />}>
                <Routes>
                  <Route element={<Layout />}>
                    <Route path="/" element={<HomePage />} />
                    <Route path="/product" element={<ProductPage />} />
                    <Route path="/how-it-works" element={<HowItWorksPage />} />
                    <Route path="/research" element={<ResearchPage />} />
                    <Route path="/evaluation" element={<EvaluationPage />} />
                    <Route path="/architecture" element={<ArchitecturePage />} />
                    <Route path="/findings" element={<FindingsPage />} />
                    <Route path="/docs" element={<DocsPage />} />
                    <Route path="/about" element={<AboutPage />} />
                    <Route path="/auth" element={<AuthPage />} />
                    <Route
                      path="/audit"
                      element={
                        <ProtectedRoute>
                          <AuditPage />
                        </ProtectedRoute>
                      }
                    />
                    <Route path="*" element={<Navigate to="/" replace />} />
                  </Route>
                </Routes>
              </Suspense>
            </PipelineProvider>
          </AuthProvider>
        </BootProvider>
      </BrowserRouter>
    </MotionConfig>
  );
}

export default App;
