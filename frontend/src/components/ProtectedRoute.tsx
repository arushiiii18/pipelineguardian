import { type ReactNode } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { PipelineTraceBar } from "./PipelineBackground";

const AUTH_CHECK_STEPS = [
  { id: "parse", label: "SESSION" },
  { id: "inspect", label: "VERIFY" },
  { id: "evidence", label: "AUDIT" },
] as const;

export function ProtectedRoute({ children }: { children: ReactNode }) {
  const { user, token, authLoading } = useAuth();
  const location = useLocation();

  if (authLoading) {
    return (
      <div
        className="container"
        style={{
          minHeight: "48vh",
          display: "grid",
          placeItems: "center",
          paddingBlock: "4rem",
        }}
      >
        <PipelineTraceBar
          steps={AUTH_CHECK_STEPS}
          activeStepId="inspect"
          completedStepIds={["parse"]}
          compact
        />
      </div>
    );
  }

  if (!user || !token) {
    const next = `${location.pathname}${location.search}`;
    return <Navigate to={`/auth?next=${encodeURIComponent(next)}`} replace />;
  }

  return <>{children}</>;
}
