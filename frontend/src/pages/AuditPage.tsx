import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { motion, useReducedMotion } from "motion/react";
import {
  AlertCircle,
  AlertTriangle,
  FileCode,
  FileSpreadsheet,
  LogOut,
  Play,
  RefreshCw,
  Server,
  Upload,
} from "lucide-react";
import {
  AuditRequestError,
  checkApiCapabilities,
  checkApiHealth,
  extractNotebookCode,
  runSimulatedPreviewAudit,
  submitLiveAudit,
} from "../api/auditClient";
import { CodeBlock } from "../components/CodeBlock";
import { FindingViewer } from "../components/FindingViewer";
import { PipelineTraceBar } from "../components/PipelineBackground";
import { useAuth } from "../context/AuthContext";
import { usePipeline } from "../context/PipelineContext";
import { COMMON_EVALUATION_ROWS } from "../data/evaluation";
import { REPO_FIXTURES } from "../data/fixtures";
import type { ApiCapabilities, AuditReport, AuditStatus } from "../types/audit";

type AuditArchitectureId =
  | "production"
  | "rule_only"
  | "llm_only"
  | "llm_with_context"
  | "hybrid";

interface AuditArchitectureOption {
  id: AuditArchitectureId;
  label: string;
  requiresLlm: boolean;
  summary: string;
}

const AUDIT_ARCHITECTURES: AuditArchitectureOption[] = [
  {
    id: "production",
    label: "Production (agent.py)",
    requiresLlm: false,
    summary: "Deterministic AST checks + optional CSV schema gate + conditional validation review.",
  },
  {
    id: "rule_only",
    label: "Rule Only",
    requiresLlm: false,
    summary: "All deterministic detectors (leakage, reproducibility, overlap, multitest) — zero LLM.",
  },
  {
    id: "llm_only",
    label: "LLM Only",
    requiresLlm: true,
    summary: "Zero-shot raw source audit via qwen/qwen3.8-27b (requires GROQ_API_KEY).",
  },
  {
    id: "llm_with_context",
    label: "LLM with Context",
    requiresLlm: true,
    summary: "Raw source paired with fact-only AST NotebookContext (requires GROQ_API_KEY).",
  },
  {
    id: "hybrid",
    label: "Hybrid",
    requiresLlm: true,
    summary: "Deterministic PRE/REPRO + escalated OVERLAP/MULTI_TEST LLM review (requires GROQ_API_KEY).",
  },
];

const AUDIT_PIPELINE_STEPS = [
  { id: "upload", label: "UPLOAD" },
  { id: "parse", label: "PARSE" },
  { id: "inspect", label: "INSPECT" },
  { id: "rule", label: "RULE" },
  { id: "evidence", label: "EVIDENCE" },
  { id: "finding", label: "FINDING" },
] as const;

function mapAuditStatusToTrace(status: AuditStatus): {
  activeStepId: string;
  completedStepIds: string[];
  failedStepId: string | null;
  globalStage: string;
} {
  switch (status) {
    case "empty":
      return { activeStepId: "upload", completedStepIds: [], failedStepId: null, globalStage: "upload" };
    case "file_selected":
      return { activeStepId: "parse", completedStepIds: ["upload"], failedStepId: null, globalStage: "upload" };
    case "uploading":
      return { activeStepId: "upload", completedStepIds: [], failedStepId: null, globalStage: "upload" };
    case "parsing":
      return { activeStepId: "parse", completedStepIds: ["upload"], failedStepId: null, globalStage: "parse" };
    case "auditing":
      return { activeStepId: "rule", completedStepIds: ["upload", "parse", "inspect"], failedStepId: null, globalStage: "rule" };
    case "findings_available":
      return {
        activeStepId: "finding",
        completedStepIds: ["upload", "parse", "inspect", "rule", "evidence"],
        failedStepId: null,
        globalStage: "finding",
      };
    case "no_findings":
    case "partial_no_findings":
      return {
        activeStepId: "evidence",
        completedStepIds: ["upload", "parse", "inspect", "rule"],
        failedStepId: null,
        globalStage: "evidence",
      };
    case "dependency_unavailable":
    case "error":
      return { activeStepId: "rule", completedStepIds: ["upload", "parse"], failedStepId: "rule", globalStage: "rule" };
  }
}

export function AuditPage() {
  const { user, token, apiUrl, setApiUrl, signOut, invalidateSession } = useAuth();
  const navigate = useNavigate();
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);
  const [capabilities, setCapabilities] = useState<ApiCapabilities | null>(null);
  const [executionMode, setExecutionMode] = useState<"live" | "preview">("live");
  const [selectedArch, setSelectedArch] = useState<AuditArchitectureId>("production");

  const [sourceFile, setSourceFile] = useState<File | null>(null);
  const [sourcePreviewText, setSourcePreviewText] = useState<string | null>(null);
  const [dataFile, setDataFile] = useState<File | null>(null);
  const [targetCol, setTargetCol] = useState("");
  const [status, setStatus] = useState<AuditStatus>("empty");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [report, setReport] = useState<AuditReport | null>(null);
  const [reportArchLabel, setReportArchLabel] = useState<string>("Production (agent.py)");
  const [dragOverSource, setDragOverSource] = useState(false);
  const [dragOverData, setDragOverData] = useState(false);

  const { setActiveStageOverride } = usePipeline();
  const prefersReduced = useReducedMotion();
  const traceState = mapAuditStatusToTrace(status);

  const activeArchMeta =
    AUDIT_ARCHITECTURES.find((a) => a.id === selectedArch) ?? AUDIT_ARCHITECTURES[0];
  const harnessBenchmarkRow = COMMON_EVALUATION_ROWS.find((r) => r.id === selectedArch);

  useEffect(() => {
    setActiveStageOverride(traceState.globalStage);
  }, [traceState.globalStage, setActiveStageOverride]);

  const sourceInputRef = useRef<HTMLInputElement>(null);
  const dataInputRef = useRef<HTMLInputElement>(null);

  const refreshHealth = async (url = apiUrl) => {
    setBackendHealthy(null);
    const [ok, caps] = await Promise.all([checkApiHealth(url), checkApiCapabilities(url)]);
    setBackendHealthy(ok);
    setCapabilities(caps);
    return ok;
  };

  useEffect(() => {
    let active = true;
    Promise.all([checkApiHealth(apiUrl), checkApiCapabilities(apiUrl)]).then(([ok, caps]) => {
      if (!active) return;
      setBackendHealthy(ok);
      setCapabilities(caps);
      if (!ok) {
        setExecutionMode("preview");
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const handleSourceFile = async (file: File) => {
    setSourceFile(file);
    setReport(null);
    setErrorMessage(null);
    setStatus("file_selected");
    const raw = await file.text();
    const lowerName = file.name.toLowerCase();
    if (lowerName.endsWith(".ipynb")) {
      setSourcePreviewText(extractNotebookCode(raw));
    } else if (lowerName.endsWith(".py")) {
      setSourcePreviewText(raw);
    } else {
      setSourcePreviewText(null);
    }
  };

  const handleResetSource = () => {
    setSourceFile(null);
    setSourcePreviewText(null);
    setReport(null);
    setErrorMessage(null);
    setStatus("empty");
    if (sourceInputRef.current) {
      sourceInputRef.current.value = "";
    }
  };

  const handleLoadFixture = (fixtureId: string) => {
    const fixture = REPO_FIXTURES.find((f) => f.id === fixtureId);
    if (!fixture) return;

    const pyFile = new File([fixture.code], fixture.filename, { type: "text/x-python" });
    setSourceFile(pyFile);
    setSourcePreviewText(fixture.code);

    if (fixture.pairedCsvContent && fixture.pairedCsvFilename) {
      const csvFile = new File([fixture.pairedCsvContent], fixture.pairedCsvFilename, {
        type: "text/csv",
      });
      setDataFile(csvFile);
      setTargetCol(fixture.pairedTargetCol ?? "");
    } else {
      setDataFile(null);
      setTargetCol("");
    }

    setReport(null);
    setErrorMessage(null);
    setStatus("file_selected");
  };

  const handleRunAudit = async () => {
    if (!sourceFile) {
      setErrorMessage("Select a .ipynb or .py file, or load a fixture first.");
      setStatus("error");
      return;
    }

    setErrorMessage(null);
    setReport(null);

    try {
      if (executionMode === "preview") {
        if (activeArchMeta.requiresLlm) {
          setErrorMessage(
            `Architecture '${selectedArch}' requires Live FastAPI backend with GROQ_API_KEY configured — Offline Preview only runs deterministic rule checks.`
          );
          setStatus("dependency_unavailable");
          return;
        }
        setStatus("parsing");
        const rawText = await sourceFile.text();
        setStatus("auditing");
        await new Promise((r) => window.setTimeout(r, 120));
        const previewReport = runSimulatedPreviewAudit({
          filename: sourceFile.name,
          sourceText: rawText,
          hasCsv: Boolean(dataFile),
          targetCol,
          condition: selectedArch === "rule_only" ? "rule_only" : "production",
        });
        setReport(previewReport);
        setReportArchLabel(`${activeArchMeta.label} · Offline Preview`);
        if (previewReport.issues.length > 0) {
          setStatus("findings_available");
        } else if (previewReport.tools_skipped.length > 0) {
          setStatus("partial_no_findings");
        } else {
          setStatus("no_findings");
        }
      } else {
        setStatus("uploading");
        await new Promise((r) => window.setTimeout(r, 90));
        setStatus("parsing");
        await new Promise((r) => window.setTimeout(r, 90));
        setStatus("auditing");
        const liveReport = await submitLiveAudit({
          baseUrl: apiUrl,
          sourceFile,
          dataFile,
          targetCol,
          condition: selectedArch,
          token,
        });
        setReport(liveReport);
        setReportArchLabel(`${activeArchMeta.label} · Live POST /audit`);
        if (liveReport.issues.length > 0) {
          setStatus("findings_available");
        } else if (liveReport.tools_skipped.length > 0) {
          setStatus("partial_no_findings");
        } else {
          setStatus("no_findings");
        }
      }
    } catch (err) {
      if (err instanceof AuditRequestError && (err.statusCode === 401 || err.statusCode === 403)) {
        invalidateSession();
        navigate("/auth?next=/audit", { replace: true });
        return;
      }
      if (err instanceof AuditRequestError && err.statusCode === 503) {
        setErrorMessage(err.message);
        setStatus("dependency_unavailable");
        return;
      }
      const msg = err instanceof Error ? err.message : "Unknown error running audit";
      setErrorMessage(msg);
      setStatus("error");
    }
  };

  const isBusy = status === "uploading" || status === "parsing" || status === "auditing";
  const llmMissingForSelected =
    activeArchMeta.requiresLlm &&
    ((executionMode === "live" && capabilities?.llm_configured === false) ||
      executionMode === "preview");

  return (
    <div style={{ paddingBottom: "clamp(3.75rem, 6vh, 5rem)" }}>
      {/* Centered Editorial Headline */}
      <motion.header
        className="eval-container audit-hero"
        initial={prefersReduced ? false : { opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
      >
        <span className="section-index">AUDIT PLAYGROUND</span>
        <h1>
          Inspect ML notebooks
          <br />
          and Python scripts.
        </h1>
      </motion.header>

      <div className="eval-container stack" style={{ gap: "1.85rem" }}>
        {/* Compact Architecture Selector & Backend Health Bar */}
        <div className="panel audit-bar">
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.85rem" }}>
            <span className="mono" style={{ fontSize: "0.7rem", color: "var(--ink-muted)", letterSpacing: "0.08em" }}>
              ARCHITECTURE
            </span>
            <div className="tab-strip" role="tablist" aria-label="Select audit architecture">
              {AUDIT_ARCHITECTURES.map((arch) => (
                <button
                  key={arch.id}
                  type="button"
                  role="tab"
                  aria-selected={selectedArch === arch.id}
                  className="tab-btn"
                  onClick={() => {
                    setSelectedArch(arch.id);
                    setErrorMessage(null);
                  }}
                >
                  {arch.label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.65rem", alignItems: "center" }}>
            <div className="tab-strip" role="tablist" aria-label="Audit execution mode">
              <button
                type="button"
                role="tab"
                aria-selected={executionMode === "live"}
                className="tab-btn"
                onClick={() => setExecutionMode("live")}
              >
                Live FastAPI
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={executionMode === "preview"}
                className="tab-btn"
                onClick={() => setExecutionMode("preview")}
              >
                Offline Preview
              </button>
            </div>

            <span
              className={`badge ${
                backendHealthy === true
                  ? "badge--pass"
                  : backendHealthy === false
                  ? "badge--medium"
                  : "badge--neutral"
              }`}
            >
              <Server size={11} aria-hidden="true" />
              {backendHealthy === true
                ? "GET /health: ok"
                : backendHealthy === false
                ? "Unreachable"
                : "Checking…"}
            </span>

            <label htmlFor="api-url-input" className="sr-only">
              FastAPI Base URL
            </label>
            <input
              id="api-url-input"
              type="url"
              className="input mono"
              value={apiUrl}
              onChange={(e) => setApiUrl(e.target.value)}
              placeholder="http://localhost:8000"
              style={{ width: "12.5rem", fontSize: "0.78rem", padding: "0.42rem 0.7rem" }}
            />
            <button
              type="button"
              className="btn btn--secondary btn--sm"
              onClick={() => refreshHealth()}
              aria-label="Ping FastAPI health endpoint"
            >
              <RefreshCw size={13} aria-hidden="true" />
              Ping
            </button>
            {user && (
              <div style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem" }}>
                <span className="mono" style={{ fontSize: "0.73rem", color: "var(--ink-secondary)" }}>
                  {user.email}
                </span>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={async () => {
                    await signOut();
                    navigate("/auth?next=/audit", { replace: true });
                  }}
                >
                  <LogOut size={13} aria-hidden="true" />
                  Sign Out
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Two-Column Workbench: Upload & Controls (Left) | Selected Architecture & Preview (Right) */}
        <div className="audit-workbench-grid">
          {/* LEFT AREA */}
          <div className="panel audit-panel-card">
            <div style={{ display: "grid", gap: "0.6rem" }}>
              <span className="field__label">REPOSITORY FIXTURES</span>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
                {REPO_FIXTURES.map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    className={`btn btn--sm ${sourceFile?.name === f.filename ? "btn--primary" : "btn--secondary"}`}
                    onClick={() => handleLoadFixture(f.id)}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Prominent Source Upload Dropzone */}
            <div className="field">
              <span className="field__label">SOURCE FILE (.IPYNB OR .PY)</span>
              <div
                className={`audit-dropzone-primary ${dragOverSource ? "dropzone--active" : ""}`}
                role="button"
                tabIndex={0}
                onClick={() => sourceInputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    sourceInputRef.current?.click();
                  }
                }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOverSource(true);
                }}
                onDragLeave={() => setDragOverSource(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOverSource(false);
                  const f = e.dataTransfer.files[0];
                  if (f) handleSourceFile(f);
                }}
              >
                <FileCode size={22} style={{ color: "var(--accent)", flexShrink: 0 }} aria-hidden="true" />
                <div style={{ minWidth: 0, flex: 1, display: "grid", gap: "0.2rem" }}>
                  <div style={{ fontSize: "0.95rem", fontWeight: 500, color: "var(--ink-primary)" }}>
                    {sourceFile ? sourceFile.name : "Drop .ipynb notebook or .py script"}
                  </div>
                  <div className="mono" style={{ fontSize: "0.73rem", color: "var(--ink-muted)" }}>
                    {sourceFile ? `${sourceFile.size} bytes · Ready to audit` : "Click to browse or drag & drop"}
                  </div>
                </div>
                {sourceFile && (
                  <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    style={{ padding: "0.2rem 0.55rem", fontSize: "0.72rem" }}
                    onClick={(e) => {
                      e.stopPropagation();
                      handleResetSource();
                    }}
                  >
                    Clear
                  </button>
                )}
                <Upload size={16} style={{ color: "var(--ink-secondary)", flexShrink: 0 }} aria-hidden="true" />
              </div>
              <input
                ref={sourceInputRef}
                type="file"
                accept=".ipynb,.py"
                style={{ display: "none" }}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleSourceFile(f);
                  e.target.value = "";
                }}
              />
            </div>

            {/* Compact Optional CSV + Target Column Row */}
            <div className="grid-2" style={{ gap: "1rem" }}>
              <div className="field">
                <span className="field__label">DATASET CSV (OPTIONAL)</span>
                <div
                  className={`dropzone ${dragOverData ? "dropzone--active" : ""}`}
                  style={{ padding: "0.75rem 0.95rem" }}
                  role="button"
                  tabIndex={0}
                  onClick={() => dataInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      dataInputRef.current?.click();
                    }
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOverData(true);
                  }}
                  onDragLeave={() => setDragOverData(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOverData(false);
                    const f = e.dataTransfer.files[0];
                    if (f) setDataFile(f);
                  }}
                >
                  <FileSpreadsheet size={16} style={{ color: "var(--ink-secondary)", flexShrink: 0 }} aria-hidden="true" />
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div style={{ fontSize: "0.82rem", fontWeight: 500, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {dataFile ? dataFile.name : "Attach .csv dataset"}
                    </div>
                  </div>
                  {dataFile && (
                    <button
                      type="button"
                      className="btn btn--ghost btn--sm"
                      style={{ padding: "0.2rem 0.5rem", fontSize: "0.72rem" }}
                      onClick={(e) => {
                        e.stopPropagation();
                        setDataFile(null);
                        if (dataInputRef.current) dataInputRef.current.value = "";
                      }}
                    >
                      Clear
                    </button>
                  )}
                </div>
                <input
                  ref={dataInputRef}
                  type="file"
                  accept=".csv"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) setDataFile(f);
                    e.target.value = "";
                  }}
                />
              </div>

              <div className="field">
                <label htmlFor="target-col-input" className="field__label">
                  TARGET COLUMN (OPTIONAL)
                </label>
                <input
                  id="target-col-input"
                  type="text"
                  className="input mono"
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  placeholder="e.g. target, churn"
                  style={{ padding: "0.75rem 0.95rem", fontSize: "0.83rem" }}
                />
              </div>
            </div>

            {/* Distinct Primary Action & Live Pipeline Trace */}
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "1rem 1.5rem",
                paddingTop: "0.75rem",
                borderTop: "1px solid var(--border-subtle)",
              }}
            >
              <button
                type="button"
                className="btn btn--primary"
                disabled={isBusy || !sourceFile}
                onClick={handleRunAudit}
                style={{ padding: "0.72rem 1.45rem", fontSize: "0.9rem" }}
              >
                <Play size={14} aria-hidden="true" />
                {isBusy ? "Running audit…" : "Run Audit"}
              </button>

              <PipelineTraceBar
                steps={AUDIT_PIPELINE_STEPS}
                activeStepId={traceState.activeStepId}
                completedStepIds={traceState.completedStepIds}
                failedStepId={traceState.failedStepId}
                animated={isBusy}
              />
            </div>

            {errorMessage && (
              <div
                role="alert"
                className="panel--inset"
                style={{
                  padding: "0.95rem 1.15rem",
                  borderColor:
                    status === "dependency_unavailable"
                      ? "color-mix(in oklch, var(--severity-medium) 45%, transparent)"
                      : "color-mix(in oklch, var(--severity-high) 45%, transparent)",
                  display: "flex",
                  gap: "0.65rem",
                  alignItems: "flex-start",
                  color: status === "dependency_unavailable" ? "var(--severity-medium)" : "var(--severity-high)",
                  fontSize: "0.84rem",
                  lineHeight: 1.5,
                }}
              >
                {status === "dependency_unavailable" ? (
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: "2px" }} aria-hidden="true" />
                ) : (
                  <AlertCircle size={16} style={{ flexShrink: 0, marginTop: "2px" }} aria-hidden="true" />
                )}
                <div style={{ display: "grid", gap: "0.25rem" }}>
                  <span className="mono" style={{ fontSize: "0.72rem", letterSpacing: "0.06em" }}>
                    {status === "dependency_unavailable" ? "DEPENDENCY UNAVAILABLE" : "AUDIT FAILED"}
                  </span>
                  <span>{errorMessage}</span>
                </div>
              </div>
            )}
          </div>

          {/* RIGHT AREA: Selected Architecture & Source Preview */}
          <div className="stack" style={{ gap: "1.25rem" }}>
            <div className="panel" style={{ padding: "1.25rem 1.5rem", display: "grid", gap: "0.6rem" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
                  <span
                    style={{
                      width: "6px",
                      height: "6px",
                      borderRadius: "50%",
                      background: llmMissingForSelected ? "var(--severity-medium)" : "var(--accent)",
                    }}
                    aria-hidden="true"
                  />
                  <span className="mono" style={{ fontSize: "0.84rem", fontWeight: 600, color: "var(--ink-primary)" }}>
                    {activeArchMeta.label}
                  </span>
                </div>
                <span className="mono" style={{ fontSize: "0.71rem", color: llmMissingForSelected ? "var(--severity-medium)" : "var(--status-pass)" }}>
                  {llmMissingForSelected
                    ? "GROQ_API_KEY unavailable"
                    : activeArchMeta.requiresLlm
                    ? "LLM condition ready"
                    : "Deterministic ready"}
                </span>
              </div>

              <p style={{ fontSize: "0.83rem", color: "var(--ink-secondary)", lineHeight: 1.5 }}>
                {activeArchMeta.summary}
              </p>

              {harnessBenchmarkRow && (
                <div className="mono" style={{ fontSize: "0.72rem", color: "var(--ink-muted)", borderTop: "1px solid var(--border-subtle)", paddingTop: "0.55rem" }}>
                  Yang N=62 benchmark Macro-F1: {harnessBenchmarkRow.macroF1.toFixed(4)}
                </div>
              )}
            </div>

            {sourcePreviewText ? (
              <CodeBlock
                code={sourcePreviewText}
                filename={sourceFile?.name ?? "source.py"}
                highlightLine={report?.issues[0]?.line ?? null}
                highlightTone={report?.issues[0]?.severity === "medium" ? "medium" : "high"}
              />
            ) : (
              <div
                className="panel"
                style={{
                  padding: "3.5rem 1.85rem",
                  display: "grid",
                  gap: "0.55rem",
                  placeItems: "start",
                }}
              >
                <span className="mono" style={{ fontSize: "0.72rem", color: "var(--ink-muted)", letterSpacing: "0.08em" }}>
                  SOURCE PREVIEW
                </span>
                <p style={{ color: "var(--ink-secondary)", fontSize: "0.88rem", lineHeight: 1.52 }}>
                  Upload a .ipynb notebook or .py script, or pick a fixture, to inspect its execution-ordered Python cells before running the audit.
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Distinct Results Section */}
        {report && (
          <section
            aria-label="Audit Results"
            className="stack"
            style={{
              gap: "1.15rem",
              marginTop: "1.25rem",
              paddingTop: "1.85rem",
              borderTop: "1px solid var(--border-subtle)",
            }}
          >
            <span className="section-index">AUDIT RESULTS</span>
            <FindingViewer
              report={report}
              sourceCode={sourcePreviewText}
              architectureLabel={reportArchLabel}
            />
          </section>
        )}
      </div>
    </div>
  );
}
