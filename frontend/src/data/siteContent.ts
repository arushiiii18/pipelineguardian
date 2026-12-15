export const REPO_INFO = {
  name: "PipelineGuardian",
  repoUrl: "https://github.com/arushiiii18/pipelineguardian",
  reviewUrl: "https://github.com/arushiiii18/pipelineguardian/blob/main/PROJECT_REVIEW.md",
  archiveUrl: "https://github.com/arushiiii18/pipelineguardian/blob/main/audit/ARCHIVE.md",
  liveDemoFrontend: "https://pipelineguardian-eight.vercel.app/",
  liveDemoBackend: "https://pipelineguardian-api.onrender.com/",
  baselineCommit: "d150607",
  baselineDate: "2026-12-01",
  model: "qwen/qwen3.8-27b",
  provider: "Groq",
};

// Set `pdfUrl` to the manuscript path served from frontend/public/.
export const PAPER_CONFIG: {
  title: string;
  subtitle: string;
  statusLabel: string;
  pdfUrl: string | null;
} = {
  title: "PipelineGuardian",
  subtitle: "Automated Engineering-Correctness Auditing for Machine Learning Pipelines",
  statusLabel: "IEEE Manuscript Available · Technical Review & Phase 10 Artifacts",
  pdfUrl: "/PipelineGuardian_IEEE-format.docx",
};

export interface ArchNodeSpec {
  id: string;
  title: string;
  file: string;
  kind: "deterministic" | "signal" | "llm" | "router" | "output";
  scope: "production" | "research";
  summary: string;
  input: string;
  output: string;
}

export const PRODUCTION_ARCH_NODES: ArchNodeSpec[] = [
  {
    id: "parser",
    title: "Notebook & Script Parser",
    file: "pipelineguardian/tools/notebook_parser.py",
    kind: "deterministic",
    scope: "production",
    summary:
      "Parses .ipynb files via nbformat (sorting cells by execution_count, appending unexecuted cells, commenting IPython magics/shell lines) or reads .py files directly.",
    input: ".ipynb or .py source file",
    output: "ParsedSource(source, line_to_cell, path)",
  },
  {
    id: "leakage",
    title: "Preprocessing Leakage Detector",
    file: "pipelineguardian/tools/leakage_detector.py",
    kind: "deterministic",
    scope: "production",
    summary:
      "Runs AST checks on execution-ordered source: scaler_fit_before_split (12 FIT_CLASSES), fillna_uses_full_dataset_stat, and target_column_in_feature_list.",
    input: "ParsedSource + ast.parse()",
    output: "list[Issue] (confidence=deterministic)",
  },
  {
    id: "repro",
    title: "Reproducibility Checker",
    file: "pipelineguardian/tools/reproducibility_checker.py",
    kind: "deterministic",
    scope: "production",
    summary:
      "Checks missing random_state (skipping KFold/StratifiedKFold unless shuffle=True), unseeded torch/numpy/python random, and requirements.txt pins when --project-dir is supplied.",
    input: "ParsedSource + optional project_dir",
    output: "list[Issue] (confidence=deterministic)",
  },
  {
    id: "schema",
    title: "Pandas Schema Inspector",
    file: "pipelineguardian/tools/schema_inspector.py",
    kind: "signal",
    scope: "production",
    summary:
      "Inspects an optional CSV DataFrame for timestamp_columns (>80% parseable), repeated group_columns (uniqueness < 0.98), and target imbalance (< 10%). Never emits Issues directly.",
    input: "pd.DataFrame + optional target_col",
    output: "SchemaSignals(has_trigger: bool)",
  },
  {
    id: "gate",
    title: "Conditional Branch Gate",
    file: "pipelineguardian/agent.py",
    kind: "router",
    scope: "production",
    summary:
      "Readable Python if-statement: invokes validation_strategy_reviewer ONLY if signals.has_trigger is True; otherwise logs the exact skip reason in tools_skipped.",
    input: "SchemaSignals",
    output: "Branch decision (invoke LLM or skip)",
  },
  {
    id: "validator",
    title: "Validation-Strategy Reviewer",
    file: "pipelineguardian/tools/validation_strategy_reviewer.py",
    kind: "llm",
    scope: "production",
    summary:
      "Conditional LangChain structured-output call (ValidationJudgment) to qwen/qwen3.8-27b via Groq. Judges whether the code's split matches detected temporal, group, or imbalance signals.",
    input: "ParsedSource + SchemaSignals",
    output: "list[Issue] (confidence=inferred)",
  },
  {
    id: "report",
    title: "Typed AuditReport",
    file: "pipelineguardian/models.py",
    kind: "output",
    scope: "production",
    summary:
      "Emits typed Pydantic Issue objects alongside tools_run and tools_skipped. Deliberately excludes any composite numerical quality score.",
    input: "Collected Issues + tool trace",
    output: "AuditReport JSON / CLI exit code (0 | 1 | 2)",
  },
];

export const RESEARCH_ARCH_NODES: ArchNodeSpec[] = [
  {
    id: "rule_only",
    title: "rule_only",
    file: "pipelineguardian/conditions.py",
    kind: "deterministic",
    scope: "research",
    summary:
      "Runs leakage_detector, reproducibility_checker, overlap_detector (Checks A & B), and multitest_detector. Cannot emit VALIDATION_STRATEGY by construction.",
    input: "ParsedSource + optional df",
    output: "N=62 Macro-F1: 0.3757 (PRE P=0.9000 / R=0.5625)",
  },
  {
    id: "llm_only",
    title: "llm_only",
    file: "pipelineguardian/tools/llm_only_auditor.py",
    kind: "llm",
    scope: "research",
    summary:
      "Zero-shot raw-source auditing via qwen/qwen3.8-27b (temperature=0, max_tokens=1500, K=3 majority vote) without AST summary facts.",
    input: "Raw ParsedSource",
    output: "N=62 Macro-F1: 0.4411",
  },
  {
    id: "llm_with_context",
    title: "llm_with_context",
    file: "pipelineguardian/tools/context_builder.py + llm_context_auditor.py",
    kind: "llm",
    scope: "research",
    summary:
      "Extracts fact-only AST signals (split_call_lines, fit_transform_call_sites, schema signals) into NotebookContext. Import ban prevents reading rule verdicts.",
    input: "ParsedSource + fact-only NotebookContext",
    output: "N=62 Macro-F1: 0.4944 (+0.0533 over llm_only, p=0.0218)",
  },
  {
    id: "hybrid",
    title: "hybrid",
    file: "pipelineguardian/tools/hybrid_router.py",
    kind: "router",
    scope: "research",
    summary:
      "Trusts deterministic PREPROCESSING & REPRODUCIBILITY rules, keeps OVERLAP & MULTI_TEST rules while escalating them to llm_context_auditor, and gates VALIDATION_STRATEGY on SchemaSignals.",
    input: "Rule outputs + NotebookContext + SchemaSignals",
    output: "N=62 Macro-F1: 0.4174 (32 pre FPs from missing categories_only filter)",
  },
];

export const TECH_STACK = [
  { name: "Python 3.x & Python AST", role: "Deterministic source traversal on execution-ordered notebook cells" },
  { name: "FastAPI & Uvicorn", role: "HTTP audit service (GET /health, POST /audit) returning AuditReport JSON" },
  { name: "Pydantic v2", role: "Strict Issue, ValidationJudgment, and AuditReport schemas" },
  { name: "Pandas", role: "Deterministic schema signal extraction (timestamps, groups, imbalance)" },
  { name: "nbformat", role: "Jupyter .ipynb parsing and execution_count ordering" },
  { name: "LangChain + Groq (qwen/qwen3.8-27b)", role: "Conditional validation-strategy review and research LLM arms" },
  { name: "Pytest", role: "Unit, API, CLI, context-isolation, and runner-safety test suite" },
  { name: "React + TypeScript + Vite", role: "Research and engineering interface with IDE-style findings inspection" },
];
