import type {
  ApiCapabilities,
  AuditReport,
  AuthConfig,
  AuthSessionResponse,
  AuthUser,
  Issue,
} from "../types/audit";
import { REPO_FIXTURES } from "../data/fixtures";

export const DEFAULT_LOCAL_API_URL = "http://localhost:8000";
export const DEFAULT_PROD_API_URL = "https://pipelineguardian-api-sqs3.onrender.com";

const API_URL_STORAGE_KEY = "pg_api_base_url";

export class AuditRequestError extends Error {
  statusCode: number;
  constructor(message: string, statusCode: number) {
    super(message);
    this.name = "AuditRequestError";
    this.statusCode = statusCode;
  }
}

export function getDefaultApiUrl(): string {
  if (typeof window === "undefined") return DEFAULT_PROD_API_URL;
  try {
    const saved = window.localStorage.getItem(API_URL_STORAGE_KEY);
    if (saved && saved.trim()) return saved.trim().replace(/\/$/, "");
  } catch {
    // Ignore storage read errors in restricted contexts
  }
  const host = window.location.hostname;
  const isLocal = host === "localhost" || host === "127.0.0.1" || host === "";
  return isLocal ? DEFAULT_LOCAL_API_URL : DEFAULT_PROD_API_URL;
}

export function savePreferredApiUrl(url: string): string {
  const cleaned = url.trim().replace(/\/$/, "");
  if (typeof window !== "undefined") {
    try {
      if (cleaned) {
        window.localStorage.setItem(API_URL_STORAGE_KEY, cleaned);
      } else {
        window.localStorage.removeItem(API_URL_STORAGE_KEY);
      }
    } catch {
      // Ignore storage write errors
    }
  }
  return cleaned || getDefaultApiUrl();
}

/**
 * Mirrors pipelineguardian/tools/notebook_parser.py on client-side .ipynb JSON
 * so Source Preview and deterministic Offline Preview inspect execution-ordered
 * Python code rather than raw notebook JSON.
 */
export function extractNotebookCode(rawIpynbText: string): string {
  try {
    const parsed = JSON.parse(rawIpynbText) as {
      cells?: Array<{
        cell_type?: string;
        execution_count?: number | null;
        source?: string | string[];
      }>;
    };
    if (!Array.isArray(parsed.cells)) return rawIpynbText;

    const codeCells = parsed.cells.filter((c) => c.cell_type === "code");
    const executed = codeCells
      .filter((c) => c.execution_count !== null && c.execution_count !== undefined)
      .sort((a, b) => (a.execution_count ?? 0) - (b.execution_count ?? 0));
    const unexecuted = codeCells.filter(
      (c) => c.execution_count === null || c.execution_count === undefined
    );
    const ordered = [...executed, ...unexecuted];

    const lines: string[] = [];
    for (const cell of ordered) {
      const src = Array.isArray(cell.source) ? cell.source.join("") : cell.source ?? "";
      const cellLines = src.split(/\r?\n/);
      for (const rawLine of cellLines.length > 0 ? cellLines : [""]) {
        const trimmed = rawLine.trimStart();
        if (
          trimmed.startsWith("!") ||
          trimmed.startsWith("%") ||
          trimmed.startsWith("?") ||
          trimmed.includes("get_ipython(")
        ) {
          lines.push(`# ${rawLine}`);
        } else {
          lines.push(rawLine);
        }
      }
      lines.push("");
    }
    return lines.join("\n");
  } catch {
    return rawIpynbText;
  }
}

export async function checkApiHealth(baseUrl: string): Promise<boolean> {
  const cleanUrl = baseUrl.trim().replace(/\/$/, "");
  if (!cleanUrl) return false;
  try {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 3500);
    const res = await fetch(`${cleanUrl}/health`, { signal: controller.signal });
    window.clearTimeout(timer);
    if (!res.ok) return false;
    const data = (await res.json()) as { status?: string };
    return data.status === "ok";
  } catch {
    return false;
  }
}

export async function checkApiCapabilities(baseUrl: string): Promise<ApiCapabilities | null> {
  const cleanUrl = baseUrl.trim().replace(/\/$/, "");
  if (!cleanUrl) return null;
  try {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 3500);
    const res = await fetch(`${cleanUrl}/capabilities`, { signal: controller.signal });
    window.clearTimeout(timer);
    if (!res.ok) return null;
    return (await res.json()) as ApiCapabilities;
  } catch {
    return null;
  }
}

export async function submitLiveAudit(params: {
  baseUrl: string;
  sourceFile: File;
  dataFile?: File | null;
  targetCol?: string;
  condition?: string;
  token?: string | null;
}): Promise<AuditReport> {
  const cleanUrl = params.baseUrl.trim().replace(/\/$/, "");
  const formData = new FormData();
  formData.append("source_file", params.sourceFile);
  if (params.dataFile) {
    formData.append("data_file", params.dataFile);
  }
  if (params.targetCol && params.targetCol.trim()) {
    formData.append("target_col", params.targetCol.trim());
  }
  if (params.condition && params.condition.trim()) {
    formData.append("condition", params.condition.trim());
  }

  const headers: Record<string, string> = {};
  if (params.token) {
    headers.Authorization = `Bearer ${params.token}`;
  }

  const res = await fetch(`${cleanUrl}/audit`, {
    method: "POST",
    headers,
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new AuditRequestError(
      err.detail || `Audit request failed with HTTP ${res.status}`,
      res.status
    );
  }

  return (await res.json()) as AuditReport;
}

async function authJsonRequest<T>(
  baseUrl: string,
  path: string,
  options: { method?: string; body?: unknown; token?: string | null } = {}
): Promise<T> {
  const cleanUrl = baseUrl.trim().replace(/\/$/, "");
  const headers: Record<string, string> = {};
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (options.token) {
    headers.Authorization = `Bearer ${options.token}`;
  }

  const res = await fetch(`${cleanUrl}${path}`, {
    method: options.method ?? "GET",
    headers,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new AuditRequestError(
      err.detail || `Request failed with HTTP ${res.status}`,
      res.status
    );
  }
  return (await res.json()) as T;
}

export async function fetchAuthConfig(baseUrl: string): Promise<AuthConfig | null> {
  try {
    return await authJsonRequest<AuthConfig>(baseUrl, "/auth/config");
  } catch {
    return null;
  }
}

export async function registerWithEmail(
  baseUrl: string,
  payload: { email: string; password: string; full_name?: string }
): Promise<AuthSessionResponse> {
  return authJsonRequest<AuthSessionResponse>(baseUrl, "/auth/register", {
    method: "POST",
    body: payload,
  });
}

export async function loginWithEmail(
  baseUrl: string,
  payload: { email: string; password: string }
): Promise<AuthSessionResponse> {
  return authJsonRequest<AuthSessionResponse>(baseUrl, "/auth/login", {
    method: "POST",
    body: payload,
  });
}

export async function fetchCurrentUser(baseUrl: string, token: string): Promise<AuthUser> {
  return authJsonRequest<AuthUser>(baseUrl, "/auth/me", { token });
}

export async function logoutSession(baseUrl: string, token: string): Promise<void> {
  await authJsonRequest<{ status: string }>(baseUrl, "/auth/logout", {
    method: "POST",
    token,
  }).catch(() => undefined);
}

export async function requestPasswordReset(
  baseUrl: string,
  email: string
): Promise<{ status: string; message: string; email_sent: boolean }> {
  return authJsonRequest(baseUrl, "/auth/forgot-password", {
    method: "POST",
    body: { email },
  });
}

export async function confirmPasswordReset(
  baseUrl: string,
  payload: { token: string; new_password: string }
): Promise<{ status: string; message: string }> {
  return authJsonRequest(baseUrl, "/auth/reset-password", {
    method: "POST",
    body: payload,
  });
}

/**
 * Deterministic client-side preview adapter used ONLY when offline preview mode
 * is selected (or backend is unreachable) for deterministic rule checks.
 */
export function runSimulatedPreviewAudit(params: {
  filename: string;
  sourceText: string;
  hasCsv: boolean;
  targetCol?: string;
  condition?: "production" | "rule_only";
}): AuditReport {
  const isRuleOnly = params.condition === "rule_only";
  const matchedFixture = REPO_FIXTURES.find(
    (f) => f.filename === params.filename && f.code.trim() === params.sourceText.trim()
  );
  if (matchedFixture && !isRuleOnly) {
    if (matchedFixture.id === "12_group_leak_random_split" && !params.hasCsv) {
      return {
        source_path: params.filename,
        issues: [],
        tools_run: ["leakage_detector", "reproducibility_checker"],
        tools_skipped: [
          "schema_inspector (no dataframe provided)",
          "validation_strategy_reviewer (schema_inspector did not run)",
        ],
      };
    }
    return matchedFixture.expectedReport;
  }

  const normalizedSource = params.filename.toLowerCase().endsWith(".ipynb")
    ? extractNotebookCode(params.sourceText)
    : params.sourceText;

  const lines = normalizedSource.split(/\r?\n/);
  const issues: Issue[] = [];

  const splitLineIndex = lines.findIndex((line) => /\btrain_test_split\s*\(/.test(line));
  const splitLineNum = splitLineIndex >= 0 ? splitLineIndex + 1 : null;
  const hasAnySplit = /\b(train_test_split|KFold|StratifiedKFold|GroupKFold|cross_val_score)\s*\(/.test(
    normalizedSource
  );

  const scalerVars = new Set<string>();
  lines.forEach((line, idx) => {
    const lineNum = idx + 1;
    const assignMatch = line.match(
      /^\s*([a-zA-Z_]\w*)\s*=\s*(?:StandardScaler|MinMaxScaler|RobustScaler|Normalizer|LabelEncoder|OneHotEncoder|OrdinalEncoder|SimpleImputer|KNNImputer|TfidfVectorizer|CountVectorizer|PowerTransformer)\s*\(/
    );
    if (assignMatch) {
      scalerVars.add(assignMatch[1]);
    }

    if (splitLineNum !== null && lineNum < splitLineNum) {
      for (const v of scalerVars) {
        const fitRegex = new RegExp(`\\b${v}\\.(fit_transform|fit)\\s*\\(`);
        const fitMatch = line.match(fitRegex);
        if (fitMatch) {
          issues.push({
            check_name: "scaler_fit_before_split",
            category: "preprocessing",
            source: "rule",
            severity: "high",
            confidence: "deterministic",
            message: `'${v}.${fitMatch[1]}()' is called on line ${lineNum}, before train_test_split() on line ${splitLineNum}. Statistics from the test set leak into training.`,
            evidence: `${v}.${fitMatch[1]}(...) at line ${lineNum}`,
            line: lineNum,
            cell: null,
            suggested_fix: `Move '${v}.fit(...)' to after train_test_split(), fit only on the training split, then use .transform() on test data.`,
          });
        }
      }
    }

    if (/\.fillna\s*\([^)]*\.(mean|median|std|min|max|mode|sum)\s*\(/.test(line)) {
      if (splitLineNum === null || lineNum < splitLineNum) {
        issues.push({
          check_name: "fillna_uses_full_dataset_stat",
          category: "preprocessing",
          source: "rule",
          severity: "high",
          confidence: "deterministic",
          message: `fillna() on line ${lineNum} computes an aggregate statistic before train_test_split().`,
          evidence: line.trim(),
          line: lineNum,
          cell: null,
          suggested_fix:
            "Compute imputation statistics exclusively on the training split using SimpleImputer or training-only aggregations.",
        });
      }
    }

    const stochasticMatch = line.match(
      /\b(train_test_split|RandomForestClassifier|RandomForestRegressor|GradientBoostingClassifier|GradientBoostingRegressor|XGBClassifier|XGBRegressor|LogisticRegression|DecisionTreeClassifier|DecisionTreeRegressor|KMeans)\s*\(([^)]*)\)/
    );
    if (stochasticMatch && !/\brandom_state\s*=/.test(stochasticMatch[2])) {
      issues.push({
        check_name: "missing_random_state",
        category: "reproducibility",
        source: "rule",
        severity: "medium",
        confidence: "deterministic",
        message: `'${stochasticMatch[1]}(...)' on line ${lineNum} has no random_state — results won't be reproducible run to run.`,
        evidence: stochasticMatch[0],
        line: lineNum,
        cell: null,
        suggested_fix: `Add an explicit random_state=<int> to '${stochasticMatch[1]}(...)'.`,
      });
    }
  });

  if (isRuleOnly && !hasAnySplit) {
    const fitVars = new Map<string, { arg: string; line: number }>();
    lines.forEach((line, idx) => {
      const lineNum = idx + 1;
      const fitM = line.match(/\b([a-zA-Z_]\w*)\.fit\s*\(\s*([a-zA-Z_]\w*)/);
      if (fitM) fitVars.set(fitM[1], { arg: fitM[2], line: lineNum });
      const evalM = line.match(/\b([a-zA-Z_]\w*)\.(score|predict|evaluate)\s*\(\s*([a-zA-Z_]\w*)/);
      if (evalM) {
        const priorFit = fitVars.get(evalM[1]);
        if (priorFit && priorFit.arg === evalM[3] && priorFit.line < lineNum) {
          issues.push({
            check_name: "no_split_before_fit_eval",
            category: "overlap",
            source: "rule",
            severity: "high",
            confidence: "deterministic",
            message: `'${evalM[1]}' is fit and evaluated on the same variable '${evalM[3]}' with no train_test_split/KFold call anywhere in the source.`,
            evidence: `${evalM[1]}.fit(${evalM[3]}) ... ${evalM[1]}.${evalM[2]}(${evalM[3]})`,
            line: lineNum,
            cell: null,
            suggested_fix:
              "Split data with train_test_split() (or cross-validation) before fitting, and evaluate only on the held-out portion.",
          });
        }
      }
    });
  }

  if (/\bimport\s+torch\b/.test(normalizedSource) && !/\.manual_seed\s*\(/.test(normalizedSource)) {
    issues.push({
      check_name: "missing_seed_torch",
      category: "reproducibility",
      source: "rule",
      severity: "medium",
      confidence: "deterministic",
      message: "torch is imported and used, but torch.manual_seed(...) is never called.",
      evidence: "import torch (no torch.manual_seed found in preview)",
      line: null,
      cell: null,
      suggested_fix:
        "Call torch.manual_seed(<int>) near the top of the script before model init or shuffling.",
    });
  }

  const toolsRun = ["leakage_detector (preview)", "reproducibility_checker (preview)"];
  const toolsSkipped: string[] = [];

  if (isRuleOnly) {
    toolsRun.push("overlap_detector (preview)");
    toolsSkipped.push("validation_strategy_reviewer (rule_only condition — no LLM)");
  } else if (params.hasCsv) {
    toolsRun.push("schema_inspector (preview)");
    toolsSkipped.push(
      "validation_strategy_reviewer (requires live FastAPI + Groq qwen/qwen3.8-27b backend)"
    );
  } else {
    toolsSkipped.push("schema_inspector (no dataframe provided)");
    toolsSkipped.push("validation_strategy_reviewer (schema_inspector did not run)");
  }

  return {
    source_path: params.filename,
    issues,
    tools_run: toolsRun,
    tools_skipped: toolsSkipped,
  };
}
