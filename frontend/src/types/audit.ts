export type Severity = "high" | "medium" | "low";
export type Confidence = "deterministic" | "inferred";
export type Category =
  | "preprocessing"
  | "overlap"
  | "multi_test"
  | "reproducibility"
  | "validation_strategy"
  | "other";

export type IssueSource = "rule" | "llm_only" | "llm_context" | "hybrid";

export interface Issue {
  check_name: string;
  category: Category;
  source: IssueSource;
  severity: Severity;
  confidence: Confidence;
  message: string;
  evidence: string;
  line: number | null;
  cell: number | null;
  suggested_fix: string;
}

export interface AuditReport {
  source_path: string;
  issues: Issue[];
  tools_run: string[];
  tools_skipped: string[];
}

export interface ApiCapabilities {
  default_condition: string;
  conditions: string[];
  llm_configured: boolean;
  auth_required_for_audit?: boolean;
}

export interface AuthUser {
  id: string;
  email: string;
  full_name?: string | null;
  email_verified: boolean;
}

export interface AuthSessionResponse {
  access_token: string;
  token_type: string;
  expires_at: number;
  user: AuthUser;
}

export interface AuthConfig {
  smtp_configured: boolean;
  session_ttl_seconds: number;
}

export type AuditStatus =
  | "empty"
  | "file_selected"
  | "uploading"
  | "parsing"
  | "auditing"
  | "findings_available"
  | "no_findings"
  | "partial_no_findings"
  | "dependency_unavailable"
  | "error";

export interface DetectorSpec {
  id: string;
  module: string;
  title: string;
  category: Category;
  scope: "production" | "research_only";
  confidence: Confidence;
  severity: Severity;
  summary: string;
  checks: {
    check_name: string;
    trigger: string;
    limitation?: string;
  }[];
  sampleIssue: Issue;
}
