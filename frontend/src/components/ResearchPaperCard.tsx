import { ArrowUpRight, Download, FileText } from "lucide-react";
import { PAPER_CONFIG, REPO_INFO } from "../data/siteContent";

export function ResearchPaperCard() {
  const hasPdf = Boolean(PAPER_CONFIG.pdfUrl);
  const isDocx = Boolean(PAPER_CONFIG.pdfUrl?.toLowerCase().endsWith(".docx"));

  return (
    <article
      className="panel"
      style={{
        display: "grid",
        gap: "1.35rem",
        padding: "clamp(1.55rem, 2.2vw, 2.15rem)",
        borderRadius: "var(--radius-panel)",
        background:
          "linear-gradient(180deg, rgba(20, 23, 22, 0.94) 0%, var(--bg-surface) 100%)",
      }}
    >
      {/* Document specification header bar */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.5rem 1rem",
          paddingBottom: "0.85rem",
          borderBottom: "1px solid var(--border-subtle)",
        }}
      >
        <div style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem" }}>
          <span
            style={{
              width: "6px",
              height: "6px",
              borderRadius: "50%",
              background: "var(--accent)",
            }}
            aria-hidden="true"
          />
          <span className="eyebrow">Research Paper</span>
        </div>

        <span className="mono" style={{ fontSize: "0.71rem", color: "var(--ink-muted)", letterSpacing: "0.04em" }}>
          {hasPdf
            ? isDocx
              ? "IEEE MANUSCRIPT (.DOCX) · AVAILABLE"
              : "PDF MANUSCRIPT · AVAILABLE"
            : `BASELINE ${REPO_INFO.baselineCommit} · PHASE 10`}
        </span>
      </div>

      {/* Document title & concise metadata */}
      <div style={{ display: "grid", gap: "0.65rem" }}>
        <h3
          style={{
            fontSize: "clamp(1.22rem, 1.05rem + 0.55vw, 1.55rem)",
            fontWeight: 600,
            letterSpacing: "-0.022em",
            lineHeight: 1.24,
            color: "var(--ink-primary)",
          }}
        >
          {PAPER_CONFIG.title}: {PAPER_CONFIG.subtitle}
        </h3>

        <div
          className="mono"
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "0.4rem 1rem",
            fontSize: "0.75rem",
            color: "var(--ink-secondary)",
          }}
        >
          <span>Yang et al. Common Set (N = 62)</span>
          <span style={{ color: "var(--ink-muted)" }} aria-hidden="true">·</span>
          <span>4 Architectures ({REPO_INFO.model})</span>
          <span style={{ color: "var(--ink-muted)" }} aria-hidden="true">·</span>
          <span>PROJECT_REVIEW.md + audit/ARCHIVE.md</span>
        </div>
      </div>

      {/* Artifact actions */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "0.65rem",
          alignItems: "center",
          paddingTop: "0.25rem",
        }}
      >
        <a
          href={REPO_INFO.reviewUrl}
          target="_blank"
          rel="noreferrer"
          className="btn btn--primary btn--sm"
        >
          <FileText size={14} aria-hidden="true" />
          <span>Read Technical Review</span>
          <ArrowUpRight size={13} aria-hidden="true" />
        </a>

        <a
          href={REPO_INFO.archiveUrl}
          target="_blank"
          rel="noreferrer"
          className="btn btn--secondary btn--sm"
        >
          <span>Inspect Audit Archive</span>
          <ArrowUpRight size={13} aria-hidden="true" />
        </a>

        {PAPER_CONFIG.pdfUrl ? (
          <a
            href={PAPER_CONFIG.pdfUrl}
            download
            className="btn btn--secondary btn--sm"
          >
            <Download size={14} aria-hidden="true" />
            <span>{isDocx ? "Download Paper (.docx)" : "Download PDF"}</span>
          </a>
        ) : (
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            disabled
            aria-disabled="true"
            title="PDF manuscript not yet frozen in repository"
            style={{
              borderColor: "var(--border-subtle)",
              background: "var(--bg-inset)",
              color: "var(--ink-muted)",
            }}
          >
            <Download size={13} aria-hidden="true" />
            <span>Download PDF</span>
          </button>
        )}
      </div>

      {!hasPdf && (
        <div
          className="mono"
          style={{
            fontSize: "0.7rem",
            color: "var(--ink-muted)",
            borderTop: "1px solid var(--border-subtle)",
            paddingTop: "0.7rem",
            display: "flex",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: "0.4rem",
          }}
        >
          <span>Manuscript PDF pending publication freeze</span>
          <span>Authoritative text live in repository artifacts</span>
        </div>
      )}
    </article>
  );
}
