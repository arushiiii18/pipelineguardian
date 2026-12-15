import { useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { motion, useReducedMotion } from "motion/react";
import { AlertCircle, ArrowRight, CheckCircle2, Eye, EyeOff, Lock, LogOut } from "lucide-react";
import { AuditRequestError } from "../api/auditClient";
import { PipelineTraceBar } from "../components/PipelineBackground";
import { useAuth } from "../context/AuthContext";

type AuthMode = "login" | "register" | "forgot" | "reset";

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const AUTH_STEPS = [
  { id: "identity", label: "IDENTITY" },
  { id: "verify", label: "VERIFY" },
  { id: "audit", label: "AUDIT" },
] as const;

function safeNextPath(raw: string | null): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//")) return "/audit";
  return raw;
}

export function AuthPage() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const prefersReduced = useReducedMotion();

  const { user, signIn, signUp, signOut, requestReset, completeReset } = useAuth();

  const initialModeParam = searchParams.get("mode");
  const initialTokenParam = searchParams.get("token") ?? "";
  const nextPath = safeNextPath(searchParams.get("next"));

  const [mode, setMode] = useState<AuthMode>(() =>
    initialModeParam === "reset" || initialTokenParam
      ? "reset"
      : initialModeParam === "register"
      ? "register"
      : initialModeParam === "forgot"
      ? "forgot"
      : "login"
  );

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [resetToken, setResetToken] = useState(initialTokenParam);
  const [newPassword, setNewPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);

  const switchMode = (nextMode: AuthMode) => {
    setMode(nextMode);
    setErrorMessage(null);
    setSuccessMessage(null);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setErrorMessage(null);
    setSuccessMessage(null);

    if (mode === "login" || mode === "register" || mode === "forgot") {
      if (!EMAIL_PATTERN.test(email.trim())) {
        setErrorMessage("Please enter a valid email address.");
        return;
      }
    }

    if (mode === "login" || mode === "register") {
      if (password.length < 8) {
        setErrorMessage("Password must be at least 8 characters long.");
        return;
      }
    }

    if (mode === "reset") {
      if (!resetToken.trim()) {
        setErrorMessage("Enter the password reset token from your reset link.");
        return;
      }
      if (newPassword.length < 8) {
        setErrorMessage("New password must be at least 8 characters long.");
        return;
      }
    }

    setSubmitting(true);
    try {
      if (mode === "login") {
        await signIn(email.trim(), password);
        navigate(nextPath, { replace: true });
      } else if (mode === "register") {
        await signUp({
          email: email.trim(),
          password,
          fullName: fullName.trim() || undefined,
        });
        navigate(nextPath, { replace: true });
      } else if (mode === "forgot") {
        const res = await requestReset(email.trim());
        setSuccessMessage(
          res.email_sent
            ? `${res.message} Check your inbox for the reset link.`
            : `${res.message} (SMTP email delivery is not configured on this backend — configure SMTP_HOST to send email links.)`
        );
      } else if (mode === "reset") {
        const msg = await completeReset(resetToken.trim(), newPassword);
        setSuccessMessage(msg);
        setPassword("");
        setNewPassword("");
        setMode("login");
      }
    } catch (err) {
      if (err instanceof AuditRequestError) {
        setErrorMessage(err.message);
      } else {
        setErrorMessage(err instanceof Error ? err.message : "Authentication request failed.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div style={{ paddingBottom: "clamp(4rem, 7vh, 5.5rem)" }}>
      <motion.header
        className="eval-container audit-hero"
        initial={prefersReduced ? false : { opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
      >
        <span className="section-index">AUDIT ACCESS · AUTHENTICATION</span>
        <h1>Sign in to run ML pipeline audits.</h1>
      </motion.header>

      <div
        className="eval-container"
        style={{
          display: "grid",
          placeItems: "center",
        }}
      >
        <motion.div
          className="panel"
          initial={prefersReduced ? false : { opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3, delay: 0.05, ease: [0.22, 1, 0.36, 1] }}
          style={{
            width: "min(100%, 31rem)",
            display: "grid",
            gap: "1.35rem",
            padding: "clamp(1.45rem, 2.5vw, 2.1rem)",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "0.75rem",
              paddingBottom: "0.85rem",
              borderBottom: "1px solid var(--border-subtle)",
            }}
          >
            <div style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem" }}>
              <Lock size={14} style={{ color: "var(--accent)" }} aria-hidden="true" />
              <span className="mono" style={{ fontSize: "0.74rem", color: "var(--ink-secondary)" }}>
                PROTECTED ROUTE: /AUDIT
              </span>
            </div>

            <PipelineTraceBar
              steps={AUTH_STEPS}
              activeStepId={user ? "audit" : submitting ? "verify" : "identity"}
              completedStepIds={user ? ["identity", "verify"] : []}
              compact
            />
          </div>

          {user ? (
            <div style={{ display: "grid", gap: "1.1rem" }}>
              <div
                className="panel--inset"
                style={{
                  padding: "1.05rem 1.15rem",
                  display: "grid",
                  gap: "0.4rem",
                  borderColor: "var(--status-pass-border)",
                }}
              >
                <div
                  className="mono"
                  style={{
                    fontSize: "0.72rem",
                    color: "var(--status-pass)",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "0.4rem",
                  }}
                >
                  <CheckCircle2 size={14} aria-hidden="true" />
                  <span>AUTHENTICATED SESSION ACTIVE</span>
                </div>
                <div style={{ fontSize: "0.95rem", color: "var(--ink-primary)", fontWeight: 500 }}>
                  {user.full_name || user.email}
                </div>
                <div className="mono" style={{ fontSize: "0.76rem", color: "var(--ink-muted)" }}>
                  {user.email}
                </div>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem" }}>
                <Link to={nextPath} className="btn btn--primary" style={{ flex: 1 }}>
                  <span>Continue to Run Audit</span>
                  <ArrowRight size={14} className="btn__arrow" aria-hidden="true" />
                </Link>
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={() => signOut()}
                >
                  <LogOut size={14} aria-hidden="true" />
                  <span>Sign Out</span>
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="tab-strip" role="tablist" aria-label="Authentication mode">
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "login"}
                  className="tab-btn"
                  onClick={() => switchMode("login")}
                >
                  Sign In
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "register"}
                  className="tab-btn"
                  onClick={() => switchMode("register")}
                >
                  Register
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "forgot" || mode === "reset"}
                  className="tab-btn"
                  onClick={() => switchMode("forgot")}
                >
                  Reset Password
                </button>
              </div>

              {errorMessage && (
                <div
                  role="alert"
                  className="panel--inset"
                  style={{
                    padding: "0.8rem 0.95rem",
                    borderColor: "color-mix(in oklch, var(--severity-high) 45%, transparent)",
                    color: "var(--severity-high)",
                    display: "flex",
                    gap: "0.55rem",
                    alignItems: "flex-start",
                    fontSize: "0.84rem",
                    lineHeight: 1.45,
                  }}
                >
                  <AlertCircle size={15} style={{ flexShrink: 0, marginTop: "2px" }} aria-hidden="true" />
                  <span>{errorMessage}</span>
                </div>
              )}

              {successMessage && (
                <div
                  role="status"
                  className="panel--inset"
                  style={{
                    padding: "0.8rem 0.95rem",
                    borderColor: "var(--status-pass-border)",
                    color: "var(--status-pass)",
                    display: "flex",
                    gap: "0.55rem",
                    alignItems: "flex-start",
                    fontSize: "0.84rem",
                    lineHeight: 1.45,
                  }}
                >
                  <CheckCircle2 size={15} style={{ flexShrink: 0, marginTop: "2px" }} aria-hidden="true" />
                  <span>{successMessage}</span>
                </div>
              )}

              <form onSubmit={handleSubmit} style={{ display: "grid", gap: "1rem" }} noValidate>
                {mode === "register" && (
                  <div className="field">
                    <label htmlFor="auth-full-name" className="field__label">
                      FULL NAME (OPTIONAL)
                    </label>
                    <input
                      id="auth-full-name"
                      type="text"
                      autoComplete="name"
                      className="input"
                      placeholder="Ada Lovelace"
                      value={fullName}
                      onChange={(e) => setFullName(e.target.value)}
                    />
                  </div>
                )}

                {(mode === "login" || mode === "register" || mode === "forgot") && (
                  <div className="field">
                    <label htmlFor="auth-email" className="field__label">
                      EMAIL ADDRESS
                    </label>
                    <input
                      id="auth-email"
                      type="email"
                      autoComplete="email"
                      className="input"
                      placeholder="researcher@lab.org"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      required
                    />
                  </div>
                )}

                {(mode === "login" || mode === "register") && (
                  <div className="field">
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                      }}
                    >
                      <label htmlFor="auth-password" className="field__label">
                        PASSWORD
                      </label>
                      {mode === "login" && (
                        <button
                          type="button"
                          className="mono"
                          onClick={() => switchMode("forgot")}
                          style={{
                            fontSize: "0.71rem",
                            color: "var(--accent)",
                            background: "none",
                            border: "none",
                            padding: 0,
                            cursor: "pointer",
                          }}
                        >
                          Forgot password?
                        </button>
                      )}
                    </div>
                    <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
                      <input
                        id="auth-password"
                        type={showPassword ? "text" : "password"}
                        autoComplete={mode === "login" ? "current-password" : "new-password"}
                        className="input"
                        placeholder="Minimum 8 characters"
                        value={password}
                        onChange={(e) => setPassword(e.target.value)}
                        style={{ paddingRight: "2.65rem" }}
                        required
                      />
                      <button
                        type="button"
                        aria-label={showPassword ? "Hide password" : "Show password"}
                        onClick={() => setShowPassword((v) => !v)}
                        style={{
                          position: "absolute",
                          right: "0.65rem",
                          background: "none",
                          border: "none",
                          color: "var(--ink-secondary)",
                          cursor: "pointer",
                          display: "inline-flex",
                          padding: "0.2rem",
                        }}
                      >
                        {showPassword ? <EyeOff size={16} aria-hidden="true" /> : <Eye size={16} aria-hidden="true" />}
                      </button>
                    </div>
                  </div>
                )}

                {mode === "reset" && (
                  <>
                    <div className="field">
                      <label htmlFor="auth-reset-token" className="field__label">
                        RESET TOKEN
                      </label>
                      <input
                        id="auth-reset-token"
                        type="text"
                        className="input mono"
                        placeholder="Paste token from reset link"
                        value={resetToken}
                        onChange={(e) => setResetToken(e.target.value)}
                        required
                      />
                    </div>
                    <div className="field">
                      <label htmlFor="auth-new-password" className="field__label">
                        NEW PASSWORD
                      </label>
                      <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
                        <input
                          id="auth-new-password"
                          type={showPassword ? "text" : "password"}
                          autoComplete="new-password"
                          className="input"
                          placeholder="Minimum 8 characters"
                          value={newPassword}
                          onChange={(e) => setNewPassword(e.target.value)}
                          style={{ paddingRight: "2.65rem" }}
                          required
                        />
                        <button
                          type="button"
                          aria-label={showPassword ? "Hide password" : "Show password"}
                          onClick={() => setShowPassword((v) => !v)}
                          style={{
                            position: "absolute",
                            right: "0.65rem",
                            background: "none",
                            border: "none",
                            color: "var(--ink-secondary)",
                            cursor: "pointer",
                            display: "inline-flex",
                            padding: "0.2rem",
                          }}
                        >
                          {showPassword ? <EyeOff size={16} aria-hidden="true" /> : <Eye size={16} aria-hidden="true" />}
                        </button>
                      </div>
                    </div>
                  </>
                )}

                <button
                  type="submit"
                  className="btn btn--primary"
                  disabled={submitting}
                  style={{ width: "100%", padding: "0.72rem 1.2rem" }}
                >
                  <span>
                    {submitting
                      ? "Processing…"
                      : mode === "login"
                      ? "Sign In & Open Audit"
                      : mode === "register"
                      ? "Create Account & Continue"
                      : mode === "forgot"
                      ? "Send Password Reset Link"
                      : "Update Password"}
                  </span>
                  <ArrowRight size={14} className="btn__arrow" aria-hidden="true" />
                </button>
              </form>

              {mode === "forgot" && (
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem" }}>
                  <button
                    type="button"
                    className="mono"
                    onClick={() => switchMode("reset")}
                    style={{
                      color: "var(--ink-secondary)",
                      background: "none",
                      border: "none",
                      padding: 0,
                      cursor: "pointer",
                    }}
                  >
                    Already have a reset token?
                  </button>
                  <button
                    type="button"
                    className="mono"
                    onClick={() => switchMode("login")}
                    style={{
                      color: "var(--accent)",
                      background: "none",
                      border: "none",
                      padding: 0,
                      cursor: "pointer",
                    }}
                  >
                    Back to Sign In
                  </button>
                </div>
              )}

              {mode === "reset" && (
                <button
                  type="button"
                  className="mono"
                  onClick={() => switchMode("login")}
                  style={{
                    justifySelf: "start",
                    fontSize: "0.78rem",
                    color: "var(--accent)",
                    background: "none",
                    border: "none",
                    padding: 0,
                    cursor: "pointer",
                  }}
                >
                  Back to Sign In
                </button>
              )}
            </>
          )}
        </motion.div>
      </div>
    </div>
  );
}
