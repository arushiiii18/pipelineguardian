import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import {
  confirmPasswordReset,
  fetchAuthConfig,
  fetchCurrentUser,
  getDefaultApiUrl,
  loginWithEmail,
  logoutSession,
  registerWithEmail,
  requestPasswordReset,
  savePreferredApiUrl,
} from "../api/auditClient";
import type { AuthConfig, AuthUser } from "../types/audit";

const TOKEN_STORAGE_KEY = "pg_auth_token";

interface AuthContextValue {
  user: AuthUser | null;
  token: string | null;
  authLoading: boolean;
  authConfig: AuthConfig | null;
  apiUrl: string;
  setApiUrl: (url: string) => void;
  refreshAuthConfig: (overrideUrl?: string) => Promise<AuthConfig | null>;
  signIn: (email: string, password: string) => Promise<AuthUser>;
  signUp: (params: { email: string; password: string; fullName?: string }) => Promise<AuthUser>;
  signOut: () => Promise<void>;
  invalidateSession: () => void;
  requestReset: (email: string) => Promise<{ message: string; email_sent: boolean }>;
  completeReset: (token: string, newPassword: string) => Promise<string>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

function readStoredToken(): string | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(TOKEN_STORAGE_KEY);
    return raw && raw.trim() ? raw.trim() : null;
  } catch {
    return null;
  }
}

function writeStoredToken(token: string | null): void {
  if (typeof window === "undefined") return;
  try {
    if (token) {
      window.localStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      window.localStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [apiUrl, setApiUrlState] = useState<string>(getDefaultApiUrl);
  const [token, setToken] = useState<string | null>(readStoredToken);
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authLoading, setAuthLoading] = useState<boolean>(() => Boolean(readStoredToken()));
  const [authConfig, setAuthConfig] = useState<AuthConfig | null>(null);

  const setApiUrl = useCallback((nextUrl: string) => {
    setApiUrlState(nextUrl);
    savePreferredApiUrl(nextUrl);
  }, []);

  const refreshAuthConfig = useCallback(
    async (overrideUrl?: string) => {
      const cfg = await fetchAuthConfig(overrideUrl ?? apiUrl);
      setAuthConfig(cfg);
      return cfg;
    },
    [apiUrl]
  );

  const invalidateSession = useCallback(() => {
    writeStoredToken(null);
    setToken(null);
    setUser(null);
  }, []);

  useEffect(() => {
    let active = true;
    refreshAuthConfig(apiUrl);

    const existingToken = readStoredToken();
    if (!existingToken) {
      setAuthLoading(false);
      setUser(null);
      return () => {
        active = false;
      };
    }

    setAuthLoading(true);
    fetchCurrentUser(apiUrl, existingToken)
      .then((verifiedUser) => {
        if (!active) return;
        setToken(existingToken);
        setUser(verifiedUser);
      })
      .catch(() => {
        if (!active) return;
        writeStoredToken(null);
        setToken(null);
        setUser(null);
      })
      .finally(() => {
        if (active) setAuthLoading(false);
      });

    return () => {
      active = false;
    };
  }, [apiUrl, refreshAuthConfig]);

  const signIn = useCallback(
    async (email: string, password: string): Promise<AuthUser> => {
      const session = await loginWithEmail(apiUrl, { email, password });
      writeStoredToken(session.access_token);
      setToken(session.access_token);
      setUser(session.user);
      return session.user;
    },
    [apiUrl]
  );

  const signUp = useCallback(
    async (params: { email: string; password: string; fullName?: string }): Promise<AuthUser> => {
      const session = await registerWithEmail(apiUrl, {
        email: params.email,
        password: params.password,
        full_name: params.fullName,
      });
      writeStoredToken(session.access_token);
      setToken(session.access_token);
      setUser(session.user);
      return session.user;
    },
    [apiUrl]
  );

  const signOut = useCallback(async () => {
    const activeToken = token;
    invalidateSession();
    if (activeToken) {
      await logoutSession(apiUrl, activeToken);
    }
  }, [apiUrl, invalidateSession, token]);

  const requestReset = useCallback(
    async (email: string) => {
      const res = await requestPasswordReset(apiUrl, email);
      return { message: res.message, email_sent: res.email_sent };
    },
    [apiUrl]
  );

  const completeReset = useCallback(
    async (resetToken: string, newPassword: string) => {
      const res = await confirmPasswordReset(apiUrl, {
        token: resetToken,
        new_password: newPassword,
      });
      return res.message;
    },
    [apiUrl]
  );

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      token,
      authLoading,
      authConfig,
      apiUrl,
      setApiUrl,
      refreshAuthConfig,
      signIn,
      signUp,
      signOut,
      invalidateSession,
      requestReset,
      completeReset,
    }),
    [
      user,
      token,
      authLoading,
      authConfig,
      apiUrl,
      setApiUrl,
      refreshAuthConfig,
      signIn,
      signUp,
      signOut,
      invalidateSession,
      requestReset,
      completeReset,
    ]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
