"use client";

import { createContext, useContext } from "react";
import type { User } from "firebase/auth";

// Kept apart from AuthProvider so the demo can use the dashboard without loading Firebase.

const AUTH_PRESENCE_COOKIE = "mra_auth";
// Only a hint for where to send people first. At 12 hours it sent signed-in people to the sign-in page every day.
const AUTH_PRESENCE_MAX_AGE_SECONDS = 60 * 60 * 24 * 30;

function cookieFlags(): string {
  const secure = typeof location !== "undefined" && location.protocol === "https:" ? "; Secure" : "";
  return `Path=/; SameSite=Lax${secure}`;
}

export function setAuthPresenceCookie(): void {
  if (typeof document === "undefined") return;
  document.cookie = `${AUTH_PRESENCE_COOKIE}=1; ${cookieFlags()}; Max-Age=${AUTH_PRESENCE_MAX_AGE_SECONDS}`;
}

/** Also the way out when Firebase does not answer: without the hint, /login opens instead of the dashboard. */
export function clearAuthPresenceCookie(): void {
  if (typeof document === "undefined") return;
  document.cookie = `${AUTH_PRESENCE_COOKIE}=; ${cookieFlags()}; Max-Age=0`;
}

export type AuthContextValue = {
  user: User | null;
  loading: boolean;
  getToken: (forceRefresh?: boolean) => Promise<string | null>;
  signInWithGoogle: () => Promise<void>;
  signInWithEmail: (email: string, password: string) => Promise<void>;
  registerWithEmail: (email: string, password: string, displayName: string) => Promise<void>;
  logout: () => Promise<void>;
  /** False for an email-and-password account that has not opened its verification link yet. */
  emailVerified: boolean;
  /** Re-reads the account after the user opened the link; true once the address is confirmed. */
  refreshEmailVerified: () => Promise<boolean>;
  resendVerificationEmail: () => Promise<void>;
};

export const AuthContext = createContext<AuthContextValue | null>(null);

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside <AuthProvider>");
  return ctx;
}
