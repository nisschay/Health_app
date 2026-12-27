"use client";
import type { User } from "firebase/auth";
import { setDemoBackend } from "@/lib/api";
import { AuthContext, type AuthContextValue } from "@/lib/auth-context";
import { DEMO_NAME } from "@/lib/demo/data";
import { demoBackend } from "@/lib/demo/backend";
import DashboardPage from "../dashboard/page";
import { ModeContext } from "../dashboard/mode";

const nothing = async () => undefined;
const demoAuth: AuthContextValue = {
  user: { displayName: DEMO_NAME, email: null, providerData: [] } as unknown as User,
  loading: false,
  emailVerified: true,
  getToken: async () => "demo",
  refreshEmailVerified: async () => true,
  signInWithGoogle: nothing,
  signInWithEmail: nothing,
  registerWithEmail: nothing,
  logout: nothing,
  resendVerificationEmail: nothing,
};
const demoMode = { path: "/demo", demo: true };

/** The real dashboard over made-up data: no Firebase, no server, nothing stored. */
export default function DemoApp() {
  // Before the dashboard's first request, which its effects send before any effect here would run.
  if (typeof window !== "undefined") setDemoBackend(demoBackend);
  return (
    <AuthContext.Provider value={demoAuth}>
      <ModeContext.Provider value={demoMode}>
        <DashboardPage />
      </ModeContext.Provider>
    </AuthContext.Provider>
  );
}
