/** Where to go after sign-in: the page in ?next= when it is on this site, else the dashboard. */
export function safeNextPath(next: string | null, origin: string): string {
  const home = "/dashboard";
  if (!next?.startsWith("/")) return home;
  try {
    // Resolved the way the browser will: "/\\evil.example" starts with one slash and still leaves the site.
    const url = new URL(next, origin);
    return url.origin === origin && url.pathname !== "/login" ? url.pathname + url.search + url.hash : home;
  } catch {
    return home;
  }
}

const MESSAGES: Record<string, string> = {
  "auth/user-not-found": "Invalid email or password.",
  "auth/wrong-password": "Invalid email or password.",
  "auth/invalid-credential": "Invalid email or password.",
  "auth/invalid-email": "That does not look like an email address.",
  "auth/email-already-in-use": "An account with this email already exists.",
  "auth/weak-password": "Password must be at least 6 characters.",
  "auth/network-request-failed": "Could not reach the sign-in service. Check your connection and try again.",
  "auth/too-many-requests": "Too many attempts. Wait a few minutes, or reset your password.",
  "auth/user-disabled": "This account has been disabled.",
};

/** A sign-in failure in plain words; null when the person cancelled it themselves. */
export function signInErrorMessage(error: unknown): string | null {
  const code = (error as { code?: string } | null)?.code ?? "";
  if (code === "auth/popup-closed-by-user" || code === "auth/cancelled-popup-request") return null;
  return MESSAGES[code] ?? "Could not sign you in. Please try again.";
}
