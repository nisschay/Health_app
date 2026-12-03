"use client";

/** Back to wherever the reader came from in the app (sign-in, an upload in progress); the dashboard otherwise. */
export default function BackLink() {
  return (
    <a
      href="/dashboard"
      className="text-sm text-muted-foreground hover:text-foreground"
      onClick={(e) => {
        let sameSite = false;
        try {
          sameSite = !!document.referrer && new URL(document.referrer).origin === location.origin;
        } catch {}
        if (sameSite && history.length > 1) {
          e.preventDefault();
          history.back();
        }
      }}
    >
      ← Back
    </a>
  );
}
