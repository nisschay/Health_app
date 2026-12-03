"use client";
import Brand from "../Brand";
import { Eye, EyeOff } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

import { useState, useEffect, useRef } from "react";
import { sendPasswordResetEmail } from "firebase/auth";
import { auth } from "@/lib/firebase";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth-context";

/** Where the middleware sent the user from, if it is a path on this site; else the dashboard. */
function pathAfterLogin(): string {
  const next = new URLSearchParams(window.location.search).get("next");
  return next && next.startsWith("/") && !next.startsWith("//")
    ? next
    : "/dashboard";
}

export default function LoginPage() {
  const {
    user,
    loading,
    signInWithGoogle,
    signInWithEmail,
    registerWithEmail,
  } = useAuth();
  const router = useRouter();

  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [isPending, setIsPending] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const displayNameInputRef = useRef<HTMLInputElement>(null);
  const emailInputRef = useRef<HTMLInputElement>(null);
  const passwordInputRef = useRef<HTMLInputElement>(null);

  // While a form submit runs, it redirects itself when done: sign-up must save the name and sync it first,
  // or the dashboard loads the profile under the email-made placeholder.
  useEffect(() => {
    if (!loading && user && !isPending) {
      router.replace(pathAfterLogin());
    }
  }, [user, loading, router, isPending]);

  function handleModeChange(nextMode: "login" | "register") {
    setMode(nextMode);
    setDisplayName("");
    setPassword("");
    setInfo(null);
    setError(null);
    setShowPassword(false);
  }

  async function handleEmailSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setIsPending(true);
    try {
      if (mode === "login") {
        await signInWithEmail(
          emailInputRef.current?.value || email,
          passwordInputRef.current?.value || password,
        );
      } else {
        if (!displayName.trim()) {
          setError("Please enter your full name.");
          setIsPending(false);
          return;
        }
        await registerWithEmail(email, password, displayName);
      }
      router.replace(pathAfterLogin());
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Authentication failed.";
      // Surface friendly messages
      if (
        msg.includes("user-not-found") ||
        msg.includes("wrong-password") ||
        msg.includes("invalid-credential")
      ) {
        setError("Invalid email or password.");
      } else if (msg.includes("email-already-in-use")) {
        setError("An account with this email already exists.");
      } else if (msg.includes("weak-password")) {
        setError("Password must be at least 6 characters.");
      } else {
        setError(msg);
      }
    } finally {
      setIsPending(false);
    }
  }

  async function handleGoogle() {
    setError(null);
    setIsPending(true);
    try {
      await signInWithGoogle();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Google sign-in failed.";
      if (!msg.includes("popup-closed")) {
        setError(msg);
      }
    } finally {
      setIsPending(false);
    }
  }

  if (loading) {
    return <main className="flex min-h-svh items-center justify-center text-muted-foreground">Loading…</main>;
  }

  return (
    <main className="grid min-h-svh lg:grid-cols-2">
      <section className="hidden flex-col justify-between bg-muted/50 p-10 lg:flex" aria-hidden="true">
        <Brand />
        <div className="grid max-w-md gap-6">
          <h2 className="text-4xl font-semibold tracking-tight">Follow your family&apos;s lab results over time.</h2>
          <p className="text-lg text-muted-foreground">
            Add the PDF from the lab. See what is outside the normal range, how it has changed, and what to ask the
            doctor.
          </p>
          <Card className="max-w-sm gap-2">
            <p className="px-6 text-xs font-medium text-muted-foreground">Example</p>
            <CardContent className="flex items-center justify-between gap-4">
              <div>
                <div className="font-medium">Average blood sugar</div>
                <div className="text-xs text-muted-foreground">HbA1c · down 0.3 since 2 Nov</div>
              </div>
              <div className="text-right">
                <div className="text-xl font-semibold tabular-nums">7.9 %</div>
                <div className="text-xs font-medium text-amber-700">High</div>
              </div>
            </CardContent>
          </Card>
          <ul className="grid gap-2 text-sm text-muted-foreground">
            <li>· Keep reports for parents, partner and children in one place</li>
            <li>· See each test over time, against the lab&apos;s own range</li>
            <li>· Your reports stay yours. Download or delete them at any time</li>
          </ul>
        </div>
        <p className="text-xs text-muted-foreground">Not medical advice.</p>
      </section>

      <section className="flex flex-col items-center justify-center gap-6 p-6">
        <div className="grid justify-items-center gap-2 text-center lg:hidden">
          <Brand />
          <p className="max-w-xs text-sm text-muted-foreground">Follow your family&apos;s lab results over time.</p>
        </div>
        <Card className="w-full max-w-sm">
          <CardHeader>
            <h1 className="text-xl leading-snug font-medium">{mode === "login" ? "Welcome back" : "Create your account"}</h1>
            <CardDescription>
              {mode === "login" ? "Sign in to see your family's reports." : "It takes less than a minute."}
            </CardDescription>
          </CardHeader>
          <CardContent className="grid gap-4">
            <div className="grid grid-cols-2 gap-1 rounded-lg bg-muted p-1" role="group" aria-label="Sign in or create an account">
              {(["login", "register"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  aria-pressed={mode === m}
                  onClick={() => handleModeChange(m)}
                  className="h-8 rounded-md text-sm text-muted-foreground aria-pressed:bg-background aria-pressed:text-foreground aria-pressed:shadow-sm"
                >
                  {m === "login" ? "Sign in" : "Create account"}
                </button>
              ))}
            </div>
            <Button variant="outline" disabled={isPending} onClick={handleGoogle} type="button">
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path fill="#4285F4" d="M22.6 12.2c0-.8-.1-1.5-.2-2.2H12v4.2h5.9a5 5 0 0 1-2.2 3.3v2.7h3.6c2.1-1.9 3.3-4.8 3.3-8Z" />
                <path fill="#34A853" d="M12 23c3 0 5.5-1 7.3-2.7l-3.6-2.8c-1 .7-2.2 1.1-3.7 1.1-2.9 0-5.3-1.9-6.2-4.5H2.1v2.9A11 11 0 0 0 12 23Z" />
                <path fill="#FBBC05" d="M5.8 14.1a6.6 6.6 0 0 1 0-4.2V7H2.1a11 11 0 0 0 0 10l3.7-2.9Z" />
                <path fill="#EA4335" d="M12 5.4c1.6 0 3.1.6 4.2 1.7l3.2-3.2A11 11 0 0 0 2.1 7l3.7 2.9C6.7 7.3 9.1 5.4 12 5.4Z" />
              </svg>
              Continue with Google
            </Button>
            <div className="flex items-center gap-3 text-xs text-muted-foreground">
              <span className="h-px flex-1 bg-border" />
              or use your email
              <span className="h-px flex-1 bg-border" />
            </div>
            <form autoComplete="on" className="grid gap-4" onSubmit={handleEmailSubmit}>
              {mode === "register" && (
                <div className="grid gap-2">
                  <Label htmlFor="name">Full name</Label>
                  <Input
                    id="name"
                    autoComplete="name"
                    disabled={isPending}
                    name="name"
                    ref={displayNameInputRef}
                    required
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                  />
                </div>
              )}
              <div className="grid gap-2">
                <Label htmlFor="email">Email</Label>
                <Input
                  id="email"
                  autoComplete={mode === "login" ? "username" : "email"}
                  disabled={isPending}
                  name={mode === "login" ? "username" : "email"}
                  placeholder="you@example.com"
                  ref={emailInputRef}
                  required
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <div className="flex items-center justify-between">
                  <Label htmlFor="password">Password</Label>
                  {mode === "login" && (
                    <button
                      className="text-xs text-muted-foreground underline-offset-4 hover:underline"
                      onClick={async () => {
                        setError(null);
                        if (!emailInputRef.current?.value) {
                          setError("Enter your email first, then press Forgot password.");
                          return;
                        }
                        setIsPending(true);
                        try {
                          await sendPasswordResetEmail(auth, emailInputRef.current.value);
                          setInfo(
                            "If an account uses this email, a reset link is on its way. Check your inbox and spam folder.",
                          );
                        } catch {
                          setError("We could not send the reset email. Please try again.");
                        } finally {
                          setIsPending(false);
                        }
                      }}
                      disabled={isPending}
                      type="button"
                    >
                      Forgot password?
                    </button>
                  )}
                </div>
                <div className="relative">
                  <Input
                    id="password"
                    className="pr-11"
                    autoComplete={mode === "login" ? "current-password" : "new-password"}
                    disabled={isPending}
                    minLength={6}
                    name={mode === "login" ? "password" : "new-password"}
                    ref={passwordInputRef}
                    required
                    type={showPassword ? "text" : "password"}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                  />
                  <button
                    className="absolute top-1/2 right-0 flex size-11 -translate-y-1/2 items-center justify-center text-muted-foreground hover:text-foreground"
                    disabled={isPending}
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    onClick={(e) => {
                      e.preventDefault();
                      setShowPassword((prev) => !prev);
                    }}
                    type="button"
                  >
                    {showPassword ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
                  </button>
                </div>
              </div>
              {error && (
                <p className="text-sm text-destructive" role="alert">
                  {error}
                </p>
              )}
              {info && (
                <p className="text-sm text-muted-foreground" role="status">
                  {info}
                </p>
              )}
              <Button disabled={isPending} type="submit">
                {isPending ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
              </Button>
            </form>
          </CardContent>
        </Card>
        <p className="text-xs text-muted-foreground">
          Not medical advice.{" "}
          <Link className="underline underline-offset-4" href="/privacy">
            How your data is handled
          </Link>
        </p>
      </section>
    </main>
  );
}
