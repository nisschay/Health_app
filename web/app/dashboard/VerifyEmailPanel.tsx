"use client";
import { useState } from "react";
import { MailCheck } from "lucide-react";
import Brand from "../Brand";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader } from "@/components/ui/card";

type Props = {
  email: string | null;
  onContinue: () => Promise<boolean>;
  onResend: () => Promise<void>;
  onSignOut: () => void;
};

/** Shown instead of the dashboard until an email-and-password account confirms its address. */
export default function VerifyEmailPanel({ email, onContinue, onResend, onSignOut }: Props) {
  const [busy, setBusy] = useState<"continue" | "resend" | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  async function run(kind: "continue" | "resend") {
    setBusy(kind);
    setMessage(null);
    try {
      if (kind === "resend") {
        await onResend();
        setMessage("Sent. The link can take a minute to arrive; check spam too.");
      } else if (!(await onContinue())) {
        setMessage("This address is not confirmed yet. Open the link in the email, then press \"I've confirmed my email\".");
      }
    } catch (err) {
      const text = err instanceof Error ? err.message : "";
      setMessage(
        text.includes("too-many-requests")
          ? "Too many emails sent. Wait a few minutes, then try again."
          : "Something went wrong. Please try again.",
      );
    } finally {
      setBusy(null);
    }
  }

  return (
    <main className="flex min-h-svh flex-col items-center justify-center gap-6 bg-muted/40 p-6">
      <Brand />
      <Card className="w-full max-w-md">
        <CardHeader>
          <MailCheck className="mb-2 size-8 text-muted-foreground" />
          <h1 className="text-xl leading-snug font-medium">Confirm your email</h1>
          <CardDescription>
            We sent a link to <b className="break-all text-foreground">{email ?? "your email address"}</b>. Open it, then come back
            and press &ldquo;I&apos;ve confirmed my email&rdquo;. Your health reports stay locked to you, so we need to know the address works.
          </CardDescription>
        </CardHeader>
        <CardContent className="grid gap-2">
          <Button disabled={busy !== null} onClick={() => void run("continue")}>
            {busy === "continue" ? "Checking…" : "I've confirmed my email"}
          </Button>
          <Button variant="outline" disabled={busy !== null} onClick={() => void run("resend")}>
            {busy === "resend" ? "Sending…" : "Resend the email"}
          </Button>
          {message && (
            <p className="text-sm text-muted-foreground" role="status">
              {message}
            </p>
          )}
        </CardContent>
        <CardFooter>
          <Button variant="link" className="px-0 text-muted-foreground" onClick={onSignOut}>
            Use a different email
          </Button>
        </CardFooter>
      </Card>
    </main>
  );
}
