"use client";

import { useAuth } from "@/lib/auth-context";
import { ThemePicker } from "./ThemePicker";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useState } from "react";
import { deleteUser } from "firebase/auth";
import { auth } from "@/lib/firebase";
import { deleteMyAccount, downloadMyData } from "@/lib/api";

type Props = {
  runWithTokenRetry: <T>(operation: () => Promise<T>) => Promise<T>;
  onAccountDeleted: () => void;
};

const CONFIRM_WORD = "DELETE";

/** Download everything stored about you, or delete it. */
export default function AccountScreen({
  runWithTokenRetry,
  onAccountDeleted,
}: Props) {
  const { user, logout } = useAuth();
  const [busy, setBusy] = useState<"export" | "delete" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [typed, setTyped] = useState("");

  async function handleDownload() {
    setBusy("export");
    setError(null);
    try {
      const blob = await runWithTokenRetry(() => downloadMyData());
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "my-health-data.json";
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not prepare the download.",
      );
    } finally {
      setBusy(null);
    }
  }

  async function handleDelete() {
    setBusy("delete");
    setError(null);
    try {
      await runWithTokenRetry(() => deleteMyAccount());
      // The server removed the data and the login. This is only a fallback if it could not remove the login.
      if (auth.currentUser)
        await deleteUser(auth.currentUser).catch(() => undefined);
      onAccountDeleted();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "We could not confirm the deletion. Reload this page to see what is still there, then try again.",
      );
      setBusy(null);
    }
  }

  return (
    <div className="mx-auto grid max-w-2xl gap-6">
      <div>
        <h1 className="text-3xl font-semibold tracking-tight">Account and data</h1>
        <p className="mt-1 text-muted-foreground">Your sign-in, how the app looks, and everything stored about you.</p>
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Sign-in</CardTitle>
          <CardDescription>
            Signed in with {user?.providerData.some((p) => p.providerId === "google.com") ? "Google" : "email and password"}
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap items-center justify-between gap-3 text-sm">
          <div className="min-w-0">
            <p className="font-medium">{user?.displayName}</p>
            <p className="break-all text-muted-foreground">{user?.email}</p>
          </div>
          <Button variant="outline" onClick={() => void logout()}>
            Sign out
          </Button>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>Appearance</CardTitle>
        </CardHeader>
        <CardContent>
          <ThemePicker />
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>Data and privacy</CardTitle>
          <CardDescription>Everything stored about you: every person, report, result and saved analysis.</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm">Download a copy as one file.</p>
            <Button variant="outline" disabled={busy !== null} onClick={() => void handleDownload()}>
              {busy === "export" ? "Preparing…" : "Download my data (.json)"}
            </Button>
          </div>
          {!confirming && (
            <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
              <p className="text-sm">
                Delete your account and everything in it. <span className="text-muted-foreground">This cannot be undone.</span>
              </p>
              <Button variant="destructive" disabled={busy !== null} onClick={() => setConfirming(true)}>
                Delete my account
              </Button>
            </div>
          )}
          {confirming && (
            <div className="grid gap-3 rounded-lg border border-destructive/40 bg-destructive/5 p-4">
              <Label htmlFor="confirm-delete" className="block leading-relaxed font-normal">
                This permanently deletes every report, result, study, person and saved analysis. Type{" "}
                <b>{CONFIRM_WORD}</b> to confirm.
              </Label>
              <div className="flex flex-wrap gap-2">
                <Input
                  id="confirm-delete"
                  autoFocus
                  className="w-40"
                  value={typed}
                  onChange={(e) => setTyped(e.target.value)}
                  autoComplete="off"
                />
                <Button variant="destructive" disabled={typed !== CONFIRM_WORD || busy !== null} onClick={() => void handleDelete()}>
                  {busy === "delete" ? "Deleting…" : "Delete everything"}
                </Button>
                <Button
                  variant="ghost"
                  disabled={busy !== null}
                  onClick={() => {
                    setConfirming(false);
                    setTyped("");
                  }}
                >
                  Cancel
                </Button>
              </div>
            </div>
          )}
          {error && (
            <p className="text-sm text-destructive" role="alert">
              {error}
            </p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
