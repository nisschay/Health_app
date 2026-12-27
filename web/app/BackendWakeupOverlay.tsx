"use client";

import { useEffect, useState } from "react";
import { Loader2, X } from "lucide-react";
import { getDirectApiBaseUrl, getPublicApiBaseUrl } from "@/lib/apiBaseUrl";

const POLL_INTERVAL_MS = 5_000;
const REQUEST_TIMEOUT_MS = 4_000;

type Health = { status?: string; database?: string };
type Waking = "backend" | "database" | null;

function healthUrl(): string | null {
  const publicBase = getPublicApiBaseUrl();
  const base = (publicBase.startsWith("/") ? getDirectApiBaseUrl() : publicBase).replace(/\/$/, "");
  return base ? `${base}/health` : null;
}

async function probe(url: string): Promise<Waking> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(url, { cache: "no-store", signal: controller.signal });
    if (!response.ok) return "backend";
    const body = (await response.json()) as Health;
    return body.database === "ok" ? null : "database";
  } catch {
    return "backend";
  } finally {
    window.clearTimeout(timeout);
  }
}

/** A small, dismissible pill. It never blocks the page; the backend decides when it is ready. */
export default function BackendWakeupOverlay() {
  const [waking, setWaking] = useState<Waking>(null);
  const [dismissed, setDismissed] = useState(false);
  const [long, setLong] = useState(false);

  useEffect(() => {
    const url = healthUrl();
    if (!url) return;

    let active = true;
    let timer: number | null = null;
    const started = Date.now();

    const tick = async () => {
      const result = await probe(url);
      if (!active) return;
      setWaking(result);
      setLong(Date.now() - started > 120_000);
      if (result) timer = window.setTimeout(tick, POLL_INTERVAL_MS);
    };

    void tick();
    return () => {
      active = false;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, []);

  if (!waking || dismissed) return null;

  return (
    <div
      className="fixed bottom-[max(1rem,env(safe-area-inset-bottom))] left-1/2 z-50 flex w-max max-w-[calc(100vw-2rem)] -translate-x-1/2 items-center gap-3 rounded-full border bg-popover py-1 pr-1 pl-4 text-sm shadow-lg"
      role="status"
      aria-live="polite"
    >
      <Loader2 className="size-4 animate-spin text-muted-foreground" aria-hidden="true" />
      <span>{long ? "The server is still not answering. We keep checking." : "Waking up the server. This can take a minute."}</span>
      <button
        type="button"
        className="flex size-9 shrink-0 items-center justify-center rounded-full text-muted-foreground hover:bg-muted"
        aria-label="Dismiss"
        onClick={() => setDismissed(true)}
      >
        <X className="size-4" />
      </button>
    </div>
  );
}
