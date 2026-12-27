import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AuthError, createStudy, fetchProfiles, renameStudy, setAuthTokenProvider } from "../lib/api";

const originalFetch = globalThis.fetch;
const never = () => new Promise<never>(() => undefined);
/** Like the browser's fetch: hangs until its signal aborts. */
const hangs = (_url: unknown, init?: RequestInit) =>
  new Promise<Response>((_, reject) => init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError"))));

async function after<T>(ms: number, promise: Promise<T>) {
  const seen = { state: "waiting", value: undefined as unknown };
  promise.then((v) => Object.assign(seen, { state: "ok", value: v }), (e) => Object.assign(seen, { state: "failed", value: e }));
  for (let t = 0; t < ms; t += 1000) await vi.advanceTimersByTimeAsync(1000);
  return seen;
}

describe("a server that is asleep, slow or down", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    setAuthTokenProvider(async () => "token");
  });
  afterEach(() => {
    vi.useRealTimers();
    globalThis.fetch = originalFetch;
  });

  it("keeps a read going while the server wakes up, then shows the data", async () => {
    const start = Date.now();
    globalThis.fetch = vi.fn(async () => {
      if (Date.now() - start < 30_000) return new Response("<html>starting", { status: 503 });
      return new Response("[]", { status: 200 });
    }) as typeof fetch;
    expect(await after(45_000, fetchProfiles())).toMatchObject({ state: "ok", value: [] });
  });

  it("gives up on a server that never answers, in words a person can use", async () => {
    globalThis.fetch = vi.fn(hangs) as unknown as typeof fetch;
    const seen = await after(120_000, fetchProfiles());
    expect(seen.state).toBe("failed");
    expect((seen.value as Error).message).toMatch(/server is not answering/i);
  });

  it("never says Failed to fetch", async () => {
    globalThis.fetch = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    }) as typeof fetch;
    const seen = await after(120_000, fetchProfiles());
    expect((seen.value as Error).message).toMatch(/server is not answering/i);
    const write = await after(1_000, renameStudy("s", "n"));
    expect((write.value as Error).message).toMatch(/could not reach the server/i);
  });

  it("does not repeat a change, or a read the server answered with its own error", async () => {
    const fetch = vi.fn(async () => new Response("{}", { status: 503 }));
    globalThis.fetch = fetch as unknown as typeof globalThis.fetch;
    await after(5_000, createStudy({ profile_id: "p", name: "n" }));
    expect(fetch).toHaveBeenCalledTimes(1);
    const broken = vi.fn(async () => new Response(JSON.stringify({ detail: "Quote reference 1" }), { status: 500 }));
    globalThis.fetch = broken as unknown as typeof globalThis.fetch;
    expect(await after(5_000, fetchProfiles())).toMatchObject({ state: "failed", value: { message: "Quote reference 1" } });
    expect(broken).toHaveBeenCalledTimes(2); // the proxy, then the API directly; then it stops
  });

  it("does not wait forever for a sign-in token, or treat that as signed out", async () => {
    setAuthTokenProvider(never);
    const seen = await after(40_000, fetchProfiles());
    expect(seen.state).toBe("failed");
    expect(seen.value).not.toBeInstanceOf(AuthError);
  });

  it("explains a rejected form instead of showing [object Object]", async () => {
    globalThis.fetch = vi.fn(async () => new Response(JSON.stringify({ detail: [{ msg: "String too long" }] }), { status: 422 })) as typeof fetch;
    const seen = await after(1_000, renameStudy("s", "n"));
    expect((seen.value as Error).message).toBe("String too long");
  });
});
