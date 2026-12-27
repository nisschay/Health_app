import { describe, expect, it } from "vitest";
import { NextRequest } from "next/server";
import { middleware } from "@/middleware";
import { safeNextPath, signInErrorMessage } from "@/lib/signIn";

const ORIGIN = "https://labtrail.example";
const goesTo = (path: string, signedIn: boolean) =>
  middleware(new NextRequest(ORIGIN + path, { headers: signedIn ? { cookie: "mra_auth=1" } : {} })).headers.get("location")?.replace(ORIGIN, "");

describe("where sign-in sends people", () => {
  it("returns to the page they came from", () => {
    expect(safeNextPath("/dashboard?study=1&test=HbA1c", ORIGIN)).toBe("/dashboard?study=1&test=HbA1c");
    expect(safeNextPath(null, ORIGIN)).toBe("/dashboard");
  });
  it.each(["//evil.example", "/\\evil.example/x", "/\t/evil.example", "https://evil.example", "javascript:alert(1)", "/login?next=/login"])(
    "never leaves the site: %s",
    (next) => expect(safeNextPath(next, ORIGIN)).toBe("/dashboard"),
  );
  it("keeps the study and test in the link through sign-in", () =>
    expect(goesTo("/dashboard?study=1&test=x", false)).toBe(`/login?next=${encodeURIComponent("/dashboard?study=1&test=x")}`));
  it("opens the site without waiting for Firebase", () => {
    expect(goesTo("/", false)).toBe("/login");
    expect(goesTo("/", true)).toBe("/dashboard");
  });
});

describe("sign-in errors", () => {
  it.each([
    ["auth/invalid-credential", /email or password/i],
    ["auth/network-request-failed", /connection/i],
    ["auth/too-many-requests", /too many/i],
    ["auth/something-new", /could not sign you in/i],
  ])("%s is explained in plain words", (code, words) => {
    const message = signInErrorMessage(Object.assign(new Error(`Firebase: Error (${code}).`), { code }));
    expect(message).toMatch(words);
    expect(message).not.toMatch(/firebase|auth\//i);
  });
  it("says nothing when the person closed the Google window themselves", () =>
    expect(signInErrorMessage(Object.assign(new Error("x"), { code: "auth/popup-closed-by-user" }))).toBeNull());
});
