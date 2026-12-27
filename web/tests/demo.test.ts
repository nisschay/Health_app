import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import { middleware } from "@/middleware";
import { deleteStudy, fetchReportHistory, fetchStudiesDashboard, fetchStudyCombinedReport, sendChatMessage, setDemoBackend } from "@/lib/api";
import { demoBackend } from "@/lib/demo/backend";
import { demoProfiles, demoStudies } from "@/lib/demo/data";
import { summariseTests } from "@/lib/results";

/** Every module a file loads as soon as it loads, following local imports. Dynamic and type-only imports do not count. */
function loadedWith(entry: string, seen = new Set<string>()): Set<string> {
  if (seen.has(entry)) return seen;
  seen.add(entry);
  const source = readFileSync(entry, "utf8");
  for (const [, clause, from] of source.matchAll(/^(?:import|export)\s+([^;]*?from\s+)?["']([^"']+)["']/gm)) {
    if (clause?.startsWith("type ")) continue;
    const base = from!.startsWith("@/") ? resolve(__dirname, "..", from!.slice(2)) : from!.startsWith(".") ? resolve(dirname(entry), from!) : null;
    if (!base) {
      seen.add(from!);
      continue;
    }
    for (const file of [base, `${base}.ts`, `${base}.tsx`]) {
      try {
        readFileSync(file);
        loadedWith(file, seen);
        break;
      } catch {}
    }
  }
  return seen;
}

describe("the demo", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("opens without an account", () => {
    expect(middleware(new NextRequest("https://labtrail.example/demo")).headers.get("location")).toBeNull();
  });

  it("does not load Firebase", () => {
    const modules = [...loadedWith(resolve(__dirname, "../app/demo/page.tsx")), ...loadedWith(resolve(__dirname, "../app/layout.tsx"))];
    expect(modules.some((m) => m.endsWith("app/dashboard/page.tsx"))).toBe(true);
    expect(modules.filter((m) => /firebase|AuthProvider/i.test(m))).toEqual([]);
  });

  it("answers everything in the browser, with no token and no network", async () => {
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);
    setDemoBackend(demoBackend);
    const summary = await fetchStudiesDashboard();
    expect(await fetchReportHistory()).toEqual([]);
    for (const study of summary.profiles.flatMap((p) => p.studies)) {
      const report = await fetchStudyCombinedReport(study.id);
      expect(new Set(report.records.map((r) => r.Source_Filename)).size).toBe(study.report_count);
      const { answer } = await sendChatMessage({ studyId: study.id, question: "Which results need attention?", history: [], sessionId: "s" });
      expect(answer).toContain("without AI");
    }
    await expect(deleteStudy(demoStudies[0]!.id)).rejects.toThrow(/account/);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("is labelled as made up wherever it is shown", () => {
    for (const p of demoProfiles) expect(p.full_name).toMatch(/Sample/);
    for (const r of demoStudies.flatMap((s) => s.records)) expect(r.Lab_Name).toMatch(/^Sample/);
  });

  it("shows results on both sides of the range, and trends to look at", () => {
    const tests = demoStudies.flatMap((s) => summariseTests(s.records));
    const verdicts = new Set(tests.map((t) => t.verdict));
    expect(["better", "worse", "back-in-range"].every((v) => verdicts.has(v as never))).toBe(true);
    expect(tests.some((t) => t.readings.length >= 5)).toBe(true);
    // Every reading typed in the data is shown: one with a mistyped visit date would drop out silently.
    expect(demoStudies.map((d) => d.records.length)).toEqual([16, 56]);
  });
});
