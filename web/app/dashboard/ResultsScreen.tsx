"use client";
import { useState } from "react";
import type { AnalysisResponse } from "@/lib/api";
import { type TestSummary } from "@/lib/results";
import { recentAttention } from "@/lib/resultPresentation";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import ResultRow from "./ResultRow";
import AllResults from "./AllResults";
import StudySummary from "./StudySummary";
import ReportsList from "./ReportsList";
import { SectionHead } from "./ui";

const FILTERS = [
  { id: "all", label: "All", match: () => true },
  { id: "critical", label: "Critical", match: (t: TestSummary) => t.latest.status === "critical" },
  { id: "high", label: "Above range", match: (t: TestSummary) => t.latest.status === "high" },
  { id: "low", label: "Below range", match: (t: TestSummary) => t.latest.status === "low" },
  {
    id: "other",
    label: "Other lab flags",
    match: (t: TestSummary) => ["borderline", "detected"].includes(t.latest.status),
  },
];

export default function ResultsScreen({
  analysis,
  tests,
  base,
  ask,
  summaryLabel,
}: {
  summaryLabel?: string;
  analysis: AnalysisResponse;
  tests: TestSummary[];
  base: string;
  ask: React.ReactNode;
}) {
  const [filter, setFilter] = useState("all");
  const attention = recentAttention(tests);
  const filters = FILTERS.filter((f) => f.id === "all" || attention.some(f.match));
  const active = filters.find((f) => f.id === filter) ?? filters[0]!;
  const filtered = attention.filter(active.match);
  return (
    <div className="grid gap-8">
      <div className="grid gap-4">
        <StudySummary tests={tests} base={base} label={summaryLabel} />
        <nav aria-label="On this page" className="flex flex-wrap gap-2">
          {[
            ["#attention", `Needs attention (${attention.length})`],
            ["#all-results", `Find a test (${tests.length})`],
            ["#reports", "Reports"],
          ].map(([href, label]) => (
            <Button key={href} variant="outline" size="sm" className="h-9 rounded-full" asChild>
              <a href={href}>{label}</a>
            </Button>
          ))}
        </nav>
        {ask}
      </div>
      <section id="attention" className="scroll-mt-20">
        <SectionHead title="Needs attention" count={attention.length}>
          {filters.length > 1 && (
            <div role="group" aria-label="Show results" className="flex max-w-full gap-1 overflow-x-auto rounded-lg bg-muted p-1">
              {filters.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  aria-pressed={active.id === f.id}
                  onClick={() => setFilter(f.id)}
                  className="h-9 shrink-0 rounded-md px-3 text-sm whitespace-nowrap text-muted-foreground transition-colors hover:text-foreground aria-pressed:bg-background aria-pressed:text-foreground aria-pressed:shadow-sm"
                >
                  {f.label}{" "}
                  <span className="tabular-nums opacity-70">{attention.filter(f.match).length}</span>
                </button>
              ))}
            </div>
          )}
        </SectionHead>
        <p className="sr-only" role="status">
          Showing {filtered.length} results
        </p>
        <Card className="gap-0 py-0">
          {filtered.length ? (
            <ul className="divide-y">
              {filtered.map((t) => (
                <ResultRow key={t.name} test={t} base={base} />
              ))}
            </ul>
          ) : (
            <p className="p-6 text-sm text-muted-foreground">
              Nothing outside the lab&apos;s range in {tests.length ? "these reports" : "this report"}.
            </p>
          )}
        </Card>
      </section>
      <AllResults tests={tests} base={base} />
      <ReportsList analysis={analysis} base={base} />
    </div>
  );
}
