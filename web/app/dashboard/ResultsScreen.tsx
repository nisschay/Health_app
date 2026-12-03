"use client";
import { useState } from "react";
import type { AnalysisResponse } from "@/lib/api";
import { type TestSummary } from "@/lib/results";
import { recentAttention } from "@/lib/resultPresentation";
import { Card } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import ResultRow from "./ResultRow";
import AllResults from "./AllResults";
import StudySummary from "./StudySummary";
import ReportsList from "./ReportsList";
import { SectionHead } from "./ui";

export default function ResultsScreen({
  analysis,
  tests,
  base,
  ask,
}: {
  analysis: AnalysisResponse;
  tests: TestSummary[];
  base: string;
  ask: React.ReactNode;
}) {
  const [filter, setFilter] = useState("all");
  const attention = recentAttention(tests);
  const filtered = attention.filter((t) => filter === "all" || t.latest.status === filter);
  const filters = ["all", "critical", "high", "low"].filter(
    (f) => f === "all" || attention.some((t) => t.latest.status === f),
  );
  return (
    <div className="grid gap-10">
      <div className="grid gap-4">
        <StudySummary tests={tests} base={base} />
        {ask}
      </div>
      <section id="attention" className="scroll-mt-20">
        <SectionHead title="Needs attention" count={attention.length}>
          {filters.length > 1 && (
            <Tabs value={filter} onValueChange={setFilter}>
              <TabsList>
                {filters.map((f) => (
                  <TabsTrigger key={f} value={f}>
                    {f[0]!.toUpperCase() + f.slice(1)}{" "}
                    <span className="text-muted-foreground tabular-nums">
                      {f === "all" ? attention.length : attention.filter((t) => t.latest.status === f).length}
                    </span>
                  </TabsTrigger>
                ))}
              </TabsList>
            </Tabs>
          )}
        </SectionHead>
        <Card className="py-0">
          {filtered.length ? (
            <ul className="divide-y">
              {filtered.map((t) => (
                <ResultRow key={t.name} test={t} base={base} />
              ))}
            </ul>
          ) : (
            <p className="p-6 text-sm text-muted-foreground">
              No {filter === "all" ? "results outside range" : `${filter} results`}.
            </p>
          )}
        </Card>
      </section>
      <AllResults tests={tests} base={base} />
      <ReportsList analysis={analysis} />
    </div>
  );
}
