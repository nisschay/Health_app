"use client";
import { useState } from "react";
import { ChevronRight, Search } from "lucide-react";
import { orderForAttention, type TestSummary } from "@/lib/results";
import { displayTestName, formatDate } from "@/lib/format";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { comparablePrevious } from "./ResultRow";
import StudySummary from "./StudySummary";
import { SectionHead, StatusChip } from "./ui";

/** One result with its previous comparable reading and the lab's range: side by side when wide, stacked on a phone. */
function ReportRow({ test: t, base }: { test: TestSummary; base: string }) {
  const r = t.latest;
  const numeric = r.value !== null;
  const prev = comparablePrevious(t, true);
  return (
    <li className="@container">
      <a
        href={`${base}&test=${encodeURIComponent(t.name)}`}
        className="grid grid-cols-2 items-start gap-x-4 gap-y-3 px-4 py-4 hover:bg-muted/50 focus-visible:-outline-offset-2 focus-visible:outline-2 focus-visible:outline-ring @3xl:grid-cols-[minmax(0,1.4fr)_0.8fr_1fr_1fr_auto] @3xl:px-5"
      >
        <span className="min-w-0">
          <span className="block font-semibold [overflow-wrap:anywhere]">{displayTestName(t.name)}</span>
          <StatusChip
            className="mt-1.5"
            status={r.status}
            numeric={numeric}
            valueText={r.valueText}
            negative={r.negative || (!numeric && r.status === "normal")}
          />
        </span>
        <span className="min-w-0 text-right font-semibold tabular-nums [overflow-wrap:anywhere] @3xl:text-left">
          {r.valueText}
          {r.unit && <span className="ml-1 text-xs font-normal text-muted-foreground">{r.unit}</span>}
        </span>
        <span className="min-w-0 text-sm [overflow-wrap:anywhere]">
          <span className="block text-xs text-muted-foreground">Previous reading</span>
          {prev ? (
            <>
              {prev.valueText} {prev.unit}
              <span className="block text-xs text-muted-foreground">{formatDate(prev.date)}</span>
            </>
          ) : t.previous ? (
            "Different value type or unit"
          ) : (
            "No earlier reading"
          )}
        </span>
        <span className="min-w-0 text-sm [overflow-wrap:anywhere]">
          <span className="block text-xs text-muted-foreground">Lab&apos;s range</span>
          {r.rangeText === "N/A" ? "No range given" : r.rangeText}
        </span>
        <ChevronRight className="hidden size-4 self-center text-primary @3xl:block" aria-hidden="true" />
      </a>
    </li>
  );
}

/** One report: its summary, then every result in it, flagged ones first, with a search. */
export default function ReportResults({ tests, base, ask }: { tests: TestSummary[]; base: string; ask: React.ReactNode }) {
  const [query, setQuery] = useState("");
  const term = query.trim().toLowerCase();
  const matching = orderForAttention(
    tests.filter((t) =>
      [t.name, displayTestName(t.name), t.category, ...t.printedNames].some((n) => n.toLowerCase().includes(term)),
    ),
  );
  return (
    <div className="grid gap-8">
      <div className="grid gap-4">
        <StudySummary tests={tests} base={base} label="Results in this report" />
        {ask}
      </div>
      <section id="all-results" className="scroll-mt-20">
        <SectionHead title="Results in this report" count={matching.length}>
          <div className="relative w-full sm:w-64" role="search">
            <Search className="absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input
              aria-label="Search tests"
              type="text"
              className="pr-14 pl-8"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Find a test"
            />
            {term && (
              <button
                type="button"
                onClick={() => setQuery("")}
                className="absolute top-1/2 right-1 -translate-y-1/2 rounded px-2 py-1 text-xs text-muted-foreground hover:text-foreground"
              >
                Clear
              </button>
            )}
          </div>
        </SectionHead>
        <Card className="gap-0 py-0">
          {matching.length ? (
            <ul className="divide-y">
              {matching.map((t) => (
                <ReportRow key={t.name} test={t} base={base} />
              ))}
            </ul>
          ) : (
            <p className="p-6 text-sm text-muted-foreground">
              No test matches &quot;{query.trim()}&quot;. Try a shorter word, or the name printed on the report.
            </p>
          )}
        </Card>
      </section>
    </div>
  );
}
