"use client";
import { useState } from "react";
import { ChevronRight, Search } from "lucide-react";
import { groupByCategory, orderForAttention, type TestSummary } from "@/lib/results";
import { displayTestName } from "@/lib/format";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import ResultRow from "./ResultRow";
import { SectionHead } from "./ui";

export default function AllResults({ tests, base, report = false }: { tests: TestSummary[]; base: string; report?: boolean }) {
  const [query, setQuery] = useState("");
  // Which categories are open. While searching, every category with a match is open instead.
  const [open, setOpen] = useState<Set<string>>(() => new Set());
  const term = query.trim().toLowerCase();
  const matching = tests.filter((t) =>
    [t.name, displayTestName(t.name), t.category, ...t.printedNames].some((n) =>
      n.toLowerCase().includes(term),
    ),
  );
  const groups = report ? [] : groupByCategory(matching)
    .sort((a, b) => b.attention - a.attention || a.category.localeCompare(b.category));
  const searching = term.length > 0;
  const firstOpen = !searching && open.size === 0 ? groups[0]?.category : undefined;
  return (
    <section id="all-results" className="scroll-mt-20">
      <SectionHead title="All results" count={matching.length}>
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
          {searching && (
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
        {report && matching.length > 0 && (
          <ul className="divide-y">
            {orderForAttention(matching).map((test) => (
              <ResultRow key={test.name} test={test} base={base} report />
            ))}
          </ul>
        )}
        <div className="divide-y">
          {groups.map((g) => (
            <Collapsible
              key={g.category}
              open={searching || open.has(g.category) || g.category === firstOpen}
              onOpenChange={(o) =>
                setOpen((prev) => {
                  const next = new Set(prev.size || !firstOpen ? prev : [firstOpen]);
                  if (o) next.add(g.category);
                  else next.delete(g.category);
                  return next;
                })
              }
            >
              <CollapsibleTrigger className="group flex w-full items-center gap-3 px-4 py-3 text-left hover:bg-muted/50 md:px-6">
                <ChevronRight className="size-4 text-muted-foreground transition-transform group-data-[state=open]:rotate-90" />
                <span className="font-medium">{g.category}</span>
                <span className="text-sm text-muted-foreground">
                  {g.tests.length} {g.tests.length === 1 ? "test" : "tests"}
                </span>
                <span className="ml-auto">
                  {(() => {
                    const critical = g.tests.filter((t) => t.latest.status === "critical").length;
                    const inRange = g.tests.filter((t) => t.latest.status === "normal").length;
                    if (g.attention)
                      return (
                        <Badge
                          variant="outline"
                          className={
                            critical
                              ? "border-red-300 bg-red-50 text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-300"
                              : "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-300"
                          }
                        >
                          {[critical && `${critical} critical`, g.attention - critical && `${g.attention - critical} outside range`]
                            .filter(Boolean)
                            .join(" · ")}
                        </Badge>
                      );
                    return (
                      <span className="text-sm text-muted-foreground">
                        {inRange === g.tests.length
                          ? "All in range"
                          : `${inRange} in range · ${g.tests.length - inRange} no range to compare`}
                      </span>
                    );
                  })()}
                </span>
              </CollapsibleTrigger>
              <CollapsibleContent>
                <ul className="divide-y border-t bg-muted/20">
                  {[...g.tests]
                    .sort(
                      (a, b) =>
                        Number(b.latest.status === "critical") - Number(a.latest.status === "critical") ||
                        Number(b.needsAttention) - Number(a.needsAttention) ||
                        a.name.localeCompare(b.name),
                    )
                    .map((t) => (
                      <ResultRow test={t} key={t.name} base={base} compact />
                    ))}
                </ul>
              </CollapsibleContent>
            </Collapsible>
          ))}
          {!matching.length && (
            <p className="p-6 text-sm text-muted-foreground">
              {searching
                ? `No test matches "${query.trim()}". Try a shorter word, or the name printed on the report.`
                : "No results were read from these reports."}
            </p>
          )}
        </div>
      </Card>
    </section>
  );
}
