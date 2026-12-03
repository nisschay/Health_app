"use client";
import { useState } from "react";
import { ChevronRight, Search } from "lucide-react";
import { groupByCategory, type TestSummary } from "@/lib/results";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import ResultRow from "./ResultRow";
import { SectionHead } from "./ui";

export default function AllResults({ tests, base }: { tests: TestSummary[]; base: string }) {
  const [query, setQuery] = useState("");
  const groups = groupByCategory(
    tests.filter((t) =>
      [t.name, t.category, ...t.printedNames].some((n) => n.toLowerCase().includes(query.toLowerCase())),
    ),
  ).sort((a, b) => b.attention - a.attention || a.category.localeCompare(b.category));
  return (
    <section id="all-results" className="scroll-mt-20">
      <SectionHead title="All results" count={tests.length}>
        <div className="relative w-full sm:w-64">
          <Search className="absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            aria-label="Search tests"
            type="search"
            className="pl-8"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Find a test"
          />
        </div>
      </SectionHead>
      <Card className="gap-0 py-0">
        <div className="divide-y">
          {groups.map((g, i) => (
            <Collapsible key={`${g.category}-${query}`} defaultOpen={!!query || i === 0}>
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
          {!groups.length && (
            <p className="p-6 text-sm text-muted-foreground">No test matches &quot;{query}&quot;. Try a shorter word.</p>
          )}
        </div>
      </Card>
    </section>
  );
}
