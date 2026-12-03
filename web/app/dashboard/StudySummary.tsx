import { summariseStudy, type TestSummary } from "@/lib/results";
import { studyHeadline } from "@/lib/resultPresentation";
import { displayTestName } from "@/lib/format";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "cn";
import { CriticalAlert } from "./ui";

const segments = (s: ReturnType<typeof summariseStudy>) =>
  [
    { n: s.critical, label: "critical", dot: "bg-red-500/80" },
    { n: s.attention - s.critical, label: s.critical ? "other flags" : "outside range", dot: "bg-amber-600/75 dark:bg-amber-400/75" },
    { n: s.inRange, label: "in range", dot: "bg-emerald-700/60 dark:bg-emerald-400/65" },
    { n: s.unknown, label: "no range to compare", dot: "bg-muted-foreground/40" },
  ].filter((x) => x.n > 0);

/** A thin bar of the four counts, with a legend that names every colour, including the grey one. */
export function CountBar({ tests, className }: { tests: TestSummary[]; className?: string }) {
  const s = summariseStudy(tests);
  const parts = segments(s);
  return (
    <div className={cn("grid gap-2", className)}>
      <div className="flex h-1 gap-0.5 overflow-hidden rounded-sm bg-muted" aria-hidden="true">
        {parts.map((p) => (
          <span key={p.label} className={p.dot} style={{ flex: p.n }} />
        ))}
      </div>
      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-muted-foreground">
        {parts.map((p) => (
          <li key={p.label} className="flex items-center gap-1.5">
            <span className={cn("size-2 rounded-full", p.dot)} aria-hidden="true" />
            <b className="font-semibold text-foreground tabular-nums">{p.n}</b> {p.label}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** The one-line answer for a study, the counts behind it, and any result the lab marked critical. */
export default function StudySummary({ tests, base, label }: { tests: TestSummary[]; base: string; label?: string }) {
  const s = summariseStudy(tests);
  const moves = [
    [s.backInRange, "back in range"],
    [s.better, "closer to the range"],
    [s.worse, "further from the range"],
  ].filter(([n]) => Number(n) > 0);
  return (
    <div className="grid gap-4">
      <CriticalAlert
        items={s.criticalTests.map((t) => ({
          key: t.name,
          name: displayTestName(t.name),
          href: `${base}&test=${encodeURIComponent(t.name)}`,
          valueText: t.latest.valueText,
          unit: t.latest.unit,
          date: t.latest.date,
          rangeText: t.latest.rangeText,
          hasRange: t.latest.low !== null || t.latest.high !== null,
        }))}
      />
      <Card className="gap-4">
        <CardHeader>
          <CardDescription>{label ?? "The most recent reading of each test"}</CardDescription>
          <CardTitle className="text-xl md:text-2xl">{studyHeadline(s)}</CardTitle>
        </CardHeader>
        {s.total > 0 && (
          <CardContent className="grid gap-3">
            <CountBar tests={tests} />
            {moves.length > 0 && (
              <p className="text-sm text-muted-foreground">
                Compared with each test&apos;s previous reading:{" "}
                {moves.map(([n, label]) => `${n} ${label}`).join(", ")}.
              </p>
            )}
          </CardContent>
        )}
      </Card>
    </div>
  );
}
