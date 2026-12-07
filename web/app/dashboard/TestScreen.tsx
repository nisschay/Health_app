import dynamic from "next/dynamic";
import { FileText } from "lucide-react";
import { comparablePrevious, statusBasis, type Reading, type TestSummary } from "@/lib/results";
import { formatDate, formatAmount } from "@/lib/format";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { StatusChip, verdictLabels } from "./ui";
import { RangeViz } from "./ResultRow";

const TrendChart = dynamic(() => import("./TrendChart"), {
  ssr: false,
  loading: () => <Skeleton className="h-72 w-full" aria-label="Loading the trend chart" />,
});

/** Readings the chart can place: a number, in the latest unit, with a known date. */
function plottable(t: TestSummary) {
  return t.readings.filter(
    (r) => r.value !== null && r.unit === t.latest.unit && r.time !== Number.MAX_SAFE_INTEGER,
  );
}

function change(r: Reading, prev: Reading | undefined) {
  if (!prev) return "First reading";
  if (prev.value === null || r.value === null || prev.unit !== r.unit) return "Not comparable";
  const d = r.value - prev.value;
  return d === 0 ? "No change" : `${d > 0 ? "Up" : "Down"} ${formatAmount(Math.abs(d))}`;
}

const basisText = {
  range: "Status from the lab's printed range",
  flag: "Status as the lab flagged it",
} as const;

/** Where a reading came from: lab, report, the day it was added, and what the report itself printed. */
function Source({ r, base }: { r: Reading; base: string }) {
  if (!r.file && !r.lab) return null;
  const basis = statusBasis(r);
  const printed = [r.printedName && `"${r.printedName}"`, r.printed].filter(Boolean).join(" ");
  return (
    <span className="flex min-w-0 items-start gap-1.5 text-xs text-muted-foreground">
      <FileText className="mt-px size-3.5 shrink-0" aria-hidden="true" />
      <span className="grid min-w-0 gap-0.5 [overflow-wrap:anywhere]">
        <span>
          From {r.lab && <>{r.lab}{r.file && " · "}</>}
          {r.file && (
            <a href={`${base}&report=${encodeURIComponent(r.file)}`} className="text-primary underline underline-offset-2">
              {r.file}
            </a>
          )}
          {r.added && ` · added ${formatDate(r.added)}`}
        </span>
        {printed && (
          <span>
            On the report: {printed}
            {r.printed && ` · shown here in ${r.unit}`}
          </span>
        )}
        {basis && <span>{basisText[basis]}</span>}
      </span>
    </span>
  );
}

export default function TestScreen({ test: t, base, report = false }: { test: TestSummary; base: string; report?: boolean }) {
  const l = t.latest;
  const prev = comparablePrevious(t, report);
  const points = plottable(t);
  const numeric = l.value !== null;
  const delta = prev && prev.value !== null && l.value !== null ? l.value - prev.value : null;
  return (
    <div className="grid gap-6">
      <Card>
        <CardHeader>
          <CardDescription>{report ? "Result from this report" : "Latest result"} · {formatDate(l.date)}</CardDescription>
          <CardTitle className="flex flex-wrap items-baseline gap-x-3 gap-y-2 text-4xl tabular-nums">
            <span>
              {l.valueText}
              <span className="ml-2 text-base font-normal text-muted-foreground">{l.unit}</span>
            </span>
            <StatusChip status={l.status} numeric={numeric} valueText={l.valueText} negative={l.negative} />
          </CardTitle>
        </CardHeader>
        <CardContent className="grid gap-4 md:grid-cols-2 md:gap-8">
          <div className="grid content-start gap-2">
            {numeric && (l.low !== null || l.high !== null) ? (
              <RangeViz t={{ ...t, readings: [l] }} />
            ) : (
              <p className="text-sm text-muted-foreground">
                {l.rangeText && l.rangeText !== "N/A" ? `The lab expects: ${l.rangeText}` : "The report printed no range for this test."}
              </p>
            )}
            <Source r={l} base={base} />
          </div>
          <div className="grid content-start gap-1 border-t pt-4 text-sm md:border-t-0 md:border-l md:pt-0 md:pl-8">
            {prev ? (
              <>
                <span className="text-muted-foreground">Compared with {formatDate(prev.date)}</span>
                <span className="text-base font-medium">
                  {delta === null
                    ? `Was ${prev.valueText}`
                    : delta === 0
                      ? `No change from ${prev.valueText} ${l.unit}`
                      : `${delta > 0 ? "Up" : "Down"} ${formatAmount(Math.abs(delta))} ${l.unit} from ${prev.valueText}`}
                </span>
                {t.verdict && t.verdict !== "first" && (
                  <span className="text-muted-foreground">{verdictLabels[t.verdict]}</span>
                )}
              </>
            ) : (
              <span className="text-muted-foreground">
                {t.previous
                  ? "The earlier reading was in a different form or unit, so it is not compared."
                  : "This is the first reading. Add an older or newer report to see how it changes."}
              </span>
            )}
          </div>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>Over time</CardTitle>
          <CardDescription>
            {points.length > 1
              ? l.low !== null || l.high !== null
                ? "The green band is the lab's range on the latest report."
                : "This test had no printed range to draw."
              : points.length === 1
                ? "Add a second dated result to see a trend."
                : "These results are text, so there is no chart. Every reading is listed below."}
          </CardDescription>
        </CardHeader>
        {points.length > 1 && (
          <CardContent>
            <TrendChart test={t} />
          </CardContent>
        )}
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>{report ? "Readings through this report" : "Every reading"}</CardTitle>
          <CardDescription>Newest first, each with the range printed on its own report.</CardDescription>
        </CardHeader>
        <CardContent>
          <ul className="divide-y rounded-lg border">
            {[...t.readings].reverse().map((r, i) => {
              const before = t.readings[t.readings.length - i - 2];
              return (
                <li key={`${r.time}-${i}`} className="grid gap-1.5 px-4 py-3 sm:grid-cols-[8rem_minmax(0,1fr)] sm:items-center sm:gap-x-4">
                  <span className="text-sm font-medium sm:font-normal">{formatDate(r.date)}</span>
                  <span className="grid min-w-0 gap-1">
                    <span className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold tabular-nums">
                        {r.valueText} <span className="font-normal text-muted-foreground">{r.unit}</span>
                      </span>
                      <StatusChip status={r.status} numeric={r.value !== null} valueText={r.valueText} negative={r.negative} />
                    </span>
                    <span className="text-xs text-muted-foreground">
                      Lab&apos;s range {r.rangeText || "not printed"} · {change(r, before)}
                    </span>
                    <Source r={r} base={base} />
                  </span>
                </li>
              );
            })}
          </ul>
        </CardContent>
      </Card>
    </div>
  );
}
