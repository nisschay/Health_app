import type { TestSummary } from "@/lib/results";
import { displayTestName, formatDate } from "@/lib/format";
import { ChevronRight } from "lucide-react";
import { cn } from "cn";
import { StatusChip, tone, toneFill } from "./ui";

/** Where a value sits against the lab's range, as a % across a fixed-width bar. */
function rangePosition(t: TestSummary) {
  const r = t.latest;
  const lo = r.low ?? 0,
    hi = r.high ?? Math.max(lo * 1.5, lo + 1);
  const width = Math.max(hi - lo, 0.001);
  const bandLeft = r.low === null ? 0 : r.high === null ? 38 : 32;
  const bandRight = r.low === null ? 62 : r.high === null ? 100 : 68;
  const squash = (d: number, k = 1.2) => 1 - Math.exp(-k * d);
  const at = (v: number) => {
    if (r.low === null)
      return Math.max(
        4,
        v <= hi
          ? (v / Math.max(hi, 0.001)) * 62
          : 62 + 34 * squash((v - hi) / Math.max(Math.abs(hi), 0.001)),
      );
    if (r.high === null)
      return v >= lo
        ? 38 + Math.min(1, (v - lo) / Math.max(Math.abs(lo), 0.001)) * 58
        : 38 - 34 * squash((lo - v) / Math.max(Math.abs(lo), 0.001), 3);
    return v < lo
      ? 32 - 28 * squash((lo - v) / width)
      : v > hi
        ? 68 + 28 * squash((v - hi) / width)
        : 32 + (36 * (v - lo)) / width;
  };
  return { bandLeft, bandRight, mark: at(r.value!) };
}

export function RangeViz({ t }: { t: TestSummary }) {
  const r = t.latest;
  const numeric = r.value !== null;
  const hasRange = r.low !== null || r.high !== null;
  const caption = !numeric
    ? `Lab expects ${r.rangeText}`
    : hasRange
      ? `Lab's range ${r.rangeText}`
      : "No range on the report";
  if (!numeric || !hasRange)
    return <span className="text-xs text-muted-foreground">{caption}</span>;
  const { bandLeft, bandRight, mark } = rangePosition(t);
  return (
    <span className="grid gap-1">
        <span className="relative block h-6" role="img" aria-label={`${r.valueText} against ${caption}`}>
          <span className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-muted-foreground/20" />
          <span
            className="absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-emerald-600/60 dark:bg-emerald-500/50"
            style={{ left: `${bandLeft}%`, width: `${bandRight - bandLeft}%` }}
          />
          <span
            className={cn(
              "absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-background",
              toneFill[tone(r.status)],
            )}
            style={{ left: `${mark}%` }}
          />
        </span>
      <span className="text-xs text-muted-foreground">{caption}</span>
    </span>
  );
}

/** The previous reading, only when it can honestly be compared with the latest (same kind of value, same unit). */
export function comparablePrevious(t: TestSummary, includeOlder = false) {
  const compatible = (reading: TestSummary["latest"]) =>
    t.latest.value === null
      ? reading.value === null
      : reading.value !== null && reading.unit === t.latest.unit;
  if (t.previous && compatible(t.previous)) return t.previous;
  return includeOlder ? t.readings.slice(0, -2).reverse().find(compatible) ?? null : null;
}

export default function ResultRow({
  test: t,
  base,
  compact = false,
  report = false,
}: {
  test: TestSummary;
  base: string;
  compact?: boolean;
  report?: boolean;
}) {
  const r = t.latest;
  const numeric = r.value !== null;
  const prev = comparablePrevious(t, report);
  if (report) {
    return (
      <li className="@container">
        <a
          href={`${base}&test=${encodeURIComponent(t.name)}`}
          className="grid grid-cols-2 items-start gap-x-4 gap-y-3 px-4 py-4 hover:bg-muted/50 focus-visible:-outline-offset-2 focus-visible:outline-2 focus-visible:outline-ring @3xl:grid-cols-[minmax(0,1.4fr)_0.8fr_1fr_1fr_auto] @3xl:px-5"
        >
          <span className="min-w-0">
            <span className="block font-semibold [overflow-wrap:anywhere]">{displayTestName(t.name)}</span>
            <StatusChip className="mt-1.5" status={r.status} numeric={numeric} valueText={r.valueText} negative={r.negative || (!numeric && r.status === "normal")} />
          </span>
          <span className="min-w-0 text-right font-semibold tabular-nums [overflow-wrap:anywhere] @3xl:text-left">
            {r.valueText}{r.unit && <span className="ml-1 text-xs font-normal text-muted-foreground">{r.unit}</span>}
          </span>
          <span className="min-w-0 text-sm [overflow-wrap:anywhere]">
            <span className="block text-xs text-muted-foreground">Previous reading</span>
            {prev
              ? <>{prev.valueText} {prev.unit}<span className="block text-xs text-muted-foreground">{formatDate(prev.date)}</span></>
              : t.previous ? "Different value type or unit" : "No earlier reading"}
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
  const history =
    t.readings.length > 2
      ? `${t.readings.length} readings`
      : prev
        ? `Was ${prev.valueText} on ${formatDate(prev.date, { year: false })}`
        : t.previous
          ? "Earlier reading not comparable"
          : "First reading";
  return (
    <li className="@container">
      <a
        href={`${base}&test=${encodeURIComponent(t.name)}`}
        className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1.5 px-4 py-3 transition-colors hover:bg-muted/50 focus-visible:bg-muted/50 focus-visible:outline-none @3xl:grid-cols-[minmax(0,1.4fr)_7rem_8.5rem_minmax(0,1fr)_8rem_1rem] @3xl:gap-x-4 @3xl:px-6"
      >
        <span className="min-w-0">
          <span className="block truncate font-medium">{displayTestName(t.name)}</span>
          {!compact && <span className="hidden truncate text-xs text-muted-foreground @3xl:block">{t.category}</span>}
        </span>
        <span className={cn("text-right tabular-nums", numeric ? "text-base font-semibold" : "text-sm")}>
          {r.valueText}
          <span className="ml-1 text-xs font-normal text-muted-foreground">{r.unit}</span>
        </span>
        <span className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 @3xl:block">
          <StatusChip status={r.status} numeric={numeric} valueText={r.valueText} negative={r.negative || (!numeric && r.status === "normal")} />
          <span className="text-xs text-muted-foreground @3xl:hidden">
            {formatDate(r.date)} · {numeric && (r.low !== null || r.high !== null) ? `Lab's range ${r.rangeText}` : history}
          </span>
        </span>
        <ChevronRight className="size-4 justify-self-end text-muted-foreground @3xl:hidden" aria-hidden="true" />
        <span className="hidden @3xl:block">
          <RangeViz t={t} />
        </span>
        <span className="hidden text-sm @3xl:block">
          {formatDate(r.date)}
          <span className="block text-xs text-muted-foreground">{history}</span>
        </span>
        <ChevronRight className="hidden size-4 text-muted-foreground @3xl:block" aria-hidden="true" />
      </a>
    </li>
  );
}
