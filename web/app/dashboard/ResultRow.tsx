import type { TestSummary } from "@/lib/results";
import { formatDate } from "@/lib/format";
import { ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";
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

function Spark({ t }: { t: TestSummary }) {
  const r = t.latest;
  const readings = t.readings.filter((x) => x.value !== null && x.unit === r.unit);
  const lo = r.low ?? 0,
    hi = r.high ?? Math.max(lo * 1.5, lo + 1);
  let min = Math.min(...readings.map((x) => x.value!), ...(r.low !== null ? [lo] : [])),
    max = Math.max(...readings.map((x) => x.value!), ...(r.high !== null ? [hi] : []));
  const spread = max - min || Math.abs(max) || 1;
  if (r.low === null) min = Math.min(min, hi - 0.5 * spread);
  if (r.high === null) max = Math.max(max, lo + 0.5 * spread);
  const y = (v: number) => 22 - ((v - min) * 18) / (max - min || 1);
  const first = readings[0]?.time ?? 0,
    last = readings.at(-1)?.time ?? 0;
  const pts = readings.map((v, i) => ({
    x: last > first ? 4 + (152 * (v.time - first)) / (last - first) : 4 + (152 * i) / Math.max(1, readings.length - 1),
    y: y(v.value!),
  }));
  const k = tone(r.status);
  return (
    <svg viewBox="0 0 160 26" preserveAspectRatio="none" className="h-6 w-full" role="img" aria-label={`Trend of ${readings.length} readings against the lab range`}>
      <rect
        x="0"
        width="160"
        y={r.high === null ? 0 : y(hi)}
        height={Math.max(1, (r.low === null ? 26 : y(lo)) - (r.high === null ? 0 : y(hi)))}
        rx="2"
        className="fill-emerald-500/25"
      />
      <polyline
        points={pts.map((p) => `${p.x},${p.y}`).join(" ")}
        className="fill-none stroke-foreground/50"
        strokeWidth="1.5"
        vectorEffect="non-scaling-stroke"
        strokeLinejoin="round"
      />
      {pts.map((p, i) => (
        <circle
          key={i}
          cx={p.x}
          cy={p.y}
          r={i === pts.length - 1 ? 3.5 : 1.75}
          className={
            i === pts.length - 1
              ? k === "critical"
                ? "fill-red-500"
                : k === "ok"
                  ? "fill-emerald-600"
                  : "fill-amber-600"
              : "fill-foreground/50"
          }
        />
      ))}
    </svg>
  );
}

export function RangeViz({ t }: { t: TestSummary }) {
  const r = t.latest;
  const numeric = r.value !== null;
  const hasRange = r.low !== null || r.high !== null;
  const readings = t.readings.filter((x) => x.value !== null && x.unit === r.unit);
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
      {readings.length >= 3 ? (
        <Spark t={t} />
      ) : (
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
      )}
      <span className="text-xs text-muted-foreground">{caption}</span>
    </span>
  );
}

/** The previous reading, only when it can honestly be compared with the latest (same kind of value, same unit). */
export function comparablePrevious(t: TestSummary) {
  const r = t.latest,
    p = t.previous;
  if (!p) return null;
  const bothNumbers = p.value !== null && r.value !== null && p.unit === r.unit;
  const bothText = p.value === null && r.value === null;
  return bothNumbers || bothText ? p : null;
}

export default function ResultRow({
  test: t,
  base,
  compact = false,
}: {
  test: TestSummary;
  base: string;
  compact?: boolean;
}) {
  const r = t.latest;
  const numeric = r.value !== null;
  const prev = comparablePrevious(t);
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
          <span className="block truncate font-medium">{t.name}</span>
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
