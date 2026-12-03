import {
  ArrowUp,
  ArrowDown,
  Check,
  Minus,
  OctagonAlert,
  CircleDot,
  CirclePlus,
} from "lucide-react";
import type { StatusKind } from "@/lib/results";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import { Card, CardContent } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { formatDate } from "@/lib/format";

export const statusLabels = {
  critical: "Critical",
  high: "Above range",
  low: "Below range",
  normal: "In range",
  borderline: "Borderline",
  detected: "Detected",
  none: "No range",
};
export const statusIcons = {
  critical: OctagonAlert,
  high: ArrowUp,
  low: ArrowDown,
  normal: Check,
  borderline: CircleDot,
  detected: CirclePlus,
  none: Minus,
};

/** One colour per kind of status: red only for critical, amber for outside range, green for in range. */
export function tone(status: StatusKind): "critical" | "outside" | "ok" | "none" {
  if (status === "critical") return "critical";
  if (status === "normal") return "ok";
  if (status === "none") return "none";
  return "outside";
}
export const toneText = {
  critical: "text-red-600 dark:text-red-400",
  outside: "text-amber-700 dark:text-amber-400",
  ok: "text-emerald-700 dark:text-emerald-400",
  none: "text-muted-foreground",
};
export const toneFill = {
  critical: "bg-red-500",
  outside: "bg-amber-600 dark:bg-amber-500",
  ok: "bg-emerald-600 dark:bg-emerald-500",
  none: "bg-muted-foreground/40",
};
const toneBadge = {
  critical:
    "border-red-200 bg-red-50 text-red-700 dark:border-red-900 dark:bg-red-950 dark:text-red-300",
  outside:
    "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-300",
  ok: "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-300",
  none: "text-muted-foreground",
};

/** The chip's words. A text result such as "Present ++" is "Detected", not "Above range". */
export function statusLabel(status: StatusKind, opts: { negative?: boolean; valueText?: string; numeric?: boolean } = {}) {
  if (opts.negative) return "As expected";
  if (opts.numeric === false && ["high", "low", "detected", "borderline"].includes(status))
    return /present|positive|detected|reactive|\+/i.test(opts.valueText ?? "") ? "Detected" : "Not as expected";
  return statusLabels[status];
}

export function StatusChip({
  status,
  negative = false,
  numeric,
  valueText,
  className,
}: {
  status: StatusKind;
  negative?: boolean;
  numeric?: boolean;
  valueText?: string;
  className?: string;
}) {
  const label = statusLabel(status, { negative, numeric, valueText });
  const Icon = label === "Detected" || label === "Not as expected" ? statusIcons.detected : statusIcons[status];
  return (
    <Badge variant="outline" className={cn(toneBadge[tone(status)], className)}>
      <Icon aria-hidden="true" />
      {label}
    </Badge>
  );
}

export type CriticalItem = {
  key: string;
  who?: string;
  name: string;
  href: string;
  valueText: string;
  unit: string;
  date: string | null;
  rangeText: string;
  hasRange: boolean;
};

/** A result the lab itself marked critical. States what the lab said and when; it does not invent urgency. */
export function CriticalAlert({ items }: { items: CriticalItem[] }) {
  if (!items.length) return null;
  return (
    <section
      aria-labelledby="critical-title"
      className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 rounded-lg border border-red-300 bg-red-50 p-4 text-sm dark:border-red-900 dark:bg-red-950/40"
    >
      <OctagonAlert className="mt-0.5 size-4 text-red-700 dark:text-red-400" aria-hidden="true" />
      <h2 id="critical-title" className="font-semibold text-red-800 dark:text-red-300">
        The lab marked {items.length === 1 ? "this result" : `${items.length} results`} critical
      </h2>
      <div className="col-start-2 grid gap-2 text-foreground">
        {items.map((c) => (
          <p key={c.key}>
            {c.who && `${c.who}: `}
            <a className="font-medium underline underline-offset-4" href={c.href}>
              {c.name}
            </a>{" "}
            was {c.valueText} {c.unit} on {formatDate(c.date)}
            {c.hasRange ? `, outside the lab's range of ${c.rangeText}` : ""}.
          </p>
        ))}
        <p className="text-muted-foreground">
          If no doctor has seen {items.length === 1 ? "this result" : "these results"} yet, show them and ask how soon it needs
          attention.
        </p>
      </div>
    </section>
  );
}

export function Disclaimer() {
  return (
    <p className="mt-10 border-t pt-4 text-xs text-muted-foreground">
      &quot;Above range&quot;, &quot;Below range&quot; and &quot;Critical&quot; come from the
      ranges and flags printed on each lab report. This is not medical advice and can
      contain mistakes. Check every result with your doctor.{" "}
      <a className="underline underline-offset-4" href="/privacy">
        How your data is handled
      </a>
    </p>
  );
}

export function LoadingCards() {
  return (
    <div className="grid gap-4" aria-busy="true" aria-label="Loading reports">
      {[1, 2].map((n) => (
        <Card key={n}>
          <CardContent className="grid gap-3">
            <Skeleton className="h-5 w-1/3" />
            <Skeleton className="h-4 w-2/3" />
            <Skeleton className="h-4 w-1/2" />
          </CardContent>
        </Card>
      ))}
    </div>
  );
}

export const verdictLabels = {
  better: "Closer to the range",
  worse: "Further from the range",
  same: "About the same",
  "back-in-range": "Back in range",
  first: "First reading",
};

export function SectionHead({ title, count, children }: { title: string; count?: number; children?: React.ReactNode }) {
  return (
    <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
      <h2 className="text-lg font-semibold tracking-tight">
        {title}
        {count !== undefined && <span className="ml-2 text-sm font-normal text-muted-foreground">{count}</span>}
      </h2>
      {children}
    </div>
  );
}

