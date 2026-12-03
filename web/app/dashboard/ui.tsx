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

export const statusLabels = {
  critical: "Critical",
  high: "High",
  low: "Low",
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
  outside: "bg-amber-500",
  ok: "bg-emerald-500",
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

export function StatusChip({
  status,
  negative = false,
  className,
}: {
  status: StatusKind;
  negative?: boolean;
  className?: string;
}) {
  const Icon = statusIcons[status];
  return (
    <Badge variant="outline" className={cn(toneBadge[tone(status)], className)}>
      <Icon />
      {negative ? "As expected" : statusLabels[status]}
    </Badge>
  );
}

export function Disclaimer() {
  return (
    <p className="mt-10 border-t pt-4 text-xs text-muted-foreground">
      &quot;High&quot;, &quot;Low&quot; and &quot;Critical&quot; come from the
      ranges printed on each lab report. This is not medical advice and can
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
  better: "Getting better",
  worse: "Getting worse",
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

