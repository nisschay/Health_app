import { summariseStudy, type TestSummary } from "@/lib/results";
import { formatDate } from "@/lib/format";
import { CircleAlert } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

function Stat({ value, label, dot }: { value: number; label: string; dot: string }) {
  return (
    <div className="rounded-lg border p-4">
      <div className="text-2xl font-semibold tabular-nums">{value}</div>
      <div className="mt-1 flex items-center gap-2 text-sm text-muted-foreground">
        <span className={cn("size-2 rounded-full", dot)} />
        {label}
      </div>
    </div>
  );
}

/** The one-line answer for a study, the counts behind it, and any critical result. */
export default function StudySummary({ tests, base }: { tests: TestSummary[]; base: string }) {
  const s = summariseStudy(tests);
  const outside = s.attention - s.critical;
  const headline = !s.total
    ? "No results were read from these reports"
    : s.critical
      ? `${s.critical} ${s.critical === 1 ? "result is" : "results are"} marked critical`
      : s.attention
        ? `${s.attention} of ${s.total} tests are outside the lab's range`
        : `All ${s.total} tests are inside the lab's range`;
  return (
    <div className="grid gap-4">
      {s.critical > 0 && (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertTitle>Call the doctor today</AlertTitle>
          <AlertDescription>
            {s.criticalTests.map((t) => (
              <p key={t.name}>
                <a className="font-medium underline underline-offset-4" href={`${base}&test=${encodeURIComponent(t.name)}`}>
                  {t.name}
                </a>{" "}
                was {t.latest.valueText} {t.latest.unit} on {formatDate(t.latest.date)}. The lab&apos;s range is{" "}
                {t.latest.rangeText}.
              </p>
            ))}
          </AlertDescription>
        </Alert>
      )}
      <Card>
        <CardHeader>
          <CardDescription>Latest reading of each test</CardDescription>
          <CardTitle className="text-2xl">{headline}</CardTitle>
        </CardHeader>
        <CardContent className="grid gap-4">
          {s.total > 0 && (
            <div className="flex h-2 gap-0.5 overflow-hidden rounded-full" aria-hidden="true">
              {[
                [s.critical, "bg-red-500"],
                [outside, "bg-amber-500"],
                [s.inRange, "bg-emerald-500"],
                [s.unknown, "bg-muted-foreground/30"],
              ].map(([n, c]) =>
                Number(n) > 0 ? <span key={String(c)} className={String(c)} style={{ flex: Number(n) }} /> : null,
              )}
            </div>
          )}
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat value={s.critical} label="Critical" dot="bg-red-500" />
            <Stat value={outside} label="Outside range" dot="bg-amber-500" />
            <Stat value={s.inRange} label="In range" dot="bg-emerald-500" />
            <Stat value={s.unknown} label="No range printed" dot="bg-muted-foreground/40" />
          </div>
          {(s.better > 0 || s.worse > 0 || s.backInRange > 0) && s.previousReportDate && (
            <p className="text-sm text-muted-foreground">
              Since {formatDate(s.previousReportDate)}: {s.better} getting better, {s.worse} getting worse,{" "}
              {s.backInRange} back in range.
            </p>
          )}
        </CardContent>
      </Card>
      {s.critical === 0 && s.attention > 0 && (
        <Button variant="link" className="justify-self-start px-0" asChild>
          <a href="#attention">See what is outside range</a>
        </Button>
      )}
    </div>
  );
}
