import dynamic from "next/dynamic";
import type { TestSummary } from "@/lib/results";
import { formatDate, formatAmount } from "@/lib/format";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { StatusChip, verdictLabels } from "./ui";
import { RangeViz } from "./ResultRow";
const TrendChart = dynamic(() => import("./TrendChart"), { ssr: false });

export default function TestScreen({ test: t }: { test: TestSummary }) {
  const l = t.latest;
  const values = t.readings.filter((r) => r.value !== null && r.unit === l.unit);
  const first = values[0];
  const hasLab = t.readings.some((r) => r.lab);
  return (
    <div className="grid gap-6">
      <div className="grid gap-6 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardDescription>Latest result · {formatDate(l.date)}</CardDescription>
            <CardTitle className="flex items-baseline gap-2 text-4xl tabular-nums">
              {l.valueText}
              <span className="text-base font-normal text-muted-foreground">{l.unit}</span>
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-4">
            <div>
              <StatusChip status={l.status} negative={l.negative} />
            </div>
            <RangeViz t={{ ...t, readings: [l] }} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardDescription>Over time</CardDescription>
            <CardTitle className="text-xl">{t.verdict ? verdictLabels[t.verdict] : "No trend yet"}</CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-muted-foreground">
            {values.length > 1 && first && l.value !== null
              ? `${l.value >= first.value! ? "Up" : "Down"} ${formatAmount(Math.abs(l.value - first.value!))} ${l.unit} since ${formatDate(first.date)}, across ${values.length} reports.`
              : t.readings.length === 1
                ? "Only one reading so far. Add an older or newer report to see the trend."
                : "These results are shown as text. See every reading below."}
          </CardContent>
        </Card>
      </div>
      {values.length > 1 && (
        <Card>
          <CardHeader>
            <CardTitle>Trend</CardTitle>
            <CardDescription>The green band is the lab&apos;s range on the latest report.</CardDescription>
          </CardHeader>
          <CardContent>
            <TrendChart test={t} />
          </CardContent>
        </Card>
      )}
      <Card>
        <CardHeader>
          <CardTitle>Every reading</CardTitle>
        </CardHeader>
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Date</TableHead>
                <TableHead>Result</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>Change</TableHead>
                <TableHead className="hidden sm:table-cell">Lab&apos;s range</TableHead>
                {hasLab && <TableHead className="hidden md:table-cell">Lab</TableHead>}
              </TableRow>
            </TableHeader>
            <TableBody>
              {[...t.readings].reverse().map((r, i) => {
                const prev = t.readings[t.readings.length - i - 2];
                return (
                  <TableRow key={r.time + "-" + i}>
                    <TableCell>{formatDate(r.date)}</TableCell>
                    <TableCell className="font-medium tabular-nums">
                      {r.valueText} <span className="text-muted-foreground">{r.unit}</span>
                    </TableCell>
                    <TableCell>
                      <StatusChip status={r.status} negative={r.negative} />
                    </TableCell>
                    <TableCell className="text-muted-foreground">
                      {prev && prev.value !== null && r.value !== null && prev.unit === r.unit
                        ? `${r.value >= prev.value ? "Up" : "Down"} ${formatAmount(Math.abs(r.value - prev.value))}`
                        : prev
                          ? "Not comparable"
                          : "First reading"}
                    </TableCell>
                    <TableCell className="hidden sm:table-cell">{r.rangeText}</TableCell>
                    {hasLab && <TableCell className="hidden md:table-cell">{r.lab || ""}</TableCell>}
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
