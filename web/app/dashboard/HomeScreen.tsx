"use client";
import { useEffect, useState } from "react";
import {
  fetchStudyCombinedReport,
  deleteProfile,
  type DashboardSummary,
  type AnalysisHistoryItem,
  type AnalysisResponse,
} from "@/lib/api";
import { normalizeStatus, summariseStudy, summariseTests } from "@/lib/results";
import { formatDate, plural } from "@/lib/format";
import { parseMedicalDate } from "@/lib/medicalDate";
import { recentAttention } from "@/lib/resultPresentation";
import { buildUserInitials, relationshipLabel } from "./helpers";
import { Disclaimer, LoadingCards, SectionHead } from "./ui";
import ResultRow from "./ResultRow";
import { ChevronRight, CircleAlert, FileText, MoreHorizontal, Plus, Trash2, Upload, UserPlus } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Skeleton } from "@/components/ui/skeleton";

function CountBar({ records }: { records: AnalysisResponse }) {
  const s = summariseStudy(summariseTests(records.records));
  const outside = s.attention - s.critical;
  return (
    <div className="grid gap-2">
      <div className="flex h-2 gap-0.5 overflow-hidden rounded-full bg-muted" aria-hidden="true">
        {[
          [s.critical, "bg-red-500"],
          [outside, "bg-amber-500"],
          [s.inRange, "bg-emerald-500"],
          [s.unknown, "bg-muted-foreground/30"],
        ].map(([n, c]) => (Number(n) > 0 ? <span key={String(c)} className={String(c)} style={{ flex: Number(n) }} /> : null))}
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-muted-foreground">
        {s.critical > 0 && (
          <span>
            <b className="text-red-600 dark:text-red-400">{s.critical}</b> critical
          </span>
        )}
        <span>
          <b className="text-foreground">{outside}</b> outside range
        </span>
        <span>
          <b className="text-foreground">{s.inRange}</b> in range
        </span>
      </div>
    </div>
  );
}

export default function HomeScreen({
  name,
  summary,
  history,
  reload,
  run,
}: {
  name: string;
  summary: DashboardSummary | null;
  history: AnalysisHistoryItem[];
  reload: () => void;
  run: <T>(f: () => Promise<T>) => Promise<T>;
}) {
  const [reports, setReports] = useState<Record<string, AnalysisResponse>>({});
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    const queue = [...(summary?.profiles.flatMap((p) => p.studies) ?? [])]
      .filter((s) => s.report_count > 0)
      .sort((a, b) => b.last_updated.localeCompare(a.last_updated));
    const worker = async () => {
      while (active && queue.length) {
        const study = queue.shift()!;
        try {
          const r = await run(() => fetchStudyCombinedReport(study.id));
          if (active) setReports((prev) => ({ ...prev, [study.id]: r }));
        } catch {
          /* The study stays listed and opens on click. */
        }
      }
    };
    void Promise.all([worker(), worker()]);
    return () => {
      active = false;
    };
  }, [summary, run]);
  const first = name.split(" ")[0];
  const hour = new Date().getHours();
  const empty = summary && !summary.total_reports && !history.length;
  const critical = Object.entries(reports).flatMap(([id, a]) =>
    summariseTests(a.records)
      .filter((t) => t.latest.status === "critical")
      .map((t) => ({ id, t, who: summary?.profiles.find((p) => p.studies.some((s) => s.id === id))?.full_name })),
  );
  const recent = Object.entries(reports)
    .flatMap(([id, a]) =>
      Array.from(new Set(a.records.map((r) => r.Source_Filename || "Report"))).map((file) => ({
        id,
        file,
        who: summary?.profiles.find((p) => p.studies.some((s) => s.id === id))?.full_name,
        rows: a.records.filter((r) => (r.Source_Filename || "Report") === file),
      })),
    )
    .sort((a, b) => parseMedicalDate(b.rows[0]?.Test_Date) - parseMedicalDate(a.rows[0]?.Test_Date));

  return (
    <div className="grid gap-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">
            Good {hour < 12 ? "morning" : hour < 17 ? "afternoon" : "evening"}, {first}
          </h1>
          <p className="mt-1 text-muted-foreground">
            {summary
              ? `${plural(summary.profiles.length, "person", "people")} · ${plural(summary.total_reports, "report")}`
              : "Your family’s latest reports."}
          </p>
        </div>
        {!empty && (
          <Button asChild>
            <a href="/dashboard?view=upload">
              <Upload /> Add reports
            </a>
          </Button>
        )}
      </div>
      {error && (
        <Alert variant="destructive">
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}
      {!summary ? (
        <LoadingCards />
      ) : empty ? (
        <Card className="max-w-2xl">
          <CardHeader>
            <CardTitle className="text-xl">Welcome, {first}</CardTitle>
            <CardDescription>
              Add a lab report PDF for yourself or someone you look after. LabTrail reads every result, shows what is
              outside the lab&apos;s range, and follows each test over time.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ol className="grid gap-3 sm:grid-cols-3">
              {["Add the PDFs from the lab", "See what is outside range", "Follow each test over time"].map((s, i) => (
                <li key={s} className="flex items-center gap-3 rounded-lg border p-3 text-sm">
                  <span className="flex size-7 shrink-0 items-center justify-center rounded-full bg-muted font-medium">
                    {i + 1}
                  </span>
                  {s}
                </li>
              ))}
            </ol>
          </CardContent>
          <CardFooter>
            <Button asChild>
              <a href="/dashboard?view=upload">
                <Upload /> Add your first report
              </a>
            </Button>
          </CardFooter>
        </Card>
      ) : (
        <>
          {critical.length > 0 && (
            <Alert variant="destructive">
              <CircleAlert />
              <AlertTitle>Needs a doctor today</AlertTitle>
              <AlertDescription>
                {critical.map(({ id, t, who }) => (
                  <p key={id + t.name}>
                    {who}&apos;s{" "}
                    <a className="font-medium underline underline-offset-4" href={`?study=${id}&test=${encodeURIComponent(t.name)}`}>
                      {t.name}
                    </a>{" "}
                    was {t.latest.valueText} {t.latest.unit} on {formatDate(t.latest.date)}, marked critical by the lab.
                  </p>
                ))}
              </AlertDescription>
            </Alert>
          )}
          <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_20rem]">
            <section className="grid content-start gap-4">
              <SectionHead title="People you look after" count={summary.profiles.length} />
              {summary.profiles.map((p) => {
                const studies = p.studies.filter((s) => s.report_count > 0);
                return (
                  <Card key={p.profile_id}>
                    <CardHeader>
                      <div className="flex items-center gap-3">
                        <Avatar className="size-10">
                          <AvatarFallback>{buildUserInitials(p.full_name)}</AvatarFallback>
                        </Avatar>
                        <div className="min-w-0">
                          <CardTitle className="flex items-center gap-2">
                            {p.full_name}
                            <Badge variant="secondary">{p.relationship === "self" ? "You" : relationshipLabel(p.relationship)}</Badge>
                          </CardTitle>
                          <CardDescription>
                            {plural(p.studies.reduce((n, s) => n + s.report_count, 0), "report")}
                            {p.studies[0]?.consistent_lab_name && ` · ${p.studies[0].consistent_lab_name}`}
                          </CardDescription>
                        </div>
                      </div>
                      <CardAction className="flex gap-1">
                        <Button variant="outline" size="sm" asChild>
                          <a href={`?view=upload&profile=${p.profile_id}`}>
                            <Plus /> Add reports
                          </a>
                        </Button>
                        {p.relationship !== "self" && (
                          <DropdownMenu>
                            <DropdownMenuTrigger asChild>
                              <Button variant="ghost" size="icon-sm" aria-label={`More for ${p.full_name}`}>
                                <MoreHorizontal />
                              </Button>
                            </DropdownMenuTrigger>
                            <DropdownMenuContent align="end">
                              <DropdownMenuItem
                                variant="destructive"
                                onSelect={async () => {
                                  if (!confirm(`Remove ${p.full_name} and all their studies and reports? This cannot be undone.`))
                                    return;
                                  try {
                                    await run(() => deleteProfile(p.profile_id));
                                    reload();
                                  } catch (e) {
                                    setError(e instanceof Error ? e.message : "Could not remove this person.");
                                  }
                                }}
                              >
                                <Trash2 /> Remove {p.full_name}
                              </DropdownMenuItem>
                            </DropdownMenuContent>
                          </DropdownMenu>
                        )}
                      </CardAction>
                    </CardHeader>
                    <CardContent className="grid gap-4">
                      {!studies.length && <p className="text-sm text-muted-foreground">No reports yet.</p>}
                      {studies.map((study) => {
                        const r = reports[study.id];
                        const attention = r ? recentAttention(summariseTests(r.records).filter((t) => t.needsAttention)) : [];
                        return (
                          <div key={study.id} className="grid gap-3 rounded-lg border p-4">
                            <div className="flex items-center justify-between gap-3">
                              <div className="min-w-0">
                                <div className="truncate font-medium">{study.name}</div>
                                <div className="text-xs text-muted-foreground">
                                  {study.range_start && study.range_end && study.range_start !== study.range_end
                                    ? `${formatDate(study.range_start)} to ${formatDate(study.range_end)}`
                                    : formatDate(study.range_end || study.range_start)}
                                </div>
                              </div>
                              <Button variant="ghost" size="sm" asChild>
                                <a href={`?study=${study.id}`}>
                                  Open <ChevronRight />
                                </a>
                              </Button>
                            </div>
                            {r ? <CountBar records={r} /> : <Skeleton className="h-6 w-full" />}
                            {attention.length > 0 && (
                              <ul className="-mx-4 divide-y border-t">
                                {attention.slice(0, 3).map((t) => (
                                  <ResultRow key={t.name} test={t} base={`?study=${study.id}`} compact />
                                ))}
                              </ul>
                            )}
                          </div>
                        );
                      })}
                    </CardContent>
                  </Card>
                );
              })}
            </section>
            <aside className="grid content-start gap-4">
              <SectionHead title="Recent reports" />
              <Card className="gap-0 py-0">
                {recent.length ? (
                  <ul className="divide-y">
                    {recent.slice(0, 6).map(({ id, file, rows, who }) => (
                      <li key={id + file}>
                        <a href={`?study=${id}`} className="flex items-center gap-3 px-4 py-3 hover:bg-muted/50">
                          <FileText className="size-4 shrink-0 text-muted-foreground" />
                          <span className="min-w-0 flex-1">
                            <span className="block truncate text-sm font-medium">{rows[0]?.Lab_Name || file}</span>
                            <span className="block truncate text-xs text-muted-foreground">
                              {who} · {formatDate(rows[0]?.Test_Date)} ·{" "}
                              {rows.filter((r) => ["high", "low", "critical"].includes(normalizeStatus(r.Status))).length} outside
                              range
                            </span>
                          </span>
                        </a>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="p-4 text-sm text-muted-foreground">Your reports will appear here.</p>
                )}
              </Card>
              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <UserPlus className="size-4" /> Add someone
                  </CardTitle>
                  <CardDescription>
                    Keep a parent&apos;s, partner&apos;s or friend&apos;s reports here too. Each person gets their own
                    results and history.
                  </CardDescription>
                </CardHeader>
                <CardFooter>
                  <Button variant="outline" className="w-full" asChild>
                    <a href="?view=upload&newPerson=1">Add someone</a>
                  </Button>
                </CardFooter>
              </Card>
            </aside>
          </div>
          {history.length > 0 && (
            <section>
              <SectionHead title="Earlier one-off analyses" count={history.length} />
              <Card className="gap-0 py-0">
                <ul className="divide-y">
                  {history.map((h) => (
                    <li key={h.id}>
                      <a href={`?analysis=${h.id}`} className="flex items-center gap-3 px-4 py-3 hover:bg-muted/50 md:px-6">
                        <span className="min-w-0 flex-1">
                          <span className="block font-medium">Report of {formatDate(h.report_date)}</span>
                          <span className="block truncate text-xs text-muted-foreground">
                            {h.patient_name} · {h.lab_name} · {plural(h.total_records, "result")}
                          </span>
                        </span>
                        <ChevronRight className="size-4 text-muted-foreground" />
                      </a>
                    </li>
                  ))}
                </ul>
              </Card>
            </section>
          )}
        </>
      )}
      <Disclaimer />
    </div>
  );
}
