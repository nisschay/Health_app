"use client";
import { useCallback, useEffect, useState } from "react";
import {
  fetchStudyCombinedReport,
  deleteProfile,
  type DashboardSummary,
  type AnalysisHistoryItem,
  type AnalysisResponse,
} from "@/lib/api";
import { normalizeStatus, summariseTests } from "@/lib/results";
import { displayStudyName, displayTestName, formatDate, plural } from "@/lib/format";
import { parseMedicalDate } from "@/lib/medicalDate";
import { recentAttention } from "@/lib/resultPresentation";
import { relationshipLabel } from "./helpers";
import { Initials } from "./AppShell";
import { CriticalAlert, Disclaimer, LoadingCards, SectionHead } from "./ui";
import { CountBar } from "./StudySummary";
import ResultRow from "./ResultRow";
import { ChevronRight, FileText, MoreHorizontal, Plus, Trash2, Upload, UserPlus } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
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

type Load = { state: "loading" } | { state: "failed" } | { state: "loaded"; data: AnalysisResponse };
type Profile = DashboardSummary["profiles"][number];

function outsideRangeCount(rows: AnalysisResponse["records"]): number {
  return rows.filter((row) => ["high", "low", "critical"].includes(normalizeStatus(row.Status))).length;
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
  // One entry per study on the page now: loading, failed (with a retry) or loaded. Removed studies drop out.
  const [loads, setLoads] = useState<Record<string, Load>>({});
  const [error, setError] = useState("");
  const [removing, setRemoving] = useState<Profile | null>(null);
  const [busy, setBusy] = useState(false);
  const studies = (summary?.profiles.flatMap((p) => p.studies) ?? []).filter((s) => s.report_count > 0);
  const studyKey = studies.map((s) => `${s.id}:${s.last_updated}`).join(",");

  const load = useCallback(
    async (id: string, isActive: () => boolean = () => true) => {
      setLoads((prev) => ({ ...prev, [id]: { state: "loading" } }));
      try {
        const data = await run(() => fetchStudyCombinedReport(id));
        if (isActive()) setLoads((prev) => ({ ...prev, [id]: { state: "loaded", data } }));
      } catch {
        if (isActive()) setLoads((prev) => ({ ...prev, [id]: { state: "failed" } }));
      }
    },
    [run],
  );

  useEffect(() => {
    let active = true;
    const ids = studyKey ? studyKey.split(",").map((x) => x.split(":")[0]!) : [];
    setLoads((prev) => Object.fromEntries(ids.map((id) => [id, prev[id] ?? { state: "loading" }])));
    const queue = [...ids];
    const worker = async () => {
      while (active && queue.length) await load(queue.shift()!, () => active);
    };
    void Promise.all([worker(), worker()]);
    return () => {
      active = false;
    };
  }, [studyKey, load]);

  const loaded = Object.fromEntries(
    Object.entries(loads).flatMap(([id, l]) => (l.state === "loaded" ? [[id, l.data] as const] : [])),
  );
  const ownerOf = (id: string) => summary?.profiles.find((p) => p.studies.some((s) => s.id === id));
  const first = name.split(" ")[0];
  const empty = summary && !summary.total_reports && !history.length;
  const critical = Object.entries(loaded).flatMap(([id, a]) =>
    summariseTests(a.records)
      .filter((t) => t.latest.status === "critical")
      .map((t) => ({
        key: id + t.name,
        who: ownerOf(id)?.full_name,
        name: displayTestName(t.name),
        href: `?study=${id}&test=${encodeURIComponent(t.name)}`,
        valueText: t.latest.valueText,
        unit: t.latest.unit,
        date: t.latest.date,
        rangeText: t.latest.rangeText,
        hasRange: t.latest.low !== null || t.latest.high !== null,
      })),
  );
  const recent = Object.entries(loaded)
    .flatMap(([id, a]) =>
      Array.from(new Set(a.records.map((r) => r.Source_Filename || "Report"))).map((file) => ({
        id,
        file,
        who: ownerOf(id)?.full_name,
        rows: a.records.filter((r) => (r.Source_Filename || "Report") === file),
      })),
    )
    .sort((a, b) => parseMedicalDate(b.rows[0]?.Test_Date) - parseMedicalDate(a.rows[0]?.Test_Date));
  const [latestReport, ...earlierReports] = recent.slice(0, 6);
  const reportsLoading = studies.some((study) => !loads[study.id] || loads[study.id]?.state === "loading");
  const failed = studies.filter((s) => loads[s.id]?.state === "failed");

  return (
    <div className="grid gap-7 md:gap-9">
      {critical.length > 0 && <CriticalAlert items={critical} />}
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-4 border-b pb-5 md:pb-6">
        <div>
          <h1 tabIndex={-1} className="text-[1.75rem] leading-tight font-semibold tracking-[-0.04em] outline-none md:text-[2.625rem]">
            Family reports
          </h1>
          <p className="mt-1.5 text-sm text-muted-foreground">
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
          <CardContent className="grid gap-2">
            <p className="text-xs font-medium text-muted-foreground">What you will see, for example</p>
            <div className="flex items-center justify-between gap-4 rounded-lg border p-3">
              <div className="min-w-0">
                <div className="font-medium">HbA1c</div>
                <div className="text-xs text-muted-foreground">12 Oct 2025 · Lab&apos;s range 4.0 to 5.6 · was 8.4</div>
              </div>
              <div className="text-right">
                <div className="font-semibold tabular-nums">7.9 %</div>
                <div className="text-xs font-medium text-amber-700 dark:text-amber-400">Above range</div>
              </div>
            </div>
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
          {failed.length > 0 && (
            <Alert>
              <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
                Couldn&apos;t check {failed.map((s) => `${ownerOf(s.id)?.full_name ?? ""}'s ${s.name}`).join(", ")}, so
                any flags in {failed.length === 1 ? "it" : "them"} are not shown here.
                <Button variant="outline" size="sm" onClick={() => failed.forEach((s) => void load(s.id))}>
                  Try again
                </Button>
              </AlertDescription>
            </Alert>
          )}
          <section className="grid gap-3" aria-labelledby="recent-reports">
            <h2 id="recent-reports" className="text-xl font-semibold tracking-tight">Recent reports</h2>
            {latestReport ? (
              <div className="grid items-start gap-3 lg:grid-cols-[1.2fr_1fr] lg:gap-4">
                <a
                  href={`?study=${latestReport.id}&report=${encodeURIComponent(latestReport.file)}`}
                  className="group grid gap-5 rounded-lg border border-[#26385e] bg-[#192947] p-4 text-white transition-colors hover:bg-[#223657] md:gap-6 md:p-5 dark:border-[#43557e] dark:bg-[#233454] dark:hover:bg-[#2b3e62]"
                >
                  <div className="flex min-w-0 items-center gap-3">
                    <span className="grid size-10 shrink-0 place-items-center rounded-md border border-white/20 text-[#d9e3ff]">
                      <FileText className="size-[1.125rem]" aria-hidden="true" />
                    </span>
                    <div className="min-w-0">
                      <div className="truncate text-xl leading-tight font-semibold tracking-tight md:text-2xl">{latestReport.who}</div>
                      <div className="mt-0.5 truncate text-sm text-[#c0cce4]">
                        {formatDate(latestReport.rows[0]?.Test_Date)} · {latestReport.rows[0]?.Lab_Name || latestReport.file}
                      </div>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/20 pt-3 text-sm">
                    <span className="text-[#c0cce4]">
                      {plural(latestReport.rows.length, "result")} · {outsideRangeCount(latestReport.rows)} outside range
                    </span>
                    <span className="flex items-center gap-1 font-medium underline-offset-4 group-hover:underline">
                      Open report <ChevronRight className="size-4" aria-hidden="true" />
                    </span>
                  </div>
                </a>
                {earlierReports.length > 0 && (
                  <Card className="gap-0 rounded-lg border py-0 ring-0">
                    <ul className="divide-y">
                      {earlierReports.map(({ id, file, rows, who }) => (
                        <li key={id + file}>
                          <a
                            href={`?study=${id}&report=${encodeURIComponent(file)}`}
                            className="flex min-h-16 items-center gap-3 px-4 py-3 hover:bg-muted/50"
                          >
                            <FileText className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                            <span className="min-w-0 flex-1">
                              <span className="block truncate text-sm font-medium">
                                {who} · {formatDate(rows[0]?.Test_Date)}
                              </span>
                              <span className="block truncate text-xs text-muted-foreground">
                                {outsideRangeCount(rows)} outside range · {rows[0]?.Lab_Name || file}
                              </span>
                            </span>
                            <ChevronRight className="size-4 text-muted-foreground" aria-hidden="true" />
                          </a>
                        </li>
                      ))}
                    </ul>
                  </Card>
                )}
              </div>
            ) : reportsLoading ? (
              <Skeleton className="h-28 w-full" aria-label="Checking your reports" />
            ) : (
              <p className="text-sm text-muted-foreground">
                {failed.length ? "Recent reports could not be loaded." : "Your reports will appear here."}
              </p>
            )}
          </section>
          <section className="grid content-start gap-4">
            <SectionHead title="People" count={summary.profiles.length}>
              <Button variant="ghost" size="sm" asChild>
                <a href="?view=upload&newPerson=1">
                  <UserPlus /> Add someone
                </a>
              </Button>
            </SectionHead>
            <div className="grid items-start gap-4 xl:grid-cols-2">
              {summary.profiles.map((p) => {
                const own = p.studies.filter((s) => s.report_count > 0);
                return (
                  <Card key={p.profile_id} id={`person-${p.profile_id}`} className="scroll-mt-20 gap-3 rounded-lg border ring-0">
                    <CardHeader className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex min-w-0 items-center gap-3">
                        <Initials name={p.full_name} className="size-10 rounded-md text-sm text-muted-foreground" />
                        <div className="min-w-0">
                          <CardTitle className="font-semibold">{p.full_name}</CardTitle>
                          <CardDescription>
                            {p.relationship === "self" ? "You" : relationshipLabel(p.relationship)}
                            {" · "}{plural(p.studies.reduce((n, s) => n + s.report_count, 0), "report")}
                            {p.studies[0]?.consistent_lab_name && ` · ${p.studies[0].consistent_lab_name}`}
                          </CardDescription>
                        </div>
                      </div>
                      <CardAction className="flex gap-1">
                        <Button variant="ghost" size="sm" asChild>
                          <a href={`?view=upload&profile=${p.profile_id}`}>
                            <Plus aria-hidden="true" />
                            <span className="sr-only sm:not-sr-only">Add reports</span>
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
                              <DropdownMenuItem variant="destructive" onSelect={() => setRemoving(p)}>
                                <Trash2 /> Remove {p.full_name}
                              </DropdownMenuItem>
                            </DropdownMenuContent>
                          </DropdownMenu>
                        )}
                      </CardAction>
                    </CardHeader>
                    <CardContent>
                      {!own.length && <p className="text-sm text-muted-foreground">No reports yet.</p>}
                      {own.map((study) => {
                        const l = loads[study.id];
                        const tests = l?.state === "loaded" ? summariseTests(l.data.records) : null;
                        const attention = tests ? recentAttention(tests) : [];
                        return (
                          <div key={study.id} className="grid gap-3 border-t py-3 last:pb-0">
                            <div className="flex items-center justify-between gap-3">
                              <div className="min-w-0">
                                <div className="truncate font-semibold">{displayStudyName(study.name)}</div>
                                <div className="text-xs text-muted-foreground">
                                  {plural(study.report_count, "report")} ·{" "}
                                  {study.range_start && study.range_end && study.range_start !== study.range_end
                                    ? `${formatDate(study.range_start)} to ${formatDate(study.range_end)}`
                                    : formatDate(study.range_end || study.range_start)}
                                </div>
                              </div>
                              <Button variant="ghost" size="sm" asChild>
                                <a href={`?study=${study.id}`} className="text-primary">
                                  View results <ChevronRight />
                                </a>
                              </Button>
                            </div>
                            {tests ? (
                              <CountBar tests={tests} />
                            ) : l?.state === "failed" ? (
                              <p className="text-sm text-muted-foreground">
                                Couldn&apos;t check these results.{" "}
                                <button className="underline underline-offset-4" onClick={() => void load(study.id)}>
                                  Try again
                                </button>
                              </p>
                            ) : (
                              <Skeleton className="h-8 w-full" aria-label="Checking these results" />
                            )}
                            {attention.length > 0 && (
                              <div className="-mx-4 border-t">
                                <p className="px-4 pt-3 text-xs font-medium text-muted-foreground">Most recent flags</p>
                                <ul className="divide-y">
                                  {attention.slice(0, 3).map((t) => (
                                    <ResultRow key={t.name} test={t} base={`?study=${study.id}`} compact />
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </CardContent>
                  </Card>
                );
              })}
            </div>
          </section>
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
                        <ChevronRight className="size-4 text-muted-foreground" aria-hidden="true" />
                      </a>
                    </li>
                  ))}
                </ul>
              </Card>
            </section>
          )}
        </>
      )}
      <AlertDialog open={removing !== null} onOpenChange={(o) => !o && !busy && setRemoving(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Remove {removing?.full_name}?</AlertDialogTitle>
            <AlertDialogDescription>
              This deletes {removing?.full_name} and all of their{" "}
              {plural(removing?.studies.reduce((n, s) => n + s.report_count, 0) ?? 0, "report")} and results. It cannot
              be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busy}>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={busy}
              onClick={async (e) => {
                e.preventDefault();
                if (!removing) return;
                setBusy(true);
                try {
                  await run(() => deleteProfile(removing.profile_id));
                  setRemoving(null);
                  reload();
                } catch (err) {
                  setError(err instanceof Error ? err.message : `Could not remove ${removing.full_name}.`);
                  setRemoving(null);
                } finally {
                  setBusy(false);
                }
              }}
            >
              {busy ? "Removing..." : `Remove ${removing?.full_name}`}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <Disclaimer />
    </div>
  );
}
