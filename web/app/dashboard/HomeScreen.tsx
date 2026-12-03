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
import { formatDate, plural } from "@/lib/format";
import { parseMedicalDate } from "@/lib/medicalDate";
import { recentAttention } from "@/lib/resultPresentation";
import { buildUserInitials, relationshipLabel } from "./helpers";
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

type Load = { state: "loading" } | { state: "failed" } | { state: "loaded"; data: AnalysisResponse };
type Profile = DashboardSummary["profiles"][number];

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
  const hour = new Date().getHours();
  const empty = summary && !summary.total_reports && !history.length;
  const critical = Object.entries(loaded).flatMap(([id, a]) =>
    summariseTests(a.records)
      .filter((t) => t.latest.status === "critical")
      .map((t) => ({
        key: id + t.name,
        who: ownerOf(id)?.full_name,
        name: t.name,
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
  const failed = studies.filter((s) => loads[s.id]?.state === "failed");

  return (
    <div className="grid gap-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 tabIndex={-1} className="text-2xl font-semibold tracking-tight outline-none md:text-3xl">
            Good {hour < 12 ? "morning" : hour < 17 ? "afternoon" : "evening"}, {first}
          </h1>
          <p className="mt-1 text-sm text-muted-foreground md:text-base">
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
          <CriticalAlert items={critical} />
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
          <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_20rem]">
            <section className="grid content-start gap-4">
              <SectionHead title="People" count={summary.profiles.length} />
              {summary.profiles.map((p) => {
                const own = p.studies.filter((s) => s.report_count > 0);
                return (
                  <Card key={p.profile_id} id={`person-${p.profile_id}`} className="scroll-mt-20">
                    <CardHeader className="flex flex-col gap-3 sm:grid">
                      <div className="flex min-w-0 items-center gap-3">
                        <Avatar className="size-10">
                          <AvatarFallback>{buildUserInitials(p.full_name)}</AvatarFallback>
                        </Avatar>
                        <div className="min-w-0">
                          <CardTitle className="flex flex-wrap items-center gap-2">
                            {p.full_name}
                            <Badge variant="secondary">{p.relationship === "self" ? "You" : relationshipLabel(p.relationship)}</Badge>
                          </CardTitle>
                          <CardDescription>
                            {plural(p.studies.reduce((n, s) => n + s.report_count, 0), "report")}
                            {p.studies[0]?.consistent_lab_name && ` · ${p.studies[0].consistent_lab_name}`}
                          </CardDescription>
                        </div>
                      </div>
                      <CardAction className="col-start-auto row-start-auto flex gap-1 self-start justify-self-start sm:col-start-2 sm:row-span-2 sm:row-start-1 sm:justify-self-end">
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
                              <DropdownMenuItem variant="destructive" onSelect={() => setRemoving(p)}>
                                <Trash2 /> Remove {p.full_name}
                              </DropdownMenuItem>
                            </DropdownMenuContent>
                          </DropdownMenu>
                        )}
                      </CardAction>
                    </CardHeader>
                    <CardContent className="grid gap-4">
                      {!own.length && <p className="text-sm text-muted-foreground">No reports yet.</p>}
                      {own.map((study) => {
                        const l = loads[study.id];
                        const tests = l?.state === "loaded" ? summariseTests(l.data.records) : null;
                        const attention = tests ? recentAttention(tests) : [];
                        return (
                          <div key={study.id} className="grid gap-3 rounded-lg border p-4">
                            <div className="flex items-center justify-between gap-3">
                              <div className="min-w-0">
                                <div className="truncate font-medium">{study.name}</div>
                                <div className="text-xs text-muted-foreground">
                                  {plural(study.report_count, "report")} ·{" "}
                                  {study.range_start && study.range_end && study.range_start !== study.range_end
                                    ? `${formatDate(study.range_start)} to ${formatDate(study.range_end)}`
                                    : formatDate(study.range_end || study.range_start)}
                                </div>
                              </div>
                              <Button variant="outline" size="sm" asChild>
                                <a href={`?study=${study.id}`}>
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
                              <div className="-mx-4 -mb-4 border-t">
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
            </section>
            <aside className="grid content-start gap-4">
              <SectionHead title="Recent reports" />
              <Card className="gap-0 py-0">
                {recent.length ? (
                  <ul className="divide-y">
                    {recent.slice(0, 6).map(({ id, file, rows, who }) => (
                      <li key={id + file}>
                        <a
                          href={`?study=${id}&report=${encodeURIComponent(file)}`}
                          className="flex items-center gap-3 px-4 py-3 hover:bg-muted/50"
                        >
                          <FileText className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                          <span className="min-w-0 flex-1">
                            <span className="block truncate text-sm font-medium">
                              {who} · {formatDate(rows[0]?.Test_Date)}
                            </span>
                            <span className="block truncate text-xs text-muted-foreground">
                              {rows.filter((r) => ["high", "low", "critical"].includes(normalizeStatus(r.Status))).length} outside
                              range · {rows[0]?.Lab_Name || file}
                            </span>
                          </span>
                          <ChevronRight className="size-4 text-muted-foreground" aria-hidden="true" />
                        </a>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="p-4 text-sm text-muted-foreground">
                    {studies.some((s) => loads[s.id]?.state !== "loaded") ? "Checking your reports..." : "Your reports will appear here."}
                  </p>
                )}
              </Card>
              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <UserPlus className="size-4" aria-hidden="true" /> Add someone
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
