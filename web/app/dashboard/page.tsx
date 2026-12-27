"use client";
import dynamic from "next/dynamic";
import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { clearAuthPresenceCookie, useAuth } from "@/lib/auth-context";
import {
  createProfile,
  fetchStudiesDashboard,
  fetchReportHistory,
  fetchStudyCombinedReport,
  fetchReportById,
  type DashboardSummary,
  type AnalysisHistoryItem,
  type AnalysisResponse,
  type ReportJob,
} from "@/lib/api";
import { summariseTests, summariseReportTests, summariseStudy, doctorList } from "@/lib/results";
import { displayStudyName, displayTestName, formatDate, plural } from "@/lib/format";
import AppShell from "./AppShell";
import HomeScreen from "./HomeScreen";
import ResultsScreen from "./ResultsScreen";
import ReportResults from "./ReportResults";
import TestScreen from "./TestScreen";
import StudyActions from "./StudyActions";
import VerifyEmailPanel from "./VerifyEmailPanel";
import { AskPrompt, AskProvider } from "./ask";
import { buildReportLinks } from "./reportLinks";
import { LoadingCards, Disclaimer } from "./ui";
import { toast } from "sonner";
import { ArrowLeft, ChevronDown, ClipboardCopy, FileDown, FileSpreadsheet, FileText, Stethoscope, Upload } from "lucide-react";
import DoctorBrief from "./DoctorBrief";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { relationshipLabel } from "./helpers";
import { useMode } from "./mode";
import { useTokenRetry } from "./useTokenRetry";
import { ACTIVE_JOB_KEY } from "./types";
import { useUploadJob } from "./useUploadJob";

// Loaded only when their screen opens, to keep the first dashboard load small.
const UploadScreen = dynamic(() => import("./UploadScreen"), { loading: LoadingCards });
const DemoUpload = dynamic(() => import("../demo/DemoUpload"), { loading: LoadingCards });
const AccountScreen = dynamic(() => import("./AccountScreen"), { loading: LoadingCards });

export default function DashboardPage() {
  const auth = useAuth();
  const { path, demo } = useMode();
  const run = useTokenRetry();
  const [params, setParams] = useState(() => new URLSearchParams());
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [history, setHistory] = useState<AnalysisHistoryItem[]>([]);
  // The loaded result remembers which page it belongs to, so a new page never shows the previous page's results.
  const [loaded, setLoaded] = useState<{ target: string; data: AnalysisResponse } | null>(null);
  const [loadError, setLoadError] = useState("");
  const [retryKey, setRetryKey] = useState(0);
  // After a navigation: where to scroll (a saved position on Back, or a #section) and whether to move focus to the new heading.
  const after = useRef<{ scrollY?: number; hash?: string; focus?: boolean }>({});
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loadingResult, setLoadingResult] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState("");
  const [briefOpen, setBriefOpen] = useState(false);
  const [slowSignIn, setSlowSignIn] = useState(false);
  // Signing out on purpose: do not carry this page over to whoever signs in next.
  const leaving = useRef(false);
  const navigate = useCallback((url: string) => {
    window.history.replaceState({ ...window.history.state, scrollY: window.scrollY }, "");
    window.history.pushState(null, "", url);
    const hash = new URL(url, window.location.href).hash;
    after.current = { hash: hash || undefined, focus: true };
    setParams(new URLSearchParams(window.location.search));
    if (!hash) window.scrollTo(0, 0);
  }, []);
  useEffect(() => {
    const click = (event: MouseEvent) => {
      if (
        event.defaultPrevented ||
        event.button !== 0 ||
        event.ctrlKey ||
        event.metaKey ||
        event.shiftKey ||
        event.altKey
      )
        return;
      const link = (event.target as Element).closest<HTMLAnchorElement>(
        "a[href]",
      );
      if (!link || link.target || link.hasAttribute("download")) return;
      const url = new URL(link.href, location.href);
      if (url.origin !== location.origin || url.pathname !== path)
        return;
      // A link to a section of this same page: let the browser scroll to it.
      if (url.search === location.search && url.hash) return;
      event.preventDefault();
      navigate(url.pathname + url.search + url.hash);
    };
    document.addEventListener("click", click);
    return () => document.removeEventListener("click", click);
  }, [navigate, path]);
  useEffect(() => {
    if (!demo && localStorage.getItem(ACTIVE_JOB_KEY))
      window.history.replaceState(null, "", `${path}?view=upload`);
    setParams(new URLSearchParams(window.location.search));
    const pop = (event: PopStateEvent) => {
      after.current = { scrollY: (event.state as { scrollY?: number } | null)?.scrollY ?? 0 };
      setParams(new URLSearchParams(window.location.search));
    };
    window.addEventListener("popstate", pop);
    return () => window.removeEventListener("popstate", pop);
  }, [demo, path]);
  useEffect(() => {
    if (auth.loading || auth.user || leaving.current) return;
    window.location.replace(`/login?next=${encodeURIComponent(window.location.pathname + window.location.search)}`);
  }, [auth.loading, auth.user]);
  const waitingForSignIn = auth.loading || !auth.user;
  useEffect(() => {
    if (!waitingForSignIn) return;
    const timer = setTimeout(() => setSlowSignIn(true), 8_000);
    return () => clearTimeout(timer);
  }, [waitingForSignIn]);
  const reload = useCallback(async () => {
    setError("");
    try {
      const hasSelf = (d: DashboardSummary) => d.profiles.some((p) => p.relationship === "self");
      let [dashboard, reportHistory] = await run(() =>
        Promise.all([fetchStudiesDashboard(), fetchReportHistory()]),
      );
      if (!hasSelf(dashboard)) {
        // A new account. Another tab may create the profile at the same time, so check again either way.
        const failure = await run(() =>
          createProfile({
            full_name: auth.user?.displayName || auth.user?.email?.split("@")[0] || "Me",
            relationship: "self",
          }),
        ).then(() => null, (e: unknown) => e);
        dashboard = await run(fetchStudiesDashboard);
        if (failure && !hasSelf(dashboard)) throw failure;
      }
      setSummary(dashboard);
      setHistory(reportHistory);
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : "We could not load your reports. Check your connection and try again.",
      );
    }
  }, [run, auth.user]);
  useEffect(() => {
    if (auth.user && auth.emailVerified) void reload();
  }, [auth.user, auth.emailVerified, reload]);
  const study = params.get("study"),
    saved = params.get("analysis"),
    view = params.get("view"),
    report = params.get("report");
  const target = study ? `study-${study}` : saved ? `history-${saved}` : "";
  const base = study
    ? `?study=${encodeURIComponent(study)}`
    : `?analysis=${saved}`;
  useEffect(() => {
    // Wait for Firebase to restore the sign-in: asking before it has would read as an expired session.
    if (
      !auth.user ||
      !auth.emailVerified ||
      view === "upload" ||
      (!study && !saved)
    )
      return;
    let active = true;
    const loadingFor = study ? `study-${study}` : `history-${saved}`;
    setLoadingResult(true);
    setLoadError("");
    void run(() =>
      study ? fetchStudyCombinedReport(study) : fetchReportById(Number(saved)),
    )
      .then((a) => {
        if (active) setLoaded({ target: loadingFor, data: a });
      })
      .catch((e) => {
        if (active)
          setLoadError(
            e instanceof Error && e.message
              ? e.message
              : "These results could not be opened.",
          );
      })
      .finally(() => {
        if (active) setLoadingResult(false);
      });
    return () => {
      active = false;
    };
  }, [auth.user, study, saved, view, run, auth.emailVerified, retryKey]);
  const analysis = loaded && loaded.target === target ? loaded.data : null;
  const completed = useCallback(
    (j: ReportJob) => {
      void reload();
      if (!(j.progress.warnings?.length || j.progress.notes?.length)) {
        setNotice(`${plural(j.source_filenames.length, "report")} added`);
        if (
          new URLSearchParams(window.location.search).get("view") === "upload"
        )
          navigate(
            j.study_id
              ? `${path}?study=${j.study_id}`
              : `${path}?analysis=${j.analysis_id}`,
          );
      }
    },
    [reload, navigate, path],
  );
  const upload = useUploadJob(
    !demo && !!auth.user && auth.emailVerified,
    run,
    completed,
  );
  const allTests = useMemo(
    () => summariseTests(analysis?.records ?? []),
    [analysis],
  );
  const reportRecords = useMemo(
    () =>
      report && analysis
        ? analysis.records.filter((r) => (r.Source_Filename || "Report") === report)
        : null,
    [analysis, report],
  );
  // One report: its own readings, compared only with readings dated before it.
  const tests = useMemo(
    () => (reportRecords && analysis ? summariseReportTests(analysis.records, reportRecords) : allTests),
    [reportRecords, analysis, allTests],
  );
  const reportLinks = useMemo(() => buildReportLinks(analysis?.records ?? [], base, path), [analysis, base, path]);
  const reportBase = report ? `${base}&report=${encodeURIComponent(report)}` : base;
  const selectedTest = tests.find((t) => t.name === params.get("test"));
  const personGroup = summary?.profiles.find((p) =>
    p.studies.some((s) => s.id === study),
  );
  const studyInfo = personGroup?.studies.find((s) => s.id === study);
  const person =
    personGroup?.full_name || analysis?.patient_info.name || "Your";
  const studyName =
    (studyInfo?.name && displayStudyName(studyInfo.name)) || `Report of ${formatDate(analysis?.patient_info.date)}`;
  const reportTitle = reportRecords
    ? `Lab report · ${formatDate(reportRecords[0]?.Test_Date)}`
    : null;
  const studyTitle = studyName;
  const stats = summariseStudy(tests);
  // Once the new page has rendered: restore the scroll position on Back, scroll to a #section, and move focus to the heading.
  useEffect(() => {
    const a = after.current;
    if (!a.hash && a.scrollY === undefined && !a.focus) return;
    if ((study || saved) && !view && !analysis && !loadError) return;
    after.current = {};
    requestAnimationFrame(() => {
      if (a.hash) document.getElementById(a.hash.slice(1))?.scrollIntoView();
      else if (a.scrollY !== undefined) window.scrollTo(0, a.scrollY);
      if (a.focus) document.querySelector<HTMLElement>("#main-content h1")?.focus({ preventScroll: true });
    });
  }, [params, analysis, summary, loadError, study, saved, view]);
  useEffect(() => {
    if (analysis && params.has("test") && !selectedTest) {
      setNotice(report ? "That test is not in this report." : "That test is not in this study.");
      navigate(`${path}${reportBase}`);
    }
  }, [analysis, params, selectedTest, report, reportBase, navigate, path]);
  useEffect(() => {
    if (!notice) return;
    toast(notice);
    setNotice("");
  }, [notice]);
  useEffect(() => {
    if (exportError) toast.error(exportError);
  }, [exportError]);
  async function download(kind: "pdf" | "excel") {
    if (!analysis || exporting) return;
    setExporting(true);
    setExportError("");
    try {
      // Both files cover every report in the study, read the same way as the app.
      const input = {
        person: personGroup?.full_name || analysis.patient_info.name || "Lab results",
        title: studyTitle,
        tests: allTests,
      };
      const blob =
        kind === "excel"
          ? await (await import("@/lib/excel")).generateExcelReport(input)
          : (await import("@/lib/pdf")).generateClinicalPdfReport(input);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `LabTrail ${studyTitle} ${new Date().toISOString().slice(0, 10)}.${kind === "pdf" ? "pdf" : "xlsx"}`.replace(/[\\/:*?"<>|]/g, "-");
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      setExportError(
        e instanceof Error
          ? e.message
          : "Could not prepare the download. Please try again.",
      );
    } finally {
      setExporting(false);
    }
  }
  const logout = async () => {
    leaving.current = true;
    await auth.logout();
    window.location.assign("/login");
  };
  if (auth.loading || !auth.user)
    return (
      <main className="mx-auto grid max-w-5xl gap-6 p-4 md:p-8">
        {slowSignIn && (
          <Alert role="status">
            <AlertDescription className="grid gap-3">
              Checking your sign-in is taking longer than usual. The connection may be slow.
              <span className="flex flex-wrap gap-2">
                <Button size="sm" onClick={() => window.location.reload()}>
                  Reload
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    clearAuthPresenceCookie();
                    window.location.assign("/login");
                  }}
                >
                  Go to sign-in
                </Button>
                <Button size="sm" variant="outline" asChild>
                  <a href="/demo">Look at the demo</a>
                </Button>
              </span>
            </AlertDescription>
          </Alert>
        )}
        <LoadingCards />
      </main>
    );
  if (!auth.emailVerified)
    return (
      <VerifyEmailPanel
        email={auth.user.email}
        onContinue={auth.refreshEmailVerified}
        onResend={auth.resendVerificationEmail}
        onSignOut={() => void logout()}
      />
    );
  const userName = auth.user.displayName || auth.user.email?.split("@")[0] || "You";
  const reportCount = analysis
    ? analysis.combined_report_file_names?.length || new Set(analysis.records.map((r) => r.Source_Filename)).size
    : 0;
  const who = personGroup
    ? `${person} · ${personGroup.relationship === "self" ? "You" : relationshipLabel(personGroup.relationship)}`
    : person;
  const personHref = personGroup ? `${path}#person-${personGroup.profile_id}` : path;
  const crumb = (href: string, label: string, className = "") => (
    <a href={href} className={`truncate text-muted-foreground hover:text-foreground ${className}`}>
      {label}
    </a>
  );
  const sep = (className = "") => (
    <span aria-hidden="true" className={`text-muted-foreground ${className}`}>
      /
    </span>
  );
  const pageLabel = (selectedTest && displayTestName(selectedTest.name)) || reportTitle || studyTitle;
  const title =
    view === "upload" ? (
      <span className="font-medium">Add reports</span>
    ) : view === "account" ? (
      <span className="font-medium">Account and data</span>
    ) : target ? (
      <nav aria-label="Breadcrumb">
        <ol className="flex min-w-0 items-center gap-1.5">
          <li className="hidden min-w-0 sm:flex sm:items-center sm:gap-1.5">
            {crumb(personHref, who)}
            {sep()}
          </li>
          {(selectedTest || reportTitle) && (
            <li className={`${reportTitle ? "hidden sm:flex" : "flex"} min-w-0 items-center gap-1.5`}>
              {crumb(`${path}${base}`, studyTitle, "max-w-32 sm:max-w-none")}
              {sep()}
            </li>
          )}
          <li className="min-w-0 truncate font-medium" aria-current="page">
            {pageLabel}
          </li>
        </ol>
      </nav>
    ) : (
      <span className="font-medium">Home</span>
    );
  const addHref = `?view=upload&study=${study}&profile=${personGroup?.profile_id || ""}`;
  const actions =
    target && analysis && !selectedTest ? (
      <>
        {study && (
          <Button size="sm" asChild className="hidden sm:inline-flex">
            <a href={addHref}>
              <Upload /> Add reports
            </a>
          </Button>
        )}
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button size="sm" variant="outline" disabled={exporting} className="max-sm:size-9 max-sm:px-0" aria-label="Export and add">
              <FileDown className="sm:hidden" />
              <span className="hidden sm:inline">{exporting ? "Preparing..." : "Export"}</span>
              <ChevronDown className="hidden sm:block" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-64">
            {study && (
              <DropdownMenuItem asChild className="sm:hidden">
                <a href={addHref}>
                  <Upload /> Add reports for {person.split(" ")[0]}
                </a>
              </DropdownMenuItem>
            )}
            <DropdownMenuItem onSelect={() => setBriefOpen(true)}>
              <Stethoscope /> Doctor brief
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={() => void download("pdf")}>
              <FileDown /> {report ? "Download combined summary (PDF)" : "Download summary (PDF)"}
            </DropdownMenuItem>
            <DropdownMenuItem
              onSelect={async () => {
                try {
                  await navigator.clipboard.writeText(
                    `${person}\n${studyTitle}\n${formatDate(stats.latestReportDate)}\n${doctorList(tests).join("\n")}`,
                  );
                  setNotice("Flagged results copied");
                } catch {
                  setExportError("Could not copy the flagged results. Please try again.");
                }
              }}
            >
              <ClipboardCopy /> Copy flagged results
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={() => void download("excel")}>
              <FileSpreadsheet /> {report ? "Download combined results (Excel)" : "Download every result (Excel)"}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
        <DoctorBrief
          key={target + (report ?? "")}
          open={briefOpen}
          onOpenChange={setBriefOpen}
          person={person}
          studyTitle={reportTitle ?? studyTitle}
          tests={tests}
          latestDate={stats.latestReportDate}
          exporting={exporting}
          onPdf={() => void download("pdf")}
        />
        {study && !demo && (
          <StudyActions
            id={study}
            title={studyTitle}
            count={reportCount}
            run={run}
            deleted={async () => {
              await reload();
              navigate(path);
            }}
            renamed={async () => {
              await reload();
            }}
          />
        )}
      </>
    ) : null;
  const heading = (text: string, sub: string) => (
    <div>
      <h1 tabIndex={-1} className="text-2xl font-semibold tracking-tight outline-none md:text-3xl">
        {text}
      </h1>
      <p className="mt-1 text-sm text-muted-foreground md:text-base">{sub}</p>
    </div>
  );
  return (
    <AppShell
      name={userName}
      email={auth.user.email || ""}
      summary={summary}
      params={params}
      title={title}
      actions={actions}
      logout={() => void logout()}
    >
      <div className="grid gap-6">
        {error && view !== "upload" && (
          <Alert variant="destructive">
            <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
              {error}
              <Button variant="outline" size="sm" onClick={() => void reload()}>
                Try again
              </Button>
            </AlertDescription>
          </Alert>
        )}
        {upload.busy && view !== "upload" && (
          <Alert role="status">
            <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
              Reading reports. {upload.job?.progress.processed ?? 0} finished.
              <Button variant="link" size="sm" asChild className="px-0">
                <a href="?view=upload">View progress</a>
              </Button>
            </AlertDescription>
          </Alert>
        )}
        {demo && (view === "upload" || view === "account") ? (
          <DemoUpload />
        ) : view === "upload" ? (
          <UploadScreen params={params} upload={upload} run={run} reload={() => void reload()} />
        ) : view === "account" ? (
          <AccountScreen runWithTokenRetry={run} onAccountDeleted={() => window.location.assign("/login")} />
        ) : target ? (
          <AskProvider key={target} person={person} scope={studyTitle} target={target} test={selectedTest?.name} reportLinks={reportLinks} run={run}>
            {loadError ? (
              <div className="grid max-w-xl gap-4">
                {heading("These results could not be opened", loadError)}
                <div className="flex gap-2">
                  <Button onClick={() => setRetryKey((k) => k + 1)}>Try again</Button>
                  <Button variant="outline" asChild>
                    <a href={path}>Back to home</a>
                  </Button>
                </div>
              </div>
            ) : loadingResult || !analysis ? (
              <LoadingCards />
            ) : (
              <div className="grid gap-6">
                {selectedTest
                  ? heading(
                      displayTestName(selectedTest.name),
                      `${who} · ${selectedTest.category}${selectedTest.printedNames.length ? ` · On the report as ${selectedTest.printedNames.join(", ")}` : ""}`,
                    )
                  : reportTitle
                    ? (
                      <header className="grid gap-4 rounded-xl border border-hero-border bg-hero p-5 text-hero-foreground md:grid-cols-[minmax(0,1fr)_auto] md:items-start md:p-6">
                        <div className="min-w-0">
                          <div className="text-sm font-medium text-hero-muted">{who}</div>
                          <h1 tabIndex={-1} className="mt-1 text-2xl font-semibold tracking-tight outline-none md:text-3xl">
                            {reportTitle}
                          </h1>
                          <p className="mt-1 text-sm text-hero-muted">{reportRecords?.[0]?.Lab_Name || "Lab not recorded"}</p>
                          <p className="mt-3 flex items-start gap-2 text-xs text-hero-muted [overflow-wrap:anywhere]">
                            <FileText className="size-4 shrink-0" aria-hidden="true" /> {report}
                          </p>
                        </div>
                        <a href={`${path}${base}#reports`} className="inline-flex w-fit items-center gap-2 text-sm font-medium underline-offset-4 hover:underline">
                          <ArrowLeft className="size-4" aria-hidden="true" /> {study ? "All reports in this study" : "Back to analysis"}
                        </a>
                      </header>
                    )
                    : heading(
                        studyTitle,
                        `${who} · ${plural(reportCount, "report")} · ${stats.earliestReportDate && stats.earliestReportDate !== stats.latestReportDate ? `${formatDate(stats.earliestReportDate)} to ` : ""}${formatDate(stats.latestReportDate)}${studyInfo?.consistent_lab_name ? ` · ${studyInfo.consistent_lab_name}` : ""}`,
                      )}
                {selectedTest ? (
                  <div className="grid gap-6">
                    {reportTitle && (
                      <div className="flex flex-wrap gap-x-5 gap-y-2 text-sm font-medium text-primary">
                        <a href={`${path}${reportBase}`} className="inline-flex items-center gap-2 hover:underline">
                          <ArrowLeft className="size-4" aria-hidden="true" /> Back to report
                        </a>
                        <a href={`${path}${base}&test=${encodeURIComponent(selectedTest.name)}`} className="hover:underline">
                          View full test history
                        </a>
                      </div>
                    )}
                    <TestScreen test={selectedTest} base={base} report={!!reportTitle} />
                    <AskPrompt />
                  </div>
                ) : reportTitle ? (
                  <ReportResults
                    key={reportBase}
                    tests={tests}
                    base={reportBase}
                    ask={<AskPrompt />}
                  />
                ) : (
                  <ResultsScreen
                    key={target}
                    analysis={analysis}
                    tests={tests}
                    base={base}
                    ask={<AskPrompt />}
                  />
                )}
                <Disclaimer />
              </div>
            )}
          </AskProvider>
        ) : error && !summary ? null : (
          <HomeScreen name={userName} summary={summary} history={history} reload={() => void reload()} run={run} />
        )}
      </div>
    </AppShell>
  );
}
