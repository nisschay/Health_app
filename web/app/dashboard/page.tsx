"use client";
import { useState, useEffect, useCallback, useMemo } from "react";
import { useAuth } from "@/lib/auth-context";
import {
  fetchProfiles,
  createProfile,
  fetchStudiesDashboard,
  fetchReportHistory,
  fetchStudyCombinedReport,
  fetchReportById,
  exportExcel,
  type DashboardSummary,
  type AnalysisHistoryItem,
  type AnalysisResponse,
  type ReportJob,
} from "@/lib/api";
import { summariseTests, summariseStudy, doctorList } from "@/lib/results";
import { formatDate } from "@/lib/format";
import AppShell from "./AppShell";
import HomeScreen from "./HomeScreen";
import UploadScreen from "./UploadScreen";
import ResultsScreen from "./ResultsScreen";
import TestScreen from "./TestScreen";
import StudyActions from "./StudyActions";
import AssistantPanel from "./AssistantPanel";
import AccountScreen from "./AccountScreen";
import VerifyEmailPanel from "./VerifyEmailPanel";
import { LoadingCards, Disclaimer } from "./ui";
import { toast } from "sonner";
import { ChevronDown, ClipboardCopy, FileDown, FileSpreadsheet, Upload } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { relationshipLabel } from "./helpers";
import { useTokenRetry } from "./useTokenRetry";
import { ACTIVE_JOB_KEY } from "./types";
import { useUploadJob } from "./useUploadJob";
export default function DashboardPage() {
  const auth = useAuth();
  const run = useTokenRetry();
  const [params, setParams] = useState(() => new URLSearchParams());
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [history, setHistory] = useState<AnalysisHistoryItem[]>([]);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loadingResult, setLoadingResult] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState("");
  const navigate = useCallback((url: string) => {
    window.history.pushState(null, "", url);
    setParams(new URLSearchParams(window.location.search));
    window.scrollTo(0, 0);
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
      if (url.origin !== location.origin || url.pathname !== "/dashboard")
        return;
      event.preventDefault();
      navigate(url.pathname + url.search);
    };
    document.addEventListener("click", click);
    return () => document.removeEventListener("click", click);
  }, [navigate]);
  useEffect(() => {
    if (localStorage.getItem(ACTIVE_JOB_KEY))
      window.history.replaceState(null, "", "/dashboard?view=upload");
    setParams(new URLSearchParams(window.location.search));
    const pop = () => setParams(new URLSearchParams(window.location.search));
    window.addEventListener("popstate", pop);
    return () => window.removeEventListener("popstate", pop);
  }, []);
  useEffect(() => {
    if (!auth.loading && !auth.user) window.location.replace("/login");
  }, [auth.loading, auth.user]);
  const reload = useCallback(async () => {
    setError("");
    try {
      const profiles = await run(fetchProfiles);
      if (!profiles.some((p) => p.relationship === "self"))
        await run(() =>
          createProfile({
            full_name:
              auth.user?.displayName || auth.user?.email?.split("@")[0] || "Me",
            relationship: "self",
          }),
        );
      const [s, h] = await run(() =>
        Promise.all([fetchStudiesDashboard(), fetchReportHistory()]),
      );
      setSummary(s);
      setHistory(h);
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
    view = params.get("view");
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
    setLoadingResult(true);
    setAnalysis(null);
    void run(() =>
      study ? fetchStudyCombinedReport(study) : fetchReportById(Number(saved)),
    )
      .then((a) => {
        if (active) setAnalysis(a);
      })
      .catch(() => {
        if (active) {
          setNotice("That study could not be opened.");
          navigate("/dashboard");
        }
      })
      .finally(() => {
        if (active) setLoadingResult(false);
      });
    return () => {
      active = false;
    };
  }, [auth.user, study, saved, view, run, navigate, auth.emailVerified]);
  const completed = useCallback(
    (j: ReportJob) => {
      void reload();
      if (!(j.progress.warnings?.length || j.progress.notes?.length)) {
        setNotice(`${j.source_filenames.length} reports added`);
        if (
          new URLSearchParams(window.location.search).get("view") === "upload"
        )
          navigate(
            j.study_id
              ? `/dashboard?study=${j.study_id}`
              : `/dashboard?analysis=${j.analysis_id}`,
          );
      }
    },
    [reload, navigate],
  );
  const upload = useUploadJob(
    !!auth.user && auth.emailVerified,
    run,
    completed,
  );
  const tests = useMemo(
    () => summariseTests(analysis?.records ?? []),
    [analysis],
  );
  const selectedTest = tests.find((t) => t.name === params.get("test"));
  const personGroup = summary?.profiles.find((p) =>
    p.studies.some((s) => s.id === study),
  );
  const studyInfo = personGroup?.studies.find((s) => s.id === study);
  const person =
    personGroup?.full_name || analysis?.patient_info.name || "Your";
  const studyTitle =
    studyInfo?.name || `Report of ${formatDate(analysis?.patient_info.date)}`;
  const stats = summariseStudy(tests);
  useEffect(() => {
    if (analysis && params.has("test") && !selectedTest) {
      setNotice("That test is not in this study.");
      navigate(`/dashboard${base}`);
    }
  }, [analysis, params, selectedTest, base, navigate]);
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
      const blob =
        kind === "excel"
          ? await run(() =>
              exportExcel(analysis.records, analysis.patient_info),
            )
          : (await import("@/lib/pdf")).generateClinicalPdfReport(analysis);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `LabTrail-results.${kind === "pdf" ? "pdf" : "xlsx"}`;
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
    await auth.logout();
    window.location.assign("/login");
  };
  if (auth.loading || !auth.user)
    return (
      <main className="mx-auto max-w-5xl p-8">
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
  const crumb = (href: string, label: string) => (
    <a href={href} className="text-muted-foreground hover:text-foreground">
      {label}
    </a>
  );
  const title =
    view === "upload" ? (
      <span className="font-medium">Add reports</span>
    ) : view === "account" ? (
      <span className="font-medium">Account and data</span>
    ) : target ? (
      <span className="flex min-w-0 items-center gap-1.5">
        {crumb("/dashboard", who)}
        <span className="text-muted-foreground">/</span>
        {selectedTest ? (
          <>
            {crumb(`/dashboard${base}`, studyTitle)}
            <span className="text-muted-foreground">/</span>
            <span className="truncate font-medium">{selectedTest.name}</span>
          </>
        ) : (
          <span className="truncate font-medium">{studyTitle}</span>
        )}
      </span>
    ) : (
      <span className="font-medium">Home</span>
    );
  const actions =
    target && analysis && !selectedTest ? (
      <>
        {study && (
          <Button size="sm" asChild className="hidden sm:inline-flex">
            <a href={`?view=upload&study=${study}&profile=${personGroup?.profile_id || ""}`}>
              <Upload /> Add reports
            </a>
          </Button>
        )}
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button size="sm" variant="outline" disabled={exporting}>
              {exporting ? "Preparing..." : "For the doctor"} <ChevronDown />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            <DropdownMenuItem onSelect={() => void download("pdf")}>
              <FileDown /> PDF summary
            </DropdownMenuItem>
            <DropdownMenuItem
              onSelect={async () => {
                try {
                  await navigator.clipboard.writeText(
                    `${person}\n${studyTitle}\n${formatDate(stats.latestReportDate)}\n${doctorList(tests).join("\n")}`,
                  );
                  setNotice("Doctor notes copied");
                } catch {
                  setExportError("Could not copy the doctor notes. Please try again.");
                }
              }}
            >
              <ClipboardCopy /> Copy notes
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={() => void download("excel")}>
              <FileSpreadsheet /> Excel sheet of every result
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
        {study && (
          <StudyActions
            id={study}
            title={studyTitle}
            count={reportCount}
            run={run}
            deleted={async () => {
              await reload();
              navigate("/dashboard");
            }}
            renamed={async () => {
              await reload();
            }}
          />
        )}
      </>
    ) : null;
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
        {error && (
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
          <Alert>
            <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
              Reading reports. {upload.job?.progress.processed ?? 0} finished.
              <Button variant="link" size="sm" asChild className="px-0">
                <a href="?view=upload">View progress</a>
              </Button>
            </AlertDescription>
          </Alert>
        )}
        {view === "upload" ? (
          <UploadScreen params={params} upload={upload} run={run} reload={() => void reload()} />
        ) : view === "account" ? (
          <AccountScreen runWithTokenRetry={run} onAccountDeleted={() => window.location.assign("/login")} />
        ) : target ? (
          loadingResult || !analysis ? (
            <LoadingCards />
          ) : (
            <div className="grid gap-6">
              <div>
                <h1 className="text-3xl font-semibold tracking-tight">{selectedTest?.name || studyTitle}</h1>
                <p className="mt-1 text-muted-foreground">
                  {selectedTest
                    ? `${selectedTest.category}${selectedTest.printedNames.length ? ` · Printed as ${selectedTest.printedNames.join(", ")}` : ""}`
                    : `${who} · ${reportCount} reports · ${stats.earliestReportDate && stats.earliestReportDate !== stats.latestReportDate ? `${formatDate(stats.earliestReportDate)} to ` : ""}${formatDate(stats.latestReportDate)}${studyInfo?.consistent_lab_name ? ` · ${studyInfo.consistent_lab_name}` : ""}`}
                </p>
              </div>
              {selectedTest ? (
                <div className="grid gap-6">
                  <AssistantPanel key={target + selectedTest.name} person={person} target={target} test={selectedTest.name} run={run} />
                  <TestScreen test={selectedTest} />
                </div>
              ) : (
                <ResultsScreen
                  analysis={analysis}
                  tests={tests}
                  base={base}
                  ask={<AssistantPanel key={target} person={person} target={target} run={run} />}
                />
              )}
              <Disclaimer />
            </div>
          )
        ) : (
          <HomeScreen name={userName} summary={summary} history={history} reload={() => void reload()} run={run} />
        )}
      </div>
    </AppShell>
  );
}
