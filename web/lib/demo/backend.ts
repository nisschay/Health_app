import type { AnalysisResponse, DashboardSummary } from "../api";
import { displayTestName, formatDate } from "../format";
import { recentAttention, suggestedQuestions } from "../resultPresentation";
import { summariseTests, type TestSummary } from "../results";
import { demoProfiles, demoStudies } from "./data";

type DemoStudy = (typeof demoStudies)[number];

const reading = (r: TestSummary["latest"]) => `${r.valueText}${r.unit ? ` ${r.unit}` : ""}`;
const line = (t: TestSummary) => `- **${displayTestName(t.name)}**: ${reading(t.latest)} on ${formatDate(t.latest.date)} (lab's range ${t.latest.rangeText})`;
const list = (lines: string[], none: string) => (lines.length ? lines.join("\n") : none);

/** Answers to the suggested questions, worked out from the sample results. No AI is asked, and the answer says so. */
export function demoAnswer(study: DemoStudy, question: string): string {
  const tests = summariseTests(study.records);
  const first = study.person.split(" ")[0];
  const q = question.trim().toLowerCase();
  const about = tests.find((t) => q === `what changed in ${displayTestName(t.name)}?`.toLowerCase());
  const lastDay = `${study.lastVisit.date.split("-").reverse().join("-")}`;
  let answer: string | null = null;
  if (about) {
    answer = `${first}'s readings, oldest first:\n${about.readings.map((r) => `- ${formatDate(r.date)}: ${reading(r)}`).join("\n")}\n\nThe lab's range on the latest report is ${about.latest.rangeText}.`;
  } else if (q === "which results need attention?") {
    const flagged = recentAttention(tests);
    answer = `${flagged.length} of ${first}'s ${tests.length} tests are outside the lab's range on their latest reading:\n${list(flagged.map(line), "- None")}`;
  } else if (q === "what changed since the last report?") {
    const moved = tests.filter((t) => t.latest.date === lastDay && t.previous && t.previous.valueText !== t.latest.valueText);
    answer = `On ${formatDate(lastDay)}, compared with each test's reading before it:\n${list(
      moved.map((t) => `- **${displayTestName(t.name)}**: ${reading(t.previous!)} to ${reading(t.latest)}`),
      "- Nothing changed",
    )}`;
  } else if (q === "what should i ask the doctor?") {
    answer = `Questions to take along:\n${list(suggestedQuestions(tests).map((s) => `- ${s}`), "- Is it fine to test again next year?")}`;
  }
  return answer
    ? `${answer}\n\n_Demo answer, worked out from the sample results without AI._`
    : "The demo only answers the suggested questions. With an account, you can ask anything about your own reports.";
}

function combinedReport(study: DemoStudy): AnalysisResponse {
  return {
    user: { user_id: "demo", authenticated: false },
    patient_info: { name: study.person, age: "N/A", gender: "N/A", patient_id: "demo", date: study.lastVisit.date, lab_name: study.lastVisit.lab },
    total_records: study.records.length,
    records: study.records,
    health_summary: { overall_score: 0, category_scores: {}, concerns: [] },
    body_systems: [],
    raw_texts: [],
    combined_report_file_names: study.files,
    reports_with_data: study.files.length,
  };
}

const summary: DashboardSummary = {
  total_reports: demoStudies.reduce((n, s) => n + s.files.length, 0),
  total_alerts: demoProfiles.reduce((n, p) => n + p.studies.reduce((m, s) => m + s.alerts_count, 0), 0),
  profiles_tracked: demoProfiles.length,
  profiles: demoProfiles,
};

const reply = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

/** The few API routes the dashboard reads, answered in the browser. Everything else is refused, so nothing can be saved. */
export function demoBackend(path: string, options: RequestInit): Response {
  const method = (options.method ?? "GET").toUpperCase();
  const report = /^\/api\/v1\/studies\/([^/]+)\/combined-report$/.exec(path);
  const find = (id: string | undefined) => demoStudies.find((s) => s.id === id);
  if (method === "GET" && path === "/api/v1/studies/dashboard") return reply(summary);
  if (method === "GET" && path === "/api/v1/reports/history") return reply([]);
  if (method === "GET" && report) {
    const study = find(report[1]);
    return study ? reply(combinedReport(study)) : reply({ detail: "This is not in the demo." }, 404);
  }
  if (method === "POST" && path === "/api/v1/reports/chat") {
    const { study_id, question } = JSON.parse(String(options.body)) as { study_id?: string; question: string };
    const study = find(study_id);
    if (study) return reply({ answer: demoAnswer(study, question) });
  }
  return reply({ detail: "The demo cannot do this. Create a free account to use your own reports." }, 403);
}
