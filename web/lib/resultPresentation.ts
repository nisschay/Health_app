import { orderForAttention, type StatusKind, type TestSummary, type summariseStudy } from "./results";
import { displayTestName } from "./format";

export const statusLabels = {
  critical: "Critical",
  high: "Above range",
  low: "Below range",
  normal: "In range",
  borderline: "Borderline",
  detected: "Detected",
  none: "Not compared",
};

/** A status in words. A text result such as "Present ++" is "Detected", not "Above range". */
export function statusLabel(status: StatusKind, opts: { negative?: boolean; valueText?: string; numeric?: boolean } = {}) {
  if (opts.negative) return "As expected";
  if (opts.numeric === false && ["high", "low", "detected", "borderline"].includes(status))
    return /present|positive|detected|reactive|\+/i.test(opts.valueText ?? "") ? "Detected" : "Not as expected";
  return statusLabels[status];
}

/** A reading's status in words, as the result chips show it. */
export const readingLabel = (r: TestSummary["latest"]) =>
  statusLabel(r.status, {
    negative: r.negative || (r.value === null && r.status === "normal"),
    numeric: r.value !== null,
    valueText: r.valueText,
  });

/** Starting questions from the flags. The reader edits them; nothing here is advice. */
export function suggestedQuestions(tests: TestSummary[]) {
  return orderForAttention(tests.filter((t) => t.needsAttention))
    .slice(0, 5)
    .map((t) => {
      const name = displayTestName(t.name);
      if (t.latest.status === "critical") return `The lab marked ${name} critical. Does it need action now?`;
      if (t.firstTimeOut) return `${name} is outside the lab's range for the first time. Should it be retested?`;
      if (t.verdict === "worse") return `${name} moved further from the range. What could cause this?`;
      if (t.streak >= 3) return `${name} has been outside the range in ${t.streak} reports. Is it being followed up?`;
      return `${name} is outside the lab's range. Does it matter in this case?`;
    });
}
/** Latest results first, with critical results always first, as in the v2 study view. */
export function recentAttention(tests: TestSummary[]) {
  const time = (t: TestSummary) =>
    t.latest.time === Number.MAX_SAFE_INTEGER ? -Infinity : t.latest.time;
  return tests
    .filter((t) => t.needsAttention)
    .sort(
      (a, b) =>
        Number(b.latest.status === "critical") -
          Number(a.latest.status === "critical") ||
        time(b) - time(a) ||
        a.name.localeCompare(b.name),
    );
}

/** The headline for a set of tests. Only says "all in range" when every test was actually classified as in range. */
export function studyHeadline(s: ReturnType<typeof summariseStudy>) {
  if (!s.total) return "No results were read from these reports";
  if (s.critical) return `The lab marked ${s.critical === 1 ? "1 result" : `${s.critical} results`} critical`;
  const share = (n: number) => (s.total === 1 ? "The one test is" : `${n} of ${s.total} tests ${n === 1 ? "is" : "are"}`);
  if (s.attention) return `${share(s.attention)} outside the lab's range`;
  if (s.inRange === s.total) return s.total === 1 ? "The one test is inside the lab's range" : `All ${s.total} tests are inside the lab's range`;
  return `${share(s.inRange)} inside the lab's range`;
}

