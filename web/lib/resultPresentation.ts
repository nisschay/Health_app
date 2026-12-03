import type { TestSummary, summariseStudy } from "./results";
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

