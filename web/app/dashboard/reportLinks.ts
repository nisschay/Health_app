import type { MedicalRecord } from "@/lib/api";
import { parseMedicalDate } from "@/lib/medicalDate";

export type ReportLink = { day: string; href: string };

const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const pad = (n: string | number) => String(n).padStart(2, "0");

/** "28-12-2025", "28/12/2025", "2025-12-28" or "28 Dec 2025" as "2025-12-28"; null when it is not a date. */
export function dayKey(text: string | null | undefined): string | null {
  const s = (text ?? "").trim();
  let m = /^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$/.exec(s);
  if (m) return `${m[3]}-${pad(m[2]!)}-${pad(m[1]!)}`;
  m = /^(\d{4})-(\d{2})-(\d{2})/.exec(s);
  if (m) return `${m[1]}-${m[2]}-${m[3]}`;
  m = /^(\d{1,2}) ([A-Za-z]{3})[A-Za-z]* (\d{4})$/.exec(s);
  const month = m ? MONTHS.indexOf(m[2]!.toLowerCase()) : -1;
  if (m && month >= 0) return `${m[3]}-${pad(month + 1)}-${pad(m[1]!)}`;
  const t = parseMedicalDate(s);
  return t === Number.MAX_SAFE_INTEGER ? null : new Date(t).toISOString().slice(0, 10);
}

/** One link per report, to its own page, keyed by the report's date. */
export function buildReportLinks(records: MedicalRecord[], base: string, path = "/dashboard"): ReportLink[] {
  const seen = new Set<string>();
  const links: ReportLink[] = [];
  for (const r of records) {
    const file = r.Source_Filename || "Report";
    const day = dayKey(r.Test_Date);
    if (!day || seen.has(file)) continue;
    seen.add(file);
    links.push({ day, href: `${path}${base}&report=${encodeURIComponent(file).replace(/\(/g, "%28").replace(/\)/g, "%29")}` });
  }
  return links;
}

const DATE = /\b(\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4})\b/g;

/** Turn each date in an answer that matches a report into a link to that report, leaving existing links and code alone. */
export function linkReportDates(markdown: string, links: ReportLink[]): string {
  if (!links.length) return markdown;
  const byDay = new Map<string, string>();
  for (const l of links) if (!byDay.has(l.day)) byDay.set(l.day, l.href);
  return markdown
    .split(/(\[[^\]]*\]\([^)]*\)|`[^`]*`)/)
    .map((part, i) =>
      i % 2
        ? part
        : part.replace(DATE, (date) => {
            const href = byDay.get(dayKey(date) ?? "");
            return href ? `[${date}](${href})` : date;
          }),
    )
    .join("");
}
