import jsPDF from "jspdf";
import autoTable, { type CellHookData } from "jspdf-autotable";
import {
  comparablePrevious,
  groupByCategory,
  orderForAttention,
  summariseStudy,
  type TestSummary,
} from "./results";
import { readingLabel, studyHeadline, suggestedQuestions } from "./resultPresentation";
import { displayTestName, formatDate, plural } from "./format";

export type ExportInput = {
  /** Whose results these are, as the app shows them. */
  person: string;
  /** The study or report the file covers, such as "General report". */
  title: string;
  tests: TestSummary[];
};

type Rgb = [number, number, number];
const INK: Rgb = [24, 32, 30];
const MUTED: Rgb = [98, 108, 105];
const RULE: Rgb = [222, 226, 224];
const BRAND: Rgb = [15, 88, 78];
const RED: Rgb = [185, 28, 28];
const AMBER: Rgb = [161, 98, 7];
const GREEN: Rgb = [21, 128, 61];

const PAGE_W = 210;
const PAGE_H = 297;
const M = 16;
const WIDTH = PAGE_W - 2 * M;
/** Space kept clear at the bottom of each page for the footer. */
const FOOTER = 18;

const DISCLAIMER =
  "Not medical advice. Results can contain mistakes. Check every result with your doctor. " +
  "\"Above range\", \"Below range\" and \"Critical\" come from the ranges and flags printed on each lab report.";

export const withUnit = (r: TestSummary["latest"]) => `${r.valueText}${r.unit ? ` ${r.unit}` : ""}`;

/** What the reading was last time, in a few words. */
function before(t: TestSummary) {
  const prev = comparablePrevious(t);
  if (prev) return `${prev.valueText} on ${formatDate(prev.date)}`;
  return t.previous ? "Not comparable" : "First reading";
}

/**
 * A short summary to read or hand to a doctor: the answer first, then what needs a doctor today,
 * what to ask at the next visit, what got better, and only the names of everything in range.
 */
export function buildPdf({ person, title, tests }: ExportInput): jsPDF {
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const stats = summariseStudy(tests);
  const critical = orderForAttention(tests.filter((t) => t.latest.status === "critical"));
  const outside = orderForAttention(tests.filter((t) => t.needsAttention && t.latest.status !== "critical"));
  const backInRange = tests.filter((t) => t.verdict === "back-in-range");
  const inRange = tests.filter((t) => !t.needsAttention && t.latest.status !== "none");
  // Tests already shown under "Good news" are not listed again.
  const quiet = inRange.filter((t) => t.verdict !== "back-in-range");
  const noRange = tests.filter((t) => t.latest.status === "none");
  let y = 0;

  const text = (s: string, x: number, at: number, size: number, color: Rgb, bold = false) => {
    doc.setFont("helvetica", bold ? "bold" : "normal");
    doc.setFontSize(size);
    doc.setTextColor(...color);
    doc.text(s, x, at);
  };
  const paragraph = (s: string, size: number, color: Rgb, gap = 1.5) => {
    doc.setFont("helvetica", "normal");
    doc.setFontSize(size);
    doc.setTextColor(...color);
    const lines: string[] = doc.splitTextToSize(s, WIDTH);
    const lineHeight = size * 0.42;
    doc.text(lines, M, y + lineHeight * 0.75, { lineHeightFactor: 1.2 });
    y += lines.length * lineHeight * 1.2 + gap;
  };
  /** A section title with a coloured marker and one line on what to do with it. */
  const heading = (label: string, note: string, color: Rgb) => {
    if (y > PAGE_H - FOOTER - 40) {
      doc.addPage();
      y = M;
    }
    y += 9;
    doc.setFillColor(...color);
    doc.roundedRect(M, y - 4, 1.6, 5.2, 0.8, 0.8, "F");
    text(label, M + 4.5, y, 13, INK, true);
    y += 3.5;
    paragraph(note, 9.5, MUTED, 2.5);
  };
  const lastY = () => (doc as unknown as { lastAutoTable: { finalY: number } }).lastAutoTable.finalY;
  const tableBase = {
    margin: { left: M, right: M, bottom: FOOTER + 4, top: M },
    theme: "plain" as const,
    styles: { font: "helvetica", fontSize: 9.5, textColor: INK, cellPadding: { top: 2.4, bottom: 2.4, left: 2, right: 2 } },
    headStyles: { fontSize: 8, fontStyle: "bold" as const, textColor: MUTED },
    didDrawCell: (data: CellHookData) => {
      const { x, y: cy, width, height } = data.cell;
      doc.setDrawColor(...RULE);
      doc.setLineWidth(0.2);
      doc.line(x, cy + height, x + width, cy + height);
    },
  };
  /** One row per test: the latest result, its status, the lab's range and the reading before. */
  const resultsTable = (rows: TestSummary[], color: Rgb) => {
    autoTable(doc, {
      ...tableBase,
      startY: y,
      head: [["Test", "Result", "Status", "Lab's range", "Last time", "Date"]],
      body: rows.map((t) => [
        displayTestName(t.name),
        withUnit(t.latest),
        readingLabel(t.latest),
        t.latest.rangeText,
        before(t),
        formatDate(t.latest.date),
      ]),
      columnStyles: {
        0: { cellWidth: 44, fontStyle: "bold" },
        1: { cellWidth: 26 },
        2: { cellWidth: 24 },
        3: { cellWidth: 26 },
        4: { cellWidth: 37, textColor: MUTED, fontSize: 8.5 },
        5: { cellWidth: 21, textColor: MUTED, fontSize: 8.5 },
      },
      didParseCell: (data) => {
        if (data.section === "body" && data.column.index === 2) {
          data.cell.styles.textColor = color;
          data.cell.styles.fontStyle = "bold";
        }
      },
    });
    y = lastY();
  };

  // The answer first.
  text("LabTrail", M, M + 2, 10, BRAND, true);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(...MUTED);
  doc.text(`Prepared ${formatDate(new Date().toISOString().slice(0, 10))}`, PAGE_W - M, M + 2, { align: "right" });
  y = M + 14;
  text(person, M, y, 22, INK, true);
  y += 7;
  const span =
    stats.earliestReportDate && stats.earliestReportDate !== stats.latestReportDate
      ? `Reports from ${formatDate(stats.earliestReportDate)} to ${formatDate(stats.latestReportDate)}`
      : `Report of ${formatDate(stats.latestReportDate)}`;
  text(`${title}  ·  ${span}`, M, y, 10, MUTED);
  y += 7;

  const answerColor = stats.critical ? RED : stats.attention ? AMBER : GREEN;
  const counts = [
    stats.critical && `${stats.critical} critical`,
    stats.attention - stats.critical && `${stats.attention - stats.critical} outside the range`,
    inRange.length && `${inRange.length} in range`,
    noRange.length && `${noRange.length} without a range`,
  ].filter(Boolean);
  const answerLines = [
    `${counts.join("  ·  ")}. Counted from each test's latest reading.`,
    ...(backInRange.length ? [`${plural(backInRange.length, "test")} came back into the range since the report before.`] : []),
  ];
  const boxH = 15 + answerLines.length * 5;
  doc.setFillColor(246, 248, 247);
  doc.roundedRect(M, y, WIDTH, boxH, 2.5, 2.5, "F");
  doc.setFillColor(...answerColor);
  doc.roundedRect(M, y, 2, boxH, 1, 1, "F");
  text(`${studyHeadline(stats)}.`, M + 7, y + 9, 14, INK, true);
  answerLines.forEach((line, i) => text(line, M + 7, y + 15.5 + i * 5, 10, MUTED));
  y += boxH;

  if (critical.length) {
    heading(
      "Show a doctor today",
      `The lab marked ${critical.length === 1 ? "this result" : "these results"} critical. If no doctor has seen ${critical.length === 1 ? "it" : "them"} yet, ask how soon ${critical.length === 1 ? "it needs" : "they need"} attention.`,
      RED,
    );
    resultsTable(critical, RED);
  }
  if (outside.length) {
    heading(
      "Ask at the next visit",
      "Outside the range printed on the lab report. The ones to ask about first are at the top.",
      AMBER,
    );
    resultsTable(outside, AMBER);
  }
  if (backInRange.length) {
    heading("Good news", "Back inside the lab's range since the report before.", GREEN);
    autoTable(doc, {
      ...tableBase,
      startY: y,
      head: [["Test", "Now", "Last time", "Lab's range"]],
      body: backInRange.map((t) => [displayTestName(t.name), `${withUnit(t.latest)} on ${formatDate(t.latest.date)}`, before(t), t.latest.rangeText]),
      columnStyles: { 0: { cellWidth: 46, fontStyle: "bold" }, 1: { cellWidth: 50 }, 2: { cellWidth: 50, textColor: MUTED }, 3: { textColor: MUTED } },
    });
    y = lastY();
  }

  const questions = suggestedQuestions(tests);
  if (questions.length) {
    heading("Questions to ask", "A starting point. Add your own before the visit.", BRAND);
    questions.forEach((q, i) => paragraph(`${i + 1}.  ${q}`, 10, INK, 1.8));
  }

  if (quiet.length || noRange.length) {
    heading(
      quiet.length
        ? `${plural(quiet.length, backInRange.length ? "more test" : "test")} inside the lab's range`
        : "Tests without a range",
      quiet.length
        ? "Nothing to do for these. The Excel file has every value."
        : "The report printed no range to compare these with. The Excel file has every value.",
      GREEN,
    );
    const rows = groupByCategory(quiet).map((g) => [g.category, g.tests.map((t) => displayTestName(t.name)).join(", ")]);
    if (quiet.length && noRange.length)
      rows.push(["No range on the report", noRange.map((t) => `${displayTestName(t.name)} (${withUnit(t.latest)})`).join(", ")]);
    else if (noRange.length)
      rows.push(...groupByCategory(noRange).map((g) => [g.category, g.tests.map((t) => `${displayTestName(t.name)} (${withUnit(t.latest)})`).join(", ")]));
    autoTable(doc, {
      ...tableBase,
      startY: y,
      body: rows,
      styles: { ...tableBase.styles, fontSize: 9 },
      columnStyles: { 0: { cellWidth: 46, fontStyle: "bold" }, 1: { textColor: MUTED } },
    });
    y = lastY();
  }

  // Footer on every page.
  const pages = doc.getNumberOfPages();
  for (let i = 1; i <= pages; i++) {
    doc.setPage(i);
    doc.setDrawColor(...RULE);
    doc.setLineWidth(0.2);
    doc.line(M, PAGE_H - FOOTER, PAGE_W - M, PAGE_H - FOOTER);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.5);
    doc.setTextColor(...MUTED);
    doc.text(doc.splitTextToSize(DISCLAIMER, WIDTH - 22), M, PAGE_H - FOOTER + 4.5, { lineHeightFactor: 1.3 });
    doc.text(`${i} of ${pages}`, PAGE_W - M, PAGE_H - FOOTER + 4.5, { align: "right" });
  }
  return doc;
}

export function generateClinicalPdfReport(input: ExportInput): Blob {
  return buildPdf(input).output("blob");
}
