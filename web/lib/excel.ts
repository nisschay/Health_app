import type { Cell, Font, Workbook, Worksheet } from "exceljs";
import {
  comparablePrevious,
  groupByCategory,
  orderForAttention,
  parseNumeric,
  summariseStudy,
  type Reading,
  type TestSummary,
} from "./results";
import { readingLabel, studyHeadline } from "./resultPresentation";
import { displayTestName, formatDate } from "./format";
import { withUnit, type ExportInput } from "./pdf";

const INK = "FF181F1E";
const MUTED = "FF626C69";
const RULE = "FFDEE2E0";
/** Fills by status, matching the app: red only for critical, amber for outside the range, green for in range. */
const FILL = { critical: "FFFDE2E2", outside: "FFFEF0C7", ok: "FFE3F4E8" } as const;
const TEXT = { critical: "FFB91C1C", outside: "FF92400E", ok: "FF166534" } as const;

const DISCLAIMER =
  "Not medical advice. Results can contain mistakes. Check every result with your doctor. Ranges and flags come from each lab report.";

/** Excel's own default font, named so every spreadsheet app shows the same thing. */
const font = (f: Partial<Font> = {}): Partial<Font> => ({ name: "Calibri", size: 11, ...f });

const tone = (r: Reading) =>
  r.status === "critical" ? "critical" : r.status === "normal" ? "ok" : r.status === "none" ? null : "outside";

const TREND: Record<NonNullable<TestSummary["verdict"]>, string> = {
  better: "Better",
  worse: "Worse",
  same: "About the same",
  "back-in-range": "Back in range",
  first: "First reading",
};

/** Indian digit grouping, as the app and Indian lab reports print it: 1,32,000. */
function indianFormat(decimals: number) {
  const d = decimals ? `.${"0".repeat(decimals)}` : "";
  return `[>=10000000]##\\,##\\,##\\,##0${d};[>=100000]##\\,##\\,##0${d};##,##0${d}`;
}

/** The value as a number when the lab printed a plain number, keeping its decimals. "8-10" stays text. */
function setValue(cell: Cell, r: Reading) {
  const value = parseNumeric(r.valueText);
  if (value === null) {
    cell.value = r.valueText;
    return;
  }
  cell.value = value;
  cell.numFmt = indianFormat(r.valueText.split(".")[1]?.length ?? 0);
}

function shade(cell: Cell, r: Reading, bold = false) {
  const t = tone(r);
  if (!t || t === "ok") return;
  cell.fill = { type: "pattern", pattern: "solid", fgColor: { argb: FILL[t] } };
  cell.font = font({ color: { argb: TEXT[t] }, bold });
}

function header(sheet: Worksheet, row: number, labels: string[]) {
  const r = sheet.getRow(row);
  r.values = labels;
  r.height = 20;
  r.eachCell((cell) => {
    cell.font = font({ bold: true, color: { argb: MUTED }, size: 10 });
    cell.alignment = { vertical: "middle" };
    cell.border = { bottom: { style: "thin", color: { argb: INK } } };
  });
}

/** The title, the one-line answer and the disclaimer, above each sheet's table. */
function intro(sheet: Worksheet, title: string, line: string) {
  sheet.getCell("A1").value = title;
  sheet.getCell("A1").font = font({ bold: true, size: 15, color: { argb: INK } });
  sheet.getRow(1).height = 24;
  sheet.getCell("A2").value = line;
  sheet.getCell("A2").font = font({ size: 11, color: { argb: INK } });
  sheet.getCell("A3").value = DISCLAIMER;
  sheet.getCell("A3").font = font({ italic: true, size: 9, color: { argb: MUTED } });
}

/**
 * Two sheets. "Latest results": one row per test, the ones needing attention first, ready to filter.
 * "Over time": one row per test and one column per report date, so changes read across a row.
 */
export async function buildWorkbook({ person, title, tests }: ExportInput): Promise<Workbook> {
  const { default: ExcelJS } = await import("exceljs");
  const book = new ExcelJS.Workbook();
  book.creator = "LabTrail";
  const stats = summariseStudy(tests);
  const answer = `${studyHeadline(stats)}. Latest report ${formatDate(stats.latestReportDate)}.`;

  // Latest results
  const latest = book.addWorksheet("Latest results", {
    views: [{ state: "frozen", xSplit: 1, ySplit: 5, showGridLines: false }],
  });
  intro(latest, `${person} · ${title}`, answer);
  latest.columns = [
    { key: "test", width: 34 },
    { key: "result", width: 13 },
    { key: "unit", width: 15 },
    { key: "status", width: 15 },
    { key: "range", width: 22 },
    { key: "date", width: 14 },
    { key: "before", width: 26 },
    { key: "trend", width: 16 },
    { key: "category", width: 22 },
    { key: "lab", width: 28 },
  ];
  header(latest, 5, ["Test", "Result", "Unit", "Status", "Lab's range", "Date", "Last time", "Compared with last time", "Category", "Lab"]);
  latest.getRow(5).getCell(2).alignment = { horizontal: "right", vertical: "middle" };
  latest.getRow(5).getCell(8).alignment = { wrapText: true, vertical: "middle" };
  latest.getRow(5).height = 30;
  const ordered = [
    ...orderForAttention(tests.filter((t) => t.needsAttention)),
    ...groupByCategory(tests.filter((t) => !t.needsAttention)).flatMap((g) => g.tests),
  ];
  ordered.forEach((t, i) => {
    const r = t.latest;
    const prev = comparablePrevious(t);
    const row = latest.getRow(6 + i);
    row.values = [
      displayTestName(t.name),
      null,
      r.unit,
      readingLabel(r),
      r.rangeText,
      formatDate(r.date),
      prev ? `${withUnit(prev)} on ${formatDate(prev.date)}` : t.previous ? "Not comparable" : "",
      t.verdict ? TREND[t.verdict] : "",
      t.category,
      r.lab ?? "",
    ];
    setValue(row.getCell(2), r);
    row.getCell(2).alignment = { horizontal: "right" };
    row.getCell(1).font = font({ bold: true, color: { argb: INK } });
    shade(row.getCell(4), r, true);
    row.eachCell({ includeEmpty: true }, (cell) => {
      cell.border = { bottom: { style: "hair", color: { argb: RULE } } };
    });
  });
  latest.autoFilter = { from: { row: 5, column: 1 }, to: { row: 5 + ordered.length, column: 10 } };

  // Over time: oldest on the left, so a row reads like the trend chart in the app.
  const keys = Array.from(new Set(tests.flatMap((t) => t.readings.map((r) => r.time)))).sort((a, b) =>
    a === Number.MAX_SAFE_INTEGER ? -1 : b === Number.MAX_SAFE_INTEGER ? 1 : a - b,
  );
  const labelFor = new Map<number, string>();
  tests.forEach((t) => t.readings.forEach((r) => labelFor.set(r.time, formatDate(r.date))));
  const over = book.addWorksheet("Over time", {
    views: [{ state: "frozen", xSplit: 3, ySplit: 5, showGridLines: false }],
  });
  intro(
    over,
    `${person} · ${title} · over time`,
    "Shaded results were outside the lab's range on that day (red: critical). Oldest on the left.",
  );
  over.columns = [{ width: 34 }, { width: 15 }, { width: 22 }, ...keys.map(() => ({ width: 13 }))];
  header(over, 5, ["Test", "Unit", "Lab's range", ...keys.map((k) => labelFor.get(k) ?? "")]);
  for (let c = 4; c <= 3 + keys.length; c++) over.getRow(5).getCell(c).alignment = { horizontal: "right", vertical: "middle" };
  let at = 6;
  for (const group of groupByCategory(tests)) {
    const band = over.getRow(at++);
    band.getCell(1).value = group.category;
    band.height = 22;
    for (let c = 1; c <= 3 + keys.length; c++) {
      const cell = band.getCell(c);
      cell.font = font({ bold: true, color: { argb: INK } });
      cell.fill = { type: "pattern", pattern: "solid", fgColor: { argb: "FFF1F4F3" } };
      cell.alignment = { vertical: "bottom" };
    }
    for (const t of group.tests) {
      const row = over.getRow(at++);
      row.getCell(1).value = displayTestName(t.name);
      row.getCell(2).value = t.latest.unit;
      row.getCell(3).value = t.latest.rangeText;
      row.getCell(2).font = row.getCell(3).font = font({ color: { argb: MUTED } });
      for (const r of t.readings) {
        const cell = row.getCell(4 + keys.indexOf(r.time));
        if (r.unit === t.latest.unit) setValue(cell, r);
        else cell.value = withUnit(r);
        cell.alignment = { horizontal: "right" };
        shade(cell, r);
      }
      for (let c = 1; c <= 3 + keys.length; c++)
        row.getCell(c).border = { bottom: { style: "hair", color: { argb: RULE } } };
    }
  }
  return book;
}

export async function generateExcelReport(input: ExportInput): Promise<Blob> {
  const buffer = await (await buildWorkbook(input)).xlsx.writeBuffer();
  return new Blob([buffer], { type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" });
}
