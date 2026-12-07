import { describe, expect, it } from "vitest";
import { summariseTests } from "../lib/results";
import { buildPdf } from "../lib/pdf";
import { buildWorkbook } from "../lib/excel";
import { sampleRecords } from "./fixtures/sampleStudy";

const input = { person: "Test Person", title: "General report", tests: summariseTests(sampleRecords) };

/** The PDF's text, page by page, as jsPDF wrote it. */
function pdfText() {
  const raw = buildPdf(input).output();
  return Array.from(raw.matchAll(/\((.*?)\) Tj/g), (m) => m[1]).join(" ");
}

describe("PDF summary", () => {
  it("leads with the answer and the critical result, then what to ask about", () => {
    const text = pdfText();
    const at = (s: string) => text.indexOf(s);
    expect(at("The lab marked 1 result critical.")).toBeGreaterThan(-1);
    expect(at("Show a doctor today")).toBeLessThan(at("Ask at the next visit"));
    expect(at("Potassium \\(K\\)")).toBeLessThan(at("Ask at the next visit"));
    expect(at("Good news")).toBeGreaterThan(at("Ask at the next visit"));
  });

  it("lists in-range tests by name only, not every reading", () => {
    const text = pdfText();
    expect(text).toContain("24 more tests inside the lab's range");
    expect(text).not.toContain("Every reading");
    // Haemoglobin is in range: its value does not appear, only its name.
    expect(text).toContain("Haemoglobin \\(Hb\\)");
    expect(text).not.toContain("13.1 g/dL");
  });

  it("fits this study on two pages", () => {
    expect(buildPdf(input).getNumberOfPages()).toBe(2);
  });
});

describe("Excel workbook", () => {
  it("puts tests needing attention first, with the value stored as a number", async () => {
    const book = await buildWorkbook(input);
    expect(book.worksheets.map((s) => s.name)).toEqual(["Latest results", "Over time"]);
    const sheet = book.getWorksheet("Latest results")!;
    expect(sheet.getRow(5).getCell(1).value).toBe("Test");
    expect(sheet.getRow(6).getCell(1).value).toBe("Potassium (K)");
    expect(sheet.getRow(6).getCell(2).value).toBe(6.8);
    expect(sheet.getRow(6).getCell(4).value).toBe("Critical");
    const platelets = sheet.getColumn(1).values.indexOf("Platelet Count");
    expect(sheet.getRow(platelets).getCell(2).value).toBe(132000);
    expect(sheet.getRow(platelets).getCell(7).value).toBe("2,10,000 /µL on 20 Aug 2025");
  });

  it("lays each test out over time, oldest report first, keeping the lab's decimals", async () => {
    const sheet = (await buildWorkbook(input)).getWorksheet("Over time")!;
    const dates = (sheet.getRow(5).values as unknown[]).slice(4);
    expect(dates).toEqual(["20 Aug 2025", "5 Oct 2025", "12 Oct 2025", "1 Nov 2025", "2 Nov 2025", "28 Dec 2025"]);
    const gravity = sheet.getColumn(1).values.indexOf("Specific Gravity");
    const cell = sheet.getRow(gravity).getCell(5);
    expect(cell.value).toBe(1.02);
    expect(cell.numFmt).toMatch(/0\.000$/);
  });

  it("keeps a printed range such as 8-10 as text, not the number 8", async () => {
    const pus = { ...sampleRecords.find((r) => r.Test_Name === "Pus Cells (Urine)")!, Result_Numeric: 8 };
    const sheet = (await buildWorkbook({ ...input, tests: summariseTests([pus]) })).getWorksheet("Latest results")!;
    expect(sheet.getRow(6).getCell(2).value).toBe("8-10");
  });
});
