import { describe, expect, it } from "vitest";
import { buildReportLinks, dayKey, linkReportDates } from "../app/dashboard/reportLinks";
import type { MedicalRecord } from "../lib/api";

const record = (date: string, file: string) => ({ Test_Name: "LDL", Test_Date: date, Source_Filename: file }) as MedicalRecord;

describe("links from answers to reports", () => {
  it("reads the date formats answers and reports use", () => {
    expect(dayKey("18-12-2025")).toBe("2025-12-18");
    expect(dayKey("8/1/2025")).toBe("2025-01-08");
    expect(dayKey("2025-12-18")).toBe("2025-12-18");
    expect(dayKey("18 Dec 2025")).toBe("2025-12-18");
    expect(dayKey("18 December 2025")).toBe("2025-12-18");
    expect(dayKey("not a date")).toBeNull();
  });

  it("links each date that matches a report, once per report", () => {
    const links = buildReportLinks(
      [record("18-12-2025", "December (1).pdf"), record("18-12-2025", "December (1).pdf"), record("2025-08-20", "aug.pdf")],
      "?study=s1",
    );
    expect(links).toEqual([
      { day: "2025-12-18", href: "/dashboard?study=s1&report=December%20%281%29.pdf" },
      { day: "2025-08-20", href: "/dashboard?study=s1&report=aug.pdf" },
    ]);
    const answer = "Previously 109 mg/dL on 18-12-2025 and 118 on 20 Aug 2025, nothing on 01-01-2024.";
    expect(linkReportDates(answer, links)).toBe(
      "Previously 109 mg/dL on [18-12-2025](/dashboard?study=s1&report=December%20%281%29.pdf) and 118 on [20 Aug 2025](/dashboard?study=s1&report=aug.pdf), nothing on 01-01-2024.",
    );
  });

  it("leaves dates inside existing links and code alone", () => {
    const links = [{ day: "2025-12-18", href: "/r" }];
    expect(linkReportDates("[18-12-2025](https://x.test) and `18-12-2025`", links)).toBe("[18-12-2025](https://x.test) and `18-12-2025`");
  });
});
