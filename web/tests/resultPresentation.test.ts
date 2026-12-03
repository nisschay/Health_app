import { describe, expect, it } from "vitest";
import { summariseStudy, summariseTests } from "../lib/results";
import { recentAttention, studyHeadline } from "../lib/resultPresentation";

describe("v2 attention order", () => {
  it("shows critical first, then newest outside readings, with stable name order", () => {
    const tests = summariseTests([
      {
        Test_Name: "Older high",
        Result: 20,
        Status: "High",
        Test_Date: "2024-01-01",
      },
      {
        Test_Name: "Latest normal",
        Result: 10,
        Status: "Normal",
        Test_Date: "2026-01-01",
      },
      {
        Test_Name: "Zinc",
        Result: 20,
        Status: "High",
        Test_Date: "2025-01-01",
      },
      {
        Test_Name: "Critical",
        Result: 20,
        Status: "Critical",
        Test_Date: "2023-01-01",
      },
      {
        Test_Name: "Albumin",
        Result: 20,
        Status: "High",
        Test_Date: "2025-01-01",
      },
      { Test_Name: "Unknown date", Result: 20, Status: "High" },
    ]);
    expect(recentAttention(tests).map((t) => t.name)).toEqual([
      "Critical",
      "Albumin",
      "Zinc",
      "Older high",
      "Unknown date",
    ]);
    expect(tests).toHaveLength(6);
  });
});

describe("study headline", () => {
  const study = (rows: { name: string; status: string; range?: string }[]) =>
    summariseStudy(
      summariseTests(
        rows.map((r) => ({ Test_Name: r.name, Result: 5, Status: r.status, Reference_Range: r.range ?? "1-10", Test_Date: "2026-01-01" })),
      ),
    );

  it("says all are in range only when every test was classified in range", () => {
    expect(studyHeadline(study([{ name: "A", status: "Normal" }, { name: "B", status: "Normal" }]))).toBe(
      "All 2 tests are inside the lab's range",
    );
  });

  it("does not call unclassified results in range", () => {
    expect(studyHeadline(study([{ name: "A", status: "Normal" }, { name: "B", status: "N/A", range: "" }]))).toBe(
      "1 of 2 tests is inside the lab's range",
    );
  });

  it("agrees in number, including for a single test", () => {
    expect(studyHeadline(study([{ name: "A", status: "High" }]))).toBe("The one test is outside the lab's range");
    expect(studyHeadline(study([{ name: "A", status: "Normal" }]))).toBe("The one test is inside the lab's range");
    expect(studyHeadline(study([{ name: "A", status: "High" }, { name: "B", status: "Low" }, { name: "C", status: "Normal" }]))).toBe(
      "2 of 3 tests are outside the lab's range",
    );
  });

  it("leads with what the lab marked critical", () => {
    expect(studyHeadline(study([{ name: "A", status: "Critical" }, { name: "B", status: "High" }]))).toBe(
      "The lab marked 1 result critical",
    );
  });
});
