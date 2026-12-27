import { describe, expect, it } from "vitest";
import { formatMonth } from "@/lib/format";
import { countOutside, summariseStudy, summariseTests } from "@/lib/results";

describe("how many results are outside the range", () => {
  const rows = ["High", "Low", "Critical", "Borderline", "Positive", "Normal", "Negative", "N/A"].map((Status, i) => ({
    Test_Name: `T${i}`, Result: "1", Status, Test_Date: "01-02-2026",
  }));
  it("is the same number in a list of reports as on the report's own page", () => {
    // The lists left out "Positive" and "Borderline": 6 on the home screen, 7 on the report.
    expect(countOutside(rows)).toBe(5);
    expect(countOutside(rows)).toBe(summariseStudy(summariseTests(rows)).attention);
  });
  it("counts a test once when the report lists it twice", () => expect(countOutside([rows[0]!, rows[0]!])).toBe(1));
});

it("names the year on a chart that spans more than one", () => expect(formatMonth(Date.UTC(2026, 1, 10))).toBe("Feb 2026"));
