import { describe, expect, it } from "vitest";
import { formatRange, formatValue } from "@/lib/format";
import { toReading } from "@/lib/results";

describe("ranges and values as the lab printed them", () => {
  it("uses the server's bounds, so a range per sex is never drawn as everyone's", () => {
    const r = { Result: "12.5", Result_Numeric: 12.5, Reference_Range: "13-17 Male, 12-15 Female", Status: "N/A" };
    expect(toReading({ ...r, Ref_Low: null, Ref_High: null })).toMatchObject({ low: null, high: null });
    expect(toReading({ ...r, Reference_Range: "Deficient <20, Sufficient 30-100", Ref_Low: 30, Ref_High: 100 })).toMatchObject({ low: 30, high: 100 });
  });
  it("still reads the range itself when the server is older", () => {
    expect(toReading({ Result: "12.5", Reference_Range: "12 - 15" })).toMatchObject({ low: 12, high: 15 });
  });
  it("writes blood groups in capitals", () => {
    expect(formatValue("AB POSITIVE")).toBe("AB positive");
    expect(formatValue("o rh negative")).toBe("O Rh negative");
    expect(formatValue("ABSENT")).toBe("Absent");
    expect(formatValue("B")).toBe("B");
  });
  it("keeps the commas between tiers", () =>
    expect(formatRange("Deficient <20, Insufficient 20-30, Sufficient 30-100")).toBe("Deficient under 20, Insufficient 20 to 30, Sufficient 30 to 100"));
  it("never shows N/A as a range", () => expect(formatRange("N/A")).toBe("No range given"));
});
