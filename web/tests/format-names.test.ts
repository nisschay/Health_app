import { describe, expect, it } from "vitest";
import { displayTestName } from "../lib/format";

describe("displayTestName", () => {
  it("writes abbreviations the way labs do", () => {
    expect(displayTestName("Egfr")).toBe("eGFR");
    expect(displayTestName("Hba1c")).toBe("HbA1c");
    expect(displayTestName("PUS Cells")).toBe("Pus Cells");
  });
  it("rearranges names that read badly", () => {
    expect(displayTestName("Sgpt/alt")).toBe("ALT (SGPT)");
    expect(displayTestName("Vitamin D 25-oh")).toBe("Vitamin D (25-OH)");
  });
  it("leaves ordinary names alone", () => {
    expect(displayTestName("Platelet Count")).toBe("Platelet Count");
    expect(displayTestName("Serum Potassium")).toBe("Serum Potassium");
  });
});
