import { describe, expect, it } from "vitest";
import { formatDateTime, formatPercent, formatSigFigs } from "./format";

describe("formatSigFigs", () => {
  it("rounds float values and float strings to 4 significant digits", () => {
    expect(formatSigFigs(0.123456789, 4)).toBe("0.1235");
    expect(formatSigFigs("0.123456789", 4)).toBe("0.1235");
    expect(formatSigFigs(12345.6789, 4)).toBe("12350");
    expect(formatSigFigs("1.23456e-05", 4)).toBe("0.00001235");
  });

  it("leaves integers, categories, and booleans untouched", () => {
    expect(formatSigFigs(42, 4)).toBe("42");
    expect(formatSigFigs("42", 4)).toBe("42");
    expect(formatSigFigs("category_a", 4)).toBe("category_a");
    expect(formatSigFigs(true, 4)).toBe("true");
  });

  it("handles missing or non-finite values safely", () => {
    expect(formatSigFigs(null)).toBe("—");
    expect(formatSigFigs(Number.NaN)).toBe("—");
    expect(formatSigFigs(Number.POSITIVE_INFINITY)).toBe("—");
  });
});

describe("formatPercent", () => {
  it("formats fractions as percentages", () => {
    expect(formatPercent(0.254)).toBe("25.4%");
    expect(formatPercent(null)).toBe("—");
  });
});

describe("formatDateTime", () => {
  const timestamp = "2026-12-27T07:00:00Z";

  it("formats the same timestamp in UTC/en-US", () => {
    expect(formatDateTime(timestamp, { locale: "en-US", timeZone: "UTC" }))
      .toBe("12/27/2026, 7:00:00 AM");
  });

  it("formats the same timestamp in Asia/Kolkata/en-IN", () => {
    expect(formatDateTime(timestamp, { locale: "en-IN", timeZone: "Asia/Kolkata" }))
      .toBe("27/12/2026, 12:30:00 pm");
  });
});
