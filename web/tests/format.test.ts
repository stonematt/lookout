import { describe, expect, it } from "vitest";

import {
  compassPoint,
  daysBetween,
  waterYearSpan,
  MONTHS,
  WATER_MONTHS,
  dataAge,
  staleAfterMs,
  dayText,
  degrees,
  formatDayCount,
  formatDays,
  formatDuration,
  formatDurationSpoken,
  formatHours,
  formatStamp,
  formatTime,
  hourName,
  hourText,
  monthLongName,
  relativeDay,
  signed,
  inches,
  inchesPerHour,
  localDay,
  localMonthName,
  kwhPerM2,
  mph,
  wattsPerM2,
} from "../src/format.js";

const MIN = 60_000;

describe("formatStamp", () => {
  it("writes station-local Pacific time in the One Format Rule", () => {
    // 2026-01-09T00:45:00Z is Jan 8, 4:45 pm in Pacific standard time.
    expect(formatStamp(Date.UTC(2026, 0, 9, 0, 45))).toBe("Jan 8, 4:45 pm");
    // 2025-07-04T18:05:00Z is Jul 4, 11:05 am in Pacific daylight time.
    expect(formatStamp(Date.UTC(2025, 6, 4, 18, 5))).toBe("Jul 4, 11:05 am");
  });
});

describe("formatTime", () => {
  it("writes a Pacific time of day", () => {
    expect(formatTime(Date.UTC(2026, 0, 9, 0, 45))).toBe("4:45 pm");
    expect(formatTime(Date.UTC(2025, 6, 4, 18, 5))).toBe("11:05 am");
  });

  it("names a time's Pacific month", () => {
    // 2026-02-01T05:00:00Z is still Jan 31 in Pacific time.
    expect(localMonthName(Date.UTC(2026, 1, 1, 5))).toBe("January");
  });
});

describe("formatDurationSpoken", () => {
  const H = 60 * MIN;
  const D = 24 * H;

  it("keeps minutes under an hour", () => {
    expect(formatDurationSpoken(59 * MIN)).toBe("59 minutes");
    expect(formatDurationSpoken(1 * MIN)).toBe("1 minute");
    expect(formatDurationSpoken(30_000)).toBe("under 1 minute");
  });

  it("rounds to whole hours from 1 h to under 3 days", () => {
    expect(formatDurationSpoken(1 * H)).toBe("1 hour");
    expect(formatDurationSpoken(26 * H)).toBe("26 hours");
    expect(formatDurationSpoken(26 * H + 20 * MIN)).toBe("about 26 hours");
    expect(formatDurationSpoken(38 * H + 40 * MIN)).toBe("about 39 hours");
    expect(formatDurationSpoken(71 * H + 59 * MIN)).toBe("about 72 hours");
  });

  it("rounds to the nearest half day from 3 to under 7 days", () => {
    expect(formatDurationSpoken(72 * H)).toBe("3 days");
    expect(formatDurationSpoken(3 * D + 5 * H)).toBe("about 3 days");
    expect(formatDurationSpoken(3 * D + 12 * H)).toBe("3.5 days");
    expect(formatDurationSpoken(3 * D + 9 * H)).toBe("about 3.5 days");
    expect(formatDurationSpoken(6 * D + 23 * H)).toBe("about 7 days");
  });

  it("rounds to whole days from 7 days", () => {
    expect(formatDurationSpoken(7 * D)).toBe("7 days");
    expect(formatDurationSpoken(12 * D + 5 * H)).toBe("about 12 days");
    expect(formatDurationSpoken(30 * D + 6 * H)).toBe("about 30 days");
    expect(formatDurationSpoken(12 * D + 18 * H)).toBe("about 13 days");
  });
});

describe("formatDuration", () => {
  it("writes minutes, hours and days the One Format Rule way", () => {
    expect(formatDuration(45 * MIN)).toBe("45 m");
    expect(formatDuration((5 * 60 + 12) * MIN)).toBe("5 h 12 m");
    expect(formatDuration((34 * 60 + 5) * MIN)).toBe("1 d 10 h");
    expect(formatDuration(30_000)).toBe("under 1 m");
  });

  it("drops a zero minute count from whole hours", () => {
    expect(formatDuration(3 * 60 * MIN)).toBe("3 h");
    expect(formatDuration(60 * MIN)).toBe("1 h");
  });
});

describe("formatHours", () => {
  it("writes hours without going to days", () => {
    expect(formatHours(30 * 60 * MIN)).toBe("30 h");
    expect(formatHours((47 * 60 + 30) * MIN)).toBe("47 h 30 m");
    expect(formatHours(45 * MIN)).toBe("45 m");
  });

  it("can keep a duration on one line", () => {
    expect(formatHours((47 * 60 + 30) * MIN, { noBreak: true })).toBe("47\u00a0h\u00a030\u00a0m");
  });
});

describe("day counts", () => {
  it("writes a duration given in days", () => {
    expect(formatDays(1 + 22 / 24)).toBe("1 d 22 h");
    expect(formatDays(0.5)).toBe("12 h");
  });

  it("writes a spell length in days", () => {
    expect(formatDayCount(1)).toBe("1 day");
    expect(formatDayCount(2)).toBe("2 days");
    expect(formatDayCount(1.5)).toBe("1.5 days");
  });
});

describe("hours of the day", () => {
  it("names an hour", () => {
    expect([0, 3, 12, 21].map(hourText)).toEqual(["midnight", "3 am", "noon", "9 pm"]);
  });

  it("names a time's Pacific hour", () => {
    // 2026-01-08T20:30:00Z is 12:30 pm in Pacific standard time.
    expect(hourName(Date.UTC(2026, 0, 8, 20, 30))).toBe("noon");
    // 2025-07-04T07:10:00Z is midnight in Pacific daylight time.
    expect(hourName(Date.UTC(2025, 6, 4, 7, 10))).toBe("midnight");
  });
});

describe("months and days", () => {
  it("lists the calendar and the water year", () => {
    expect(MONTHS).toHaveLength(12);
    expect(MONTHS[0]).toBe("Jan");
    expect(WATER_MONTHS.slice(0, 4)).toEqual(["Oct", "Nov", "Dec", "Jan"]);
    expect(WATER_MONTHS.at(-1)).toBe("Sep");
    expect(monthLongName(10)).toBe("October");
    expect(monthLongName(1)).toBe("January");
  });

  it("finds a time's Pacific day", () => {
    // 2026-01-09T07:30:00Z is Jan 8, 11:30 pm in Pacific standard time.
    expect(localDay(Date.UTC(2026, 0, 9, 7, 30))).toBe("2026-01-08");
  });

  it("writes an ISO day", () => {
    expect(dayText("2026-01-08")).toBe("Jan 8");
    expect(dayText("2025-12-30", true)).toBe("Dec 30, 2025");
  });

  it("says a day against today, to follow a time", () => {
    expect(relativeDay("2026-01-08", "2026-01-08")).toBeNull();
    expect(relativeDay("2025-12-31", "2026-01-01")).toBe("yesterday");
    expect(relativeDay("2026-01-05", "2026-01-08")).toBe("on Jan 5");
  });
});

describe("units", () => {
  it("writes degrees", () => {
    expect(degrees(52.34)).toBe("52.3°");
    expect(degrees(59.6, 0)).toBe("60°");
  });

  it("writes a negative with the true minus, never a hyphen", () => {
    expect(degrees(-12.34)).toBe("−12.3°");
    expect(degrees(-11.6, 0)).toBe("−12°");
    expect(signed(-3)).toBe("−3.0");
    expect(signed(4, 0, { plus: true })).toBe("+4");
    expect(signed(-4, 0, { plus: true })).toBe("−4");
  });

  it("writes no sign on a value that rounds to zero", () => {
    expect(degrees(-0.04)).toBe("0.0°");
    expect(degrees(-0.4, 0)).toBe("0°");
    expect(signed(0, 0, { plus: true })).toBe("0");
  });

  it("writes inches, two decimals and one from 10 in", () => {
    expect(inches(0.3)).toBe("0.30 in");
    expect(inches(12.43)).toBe("12.4 in");
    expect(inches(12.43, { digits: 2 })).toBe("12.43 in");
    expect(inches(0.3, { unit: false })).toBe("0.30");
    expect(inchesPerHour(0.123)).toBe("0.12 in/hr");
  });

  it("writes wind, sun and solar energy", () => {
    expect(mph(4.25)).toBe("4.3 mph");
    expect(wattsPerM2(411.6)).toBe("412 W/m²");
    expect(kwhPerM2(2.414)).toBe("2.41 kWh/m²");
    expect(kwhPerM2(61.23)).toBe("61.2 kWh/m²");
    expect(kwhPerM2(123.4, { unit: false })).toBe("123");
  });
});

describe("compassPoint", () => {
  it.each([
    [0, "N"],
    [11.2, "N"],
    [11.3, "NNE"],
    [90, "E"],
    [124, "SE"],
    [180, "S"],
    [270, "W"],
    [348.7, "NNW"],
    [348.8, "N"],
    [360, "N"],
  ])("%s° reads %s", (deg, point) => {
    expect(compassPoint(deg)).toBe(point);
  });
});

describe("dataAge", () => {
  const observed = Date.UTC(2026, 0, 9, 0, 45);
  const LIMIT = 15 * MIN;

  it("is fresh under 15 minutes and stale from 15 on, as Python counts it", () => {
    expect(dataAge(observed, observed + 3 * MIN, LIMIT)).toEqual({
      ageMs: 3 * MIN,
      stale: false,
      text: "3 m ago",
    });
    expect(dataAge(observed, observed + 15 * MIN - 1, LIMIT).stale).toBe(false);
    expect(dataAge(observed, observed + 15 * MIN, LIMIT).stale).toBe(true);
  });

  it("takes its limit from the snapshot, or 15 minutes from one without it", () => {
    const limit = staleAfterMs({ stale_after_minutes: 5 });
    expect(dataAge(observed, observed + 5 * MIN - 1, limit).stale).toBe(false);
    expect(dataAge(observed, observed + 5 * MIN, limit).stale).toBe(true);
    expect(staleAfterMs({})).toBe(15 * MIN);
  });

  it("keeps counting once stale", () => {
    expect(dataAge(observed, observed + 16 * MIN, LIMIT)).toMatchObject({
      stale: true,
      text: "Stale: 16 m old",
    });
    expect(dataAge(observed, observed + (26 * 60 + 3) * MIN, LIMIT).text).toBe(
      "Stale: 1 d 2 h old",
    );
  });

  it("is stale with no observation at all", () => {
    expect(dataAge(null, observed, LIMIT)).toEqual({
      ageMs: null,
      stale: true,
      text: "No reading yet",
    });
  });

  it("treats a clock behind the observation as just now", () => {
    expect(dataAge(observed, observed - 2 * MIN, LIMIT).text).toBe("under 1 m ago");
  });
});

describe("one definition each", () => {
  it("labels a water year from its month names", () => {
    expect(waterYearSpan(2026)).toBe("Oct 2025 to Sep 2026");
  });

  it("counts whole days between two ISO days, either way", () => {
    expect(daysBetween("2026-03-01", "2026-03-04")).toBe(3);
    expect(daysBetween("2026-03-04", "2026-03-01")).toBe(-3);
  });
});
