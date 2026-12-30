/**
 * The One Format Rule (DESIGN.md): times as `9:36 am`, dates with times as
 * `Oct 27, 11:00 pm`, durations as `1 d 10 h`, `5 h 12 m` or `45 m`, all in
 * the station's time zone (the snapshot's `station.tz`), and imperial
 * units. Every view writes its
 * times, durations, month names and units through this module.
 */

let stationZone: string | null = null;
const formats = new Map<string, Intl.DateTimeFormat>();

/**
 * Name the station's time zone: the site holds no copy of station metadata,
 * so every loaded document sets the zone its snapshot names (ADR-0005).
 *
 * @param tz - An IANA zone name, e.g. `Asia/Tokyo`.
 */
export function setStationZone(tz: string): void {
  stationZone = tz;
}

/**
 * A formatter in the station's zone, built once per zone and options.
 *
 * @param locale - The formatter's locale.
 * @param options - The formatter's options; the zone is the station's.
 * @returns The formatter.
 * @throws When no document has named the station's zone yet.
 */
export function stationFormat(
  locale: string,
  options: Intl.DateTimeFormatOptions,
): Intl.DateTimeFormat {
  if (stationZone === null) throw new Error("the station's time zone is not set");
  const key = `${stationZone}|${locale}|${JSON.stringify(options)}`;
  let format = formats.get(key);
  if (format === undefined) {
    format = new Intl.DateTimeFormat(locale, { ...options, timeZone: stationZone });
    formats.set(key, format);
  }
  return format;
}

/** The stale limit of a snapshot published before it carried its own (#802). */
const FALLBACK_STALE_AFTER_MINUTES = 15;

/**
 * How old a snapshot's reading is when it turns stale (GLOSSARY): the limit
 * the snapshot publishes.
 *
 * @param snapshot - The dashboard snapshot; without the limit, 15 minutes.
 * @returns The limit in milliseconds.
 */
export function staleAfterMs(snapshot: { stale_after_minutes?: number }): number {
  return (snapshot.stale_after_minutes ?? FALLBACK_STALE_AFTER_MINUTES) * 60_000;
}

export const HOUR_MS = 3_600_000;
export const DAY_MS = 24 * HOUR_MS;

/** The calendar's months, short, January first. */
export const MONTHS: readonly string[] = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

/** The water year starts on Oct 1 (calendar month 10). */
export const WATER_YEAR_START_MONTH = 10;

/** The water year's months, short: it runs Oct through Sep. */
export const WATER_MONTHS: readonly string[] = [
  ...MONTHS.slice(WATER_YEAR_START_MONTH - 1),
  ...MONTHS.slice(0, WATER_YEAR_START_MONTH - 1),
];

/** A rain day has at least this many inches (`WET_DAY_IN` in Python). */
export const WET_DAY_IN = 0.01;

/** The water year's label, e.g. `Oct 2025 to Sep 2026`. */
export function waterYearSpan(waterYear: number): string {
  return `${WATER_MONTHS[0]} ${waterYear - 1} to ${WATER_MONTHS[11]} ${waterYear}`;
}

const LONG_MONTH = new Intl.DateTimeFormat("en-US", { timeZone: "UTC", month: "long" });

/**
 * A month's full name, e.g. `October`.
 *
 * @param month - 1 (January) to 12.
 * @returns The name.
 */
export function monthLongName(month: number): string {
  return LONG_MONTH.format(Date.UTC(2000, month - 1, 15));
}

/** The stamp formatter in the station's zone. */
const stamp = () =>
  stationFormat("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    hour12: true,
  });

/**
 * A date with a time, e.g. `Jan 8, 4:45 pm`.
 *
 * @param ms - Epoch milliseconds UTC.
 * @returns The stamp in the station's time.
 */
export function formatStamp(ms: number): string {
  const parts = Object.fromEntries(
    stamp()
      .formatToParts(ms)
      .map((part) => [part.type, part.value]),
  );
  const period = (parts.dayPeriod ?? "").toLowerCase();
  return `${parts.month} ${parts.day}, ${parts.hour}:${parts.minute} ${period}`;
}

/**
 * A time of day, e.g. `1:05 pm`.
 *
 * @param ms - Epoch milliseconds UTC.
 * @returns The time in the station's time.
 */
export function formatTime(ms: number): string {
  const { clock, period } = timeParts(ms);
  return `${clock} ${period}`;
}

/**
 * A time of day in its two parts, for a view that sets them apart, e.g.
 * `{ clock: "1:05", period: "pm" }`.
 *
 * @param ms - Epoch milliseconds UTC.
 * @returns The station-local clock reading and its `am` or `pm`.
 */
export function timeParts(ms: number): { clock: string; period: string } {
  const parts = Object.fromEntries(
    stamp()
      .formatToParts(ms)
      .map((part) => [part.type, part.value]),
  );
  return {
    clock: `${parts.hour}:${parts.minute}`,
    period: (parts.dayPeriod ?? "").toLowerCase(),
  };
}

/** The month-name formatter in the station's zone. */
const localMonth = () => stationFormat("en-US", { month: "long" });

/**
 * The full name of a time's station month, e.g. `January`.
 *
 * @param ms - Epoch milliseconds UTC.
 * @returns The month's name.
 */
export function localMonthName(ms: number): string {
  return localMonth().format(ms);
}

/**
 * A duration, e.g. `45 m`, `5 h 12 m`, `1 d 10 h`; `under 1 m` below a minute.
 *
 * @param ms - The duration in milliseconds.
 * @returns The duration in words.
 */
export function formatDuration(ms: number): string {
  const minutes = Math.floor(Math.max(0, ms) / 60_000);
  if (minutes < 1) return "under 1 m";
  if (minutes < 60) return `${minutes} m`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return hoursAndMinutes(minutes);
  return `${Math.floor(hours / 24)} d ${hours % 24} h`;
}

/**
 * A duration the way a person says it, for a headline: minutes under an hour,
 * whole hours under 3 days, the nearest half day under 7 days, whole days
 * after. `about` leads a value that was rounded. Evidence keeps
 * {@link formatDuration}.
 *
 * @param ms - The duration in milliseconds.
 * @returns The duration in words, e.g. `about 26 hours`, `3.5 days`.
 */
export function formatDurationSpoken(ms: number): string {
  const minutes = Math.floor(Math.max(0, ms) / 60_000);
  if (minutes < 1) return "under 1 minute";
  const plural = (n: number, unit: string) => `${n} ${unit}${n === 1 ? "" : "s"}`;
  if (minutes < 60) return plural(minutes, "minute");
  const spoken = (value: number, exact: boolean, unit: string) =>
    `${exact ? "" : "about "}${plural(value, unit)}`;
  if (minutes < 72 * 60) {
    const hours = Math.round(minutes / 60);
    return spoken(hours, minutes === hours * 60, "hour");
  }
  if (minutes < 7 * 24 * 60) {
    const halves = Math.round(minutes / (12 * 60)) / 2;
    return spoken(halves, minutes === halves * 24 * 60, "day");
  }
  const days = Math.round(minutes / (24 * 60));
  return spoken(days, minutes === days * 24 * 60, "day");
}

/**
 * A duration in hours that never goes to days, e.g. `30 h`, `47 h 30 m`,
 * `45 m`: for a span bounded by a day or two.
 *
 * @param ms - The duration in milliseconds.
 * @param options - `noBreak` joins the words with no-break spaces, so the
 *   duration never wraps across lines.
 * @returns The duration in words.
 */
export function formatHours(ms: number, options: { noBreak?: boolean } = {}): string {
  const minutes = Math.floor(Math.max(0, ms) / 60_000);
  const text = minutes < 1 ? "under 1 m" : minutes < 60 ? `${minutes} m` : hoursAndMinutes(minutes);
  return options.noBreak ? text.replaceAll(" ", "\u00a0") : text;
}

/** `3 h` or `5 h 12 m` from whole minutes, an hour or more. */
function hoursAndMinutes(minutes: number): string {
  const m = minutes % 60;
  const h = Math.floor(minutes / 60);
  return m ? `${h} h ${m} m` : `${h} h`;
}

/**
 * A duration given in days, e.g. `1 d 22 h` since it last rained.
 *
 * @param days - Fractional days.
 * @returns The duration in words.
 */
export function formatDays(days: number): string {
  return formatDuration(days * DAY_MS);
}

/** A duration given in days, spoken for a headline: see {@link formatDurationSpoken}. */
export function formatDaysSpoken(days: number): string {
  return formatDurationSpoken(days * DAY_MS);
}

/**
 * A count of days, as a usual dry spell reads: `1 day`, `2 days`, `1.5 days`
 * (a median can fall between two whole days).
 *
 * @param days - The count.
 * @returns The count in words.
 */
export function formatDayCount(days: number): string {
  return `${Number.isInteger(days) ? days : days.toFixed(1)} ${days === 1 ? "day" : "days"}`;
}

/** The hour formatter in the station's zone. */
const hourOf = () => stationFormat("en-US", { hour: "numeric", hourCycle: "h23" });

/**
 * The station-local hour of a time.
 *
 * @param ms - Epoch milliseconds UTC.
 * @returns 0 to 23.
 */
export function localHour(ms: number): number {
  return Number(hourOf().format(ms));
}

/** The hour-and-minute formatter in the station's zone. */
const clockOf = () =>
  stationFormat("en-US", { hour: "numeric", minute: "numeric", hourCycle: "h23" });

/**
 * A time's place on the station's wall clock, in hours since midnight.
 *
 * @param ms - Epoch milliseconds UTC.
 * @returns 0 up to 24.
 */
export function clockHours(ms: number): number {
  const parts = clockOf().formatToParts(ms);
  const value = (type: string) => Number(parts.find((p) => p.type === type)?.value ?? 0);
  return value("hour") + value("minute") / 60;
}

/** 1st, 2nd, 3rd, 4th … 11th, 12th, 13th … 21st, 100th. */
export function ordinal(n: number): string {
  const tens = n % 100;
  if (tens >= 11 && tens <= 13) return `${n}th`;
  return `${n}${({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[n % 10] ?? "th"}`;
}

/**
 * An hour of the day, e.g. `midnight`, `3 am`, `noon`, `9 pm`.
 *
 * @param hour - 0 to 23.
 * @returns The hour in words.
 */
export function hourText(hour: number): string {
  if (hour === 0) return "midnight";
  if (hour === 12) return "noon";
  return hour < 12 ? `${hour} am` : `${hour - 12} pm`;
}

/**
 * A time's station-local hour in words, e.g. `noon`, `3 pm`.
 *
 * @param ms - Epoch milliseconds UTC.
 * @returns The hour in words.
 */
export function hourName(ms: number): string {
  return hourText(localHour(ms));
}

/**
 * A station-local day, e.g. `Jan 8`, or `Jan 8, 2026` with the year.
 *
 * @param iso - "YYYY-MM-DD".
 * @param withYear - Add the year.
 * @returns The day in words.
 */
export function dayText(iso: string, withYear = false): string {
  const text = `${MONTHS[Number(iso.slice(5, 7)) - 1]} ${Number(iso.slice(8, 10))}`;
  return withYear ? `${text}, ${iso.slice(0, 4)}` : text;
}

/**
 * A station-local day said against today, as words to follow a time:
 * "11 pm yesterday", "11 pm on Nov 17".
 *
 * @param day - "YYYY-MM-DD", e.g. a reading's `localDay`.
 * @param today - "YYYY-MM-DD", the snapshot's today.
 * @returns null for today, "yesterday", or "on Nov 17" for any other day.
 */
export function relativeDay(day: string, today: string): string | null {
  if (day === today) return null;
  return daysBetween(day, today) === 1 ? "yesterday" : `on ${dayText(day)}`;
}

/** The calendar-day formatter in the station's zone. */
const dayOf = () => stationFormat("en-CA", {});

/**
 * The station's calendar day of a time.
 *
 * @param ms - Epoch milliseconds UTC.
 * @returns "YYYY-MM-DD".
 */
export function localDay(ms: number): string {
  return dayOf().format(ms);
}

/**
 * The day `offset` days after an ISO day.
 *
 * @param iso - "YYYY-MM-DD".
 * @param offset - Days to add.
 * @returns "YYYY-MM-DD".
 */
export function addDays(iso: string, offset: number): string {
  return new Date(dayMs(iso) + offset * DAY_MS).toISOString().slice(0, 10);
}

/** A "YYYY-MM-DD" day as UTC midnight in ms. */
function dayMs(iso: string): number {
  return Date.UTC(+iso.slice(0, 4), +iso.slice(5, 7) - 1, +iso.slice(8, 10));
}

/**
 * Whole days from `first` to `day`.
 *
 * @param first - "YYYY-MM-DD".
 * @param day - "YYYY-MM-DD".
 * @returns The days between them; negative when `day` is earlier.
 */
export function daysBetween(first: string, day: string): number {
  return Math.round((dayMs(day) - dayMs(first)) / DAY_MS);
}

// ---------- units ----------

/**
 * Degrees Fahrenheit, e.g. `52.3°`.
 *
 * @param value - Degrees.
 * @param digits - Decimals; 0 rounds to whole degrees.
 * @returns The temperature.
 */
export function degrees(value: number, digits = 1): string {
  return `${signed(value, digits)}°`;
}

/** Options for `signed`. */
export interface SignedOptions {
  /** Write "+" before a positive number (a change, not a reading). */
  plus?: boolean;
}

/**
 * The one signed number: a negative prints with U+2212 (the true minus, which
 * screen readers say as "minus"), never an ASCII hyphen. A value that rounds
 * to zero prints "0" with no sign, so no "−0".
 *
 * @param value - The number.
 * @param digits - Decimals; 0 rounds to whole numbers.
 * @param options - `plus: true` marks a positive value with "+".
 * @returns E.g. `52.3`, `−12`, `+3`.
 */
export function signed(value: number, digits = 1, options: SignedOptions = {}): string {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  if (value < 0) return `−${text}`;
  return options.plus ? `+${text}` : text;
}

/** Options for `inches`. */
export interface InchOptions {
  /** Fixed decimals; by default two, and one from 10 in up. */
  digits?: number;
  /** Write " in" after the number (the default). */
  unit?: boolean;
}

/**
 * Rain in inches, e.g. `0.30 in`, `12.4 in`.
 *
 * @param value - Inches.
 * @param options - Fixed `digits`; `unit: false` for the bare number.
 * @returns The amount.
 */
export function inches(value: number, options: InchOptions = {}): string {
  const digits = options.digits ?? (value >= 10 ? 1 : 2);
  const text = value.toFixed(digits);
  return options.unit === false ? text : `${text} in`;
}

/** The rain rate's unit, everywhere (#647 call 1). */
export const RATE_UNIT = "in/hr";

/** A rain rate, e.g. `0.12 in/hr`. */
export function inchesPerHour(value: number): string {
  return `${value.toFixed(2)} ${RATE_UNIT}`;
}

/**
 * Wind speed, e.g. `4.3 mph`.
 *
 * @param value - Miles per hour.
 * @param options - `unit: false` for the bare number.
 * @returns The speed.
 */
export function mph(value: number, options: { unit?: boolean } = {}): string {
  const text = value.toFixed(1);
  return options.unit === false ? text : `${text} mph`;
}

/** A whole percent, e.g. `81%` (relative humidity). */
export function percent(value: number): string {
  return `${Math.round(value)}%`;
}

/**
 * A reading in its format, or `n/a` when it is not known (never zero).
 *
 * @param value - The reading, or null.
 * @param format - Its format, e.g. `mph`.
 * @returns E.g. `4.3 mph`, or `n/a`.
 */
export function known(value: number | null, format: (v: number) => string): string {
  return value === null ? "n/a" : format(value);
}

/** Pressure in inches of mercury, bare, e.g. `29.67`. */
export function inHg(value: number): string {
  return value.toFixed(2);
}

/** The 16 compass points, clockwise from north. */
const COMPASS = [
  "N",
  "NNE",
  "NE",
  "ENE",
  "E",
  "ESE",
  "SE",
  "SSE",
  "S",
  "SSW",
  "SW",
  "WSW",
  "W",
  "WNW",
  "NW",
  "NNW",
] as const;

/**
 * A wind direction as the nearest of the 16 compass points, e.g. `SE`.
 *
 * @param deg - Degrees clockwise from north, where the wind blows from.
 * @returns The compass point.
 */
export function compassPoint(deg: number): string {
  const index = Math.round((((deg % 360) + 360) % 360) / 22.5) % 16;
  return COMPASS[index]!;
}

/** Solar radiation, e.g. `412 W/m²`. */
export function wattsPerM2(value: number): string {
  return `${Math.round(value)} W/m²`;
}

/**
 * Solar energy per m²: two decimals, one from 10 up, none from 100 up.
 *
 * @param value - kWh per m².
 * @param options - `unit: false` for the bare number.
 * @returns E.g. `2.41 kWh/m²`.
 */
export function kwhPerM2(value: number, options: { unit?: boolean } = {}): string {
  const text = value.toFixed(value >= 100 ? 0 : value >= 10 ? 1 : 2);
  return options.unit === false ? text : `${text} kWh/m²`;
}

/** How old the newest observation is, as the header shows it. */
export interface DataAge {
  /** Milliseconds since the observation, or null with none. */
  ageMs: number | null;
  /** True from the stale limit on, or with no observation. */
  stale: boolean;
  /** The words the header shows. */
  text: string;
}

/**
 * The data age, computed in the browser from the newest observation time so
 * that it keeps counting when the snapshot itself is old.
 *
 * @param observedAtMs - The newest observation, or null.
 * @param nowMs - The browser's clock.
 * @param staleMs - The stale limit; see {@link staleAfterMs}.
 * @returns The age, whether it is stale, and its words.
 */
export function dataAge(
  observedAtMs: number | null,
  nowMs: number,
  staleMs: number = staleAfterMs({}),
): DataAge {
  if (observedAtMs === null) {
    return { ageMs: null, stale: true, text: "No reading yet" };
  }
  const ageMs = Math.max(0, nowMs - observedAtMs);
  const stale = ageMs >= staleMs;
  const duration = formatDuration(ageMs);
  return { ageMs, stale, text: stale ? `Stale: ${duration} old` : `${duration} ago` };
}
