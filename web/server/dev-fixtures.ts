/**
 * The lane server's read functions: `/dashboard`, `/current`, `/event`,
 * `/status` and `/stations` served by the real handlers from the golden
 * documents in `tests/golden/snapshots/` (for `/status`,
 * `tests/golden/status/`; for `/stations`, `tests/golden/stations/`), with no
 * secrets and no network.
 *
 * - `?fixture=dry|raining|seasoned` (or `LOOKOUT_FIXTURE`) picks the golden; `dry` by
 *   default.
 * - `?age=<minutes>` (or `LOOKOUT_AGE_MIN`) shifts every `_ms` time by one
 *   offset so the newest observation is that many minutes old, and every
 *   ISO day (a `_day`, `day`, `unlocks_on` or `date` field, a day `key` or
 *   a `first..last` span)
 *   by the station days that offset crosses, so day labels agree with the
 *   times. Month keys ("YYYY-MM"), water years and day indexes are not
 *   moved. Without `age` the goldens are served as recorded, which is long
 *   stale.
 * - `?variant=calm|held-above|held-below` edits the served dashboard for a
 *   state no golden holds (#635): `calm` is a light wind with a null direction;
 *   `held-above` and `held-below` make the feature a held temperature reading
 *   back inside its usual range, on that side. Python decides these in real
 *   snapshots; here they are only to look at.
 * - `/current` carries no live reading (`last_data: null`): Ambient is never
 *   called in dev.
 * - `/event?start=<ms>` serves the golden curve files in
 *   `tests/golden/snapshots/events/<scenario>.<start_ms>.json`, shifted by
 *   the same offset (so a start read from a shifted `/dashboard` finds its
 *   file, matched to the nearest recorded start).
 * - The golden station index lists the golden's station, the default, then
 *   Salmon Run, which has no golden snapshot: `?station=` for it answers
 *   404, as a station whose snapshot is lost does.
 * - `/api/v1/version` is the real function over the checkout's `VERSION`,
 *   with the SHA "local"; it reads no golden, and refuses `fixture` and
 *   `age` as it refuses any query parameter.
 */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import type { Plugin, PreviewServer, ViteDevServer } from "vite";

import { DAY_MS, addDays } from "../src/format.js";
import { parseStationIndex } from "../src/stations.js";
import type { Env } from "./env.js";
import { handleEvent } from "./event.js";
import type { ReadSources } from "./handlers.js";
import {
  errorResponse,
  handleCurrent,
  handleDashboard,
  handleDashboardV1,
  handleStations,
  handleStatus,
} from "./handlers.js";
import { handleVersion, readRelease } from "./release.js";
import type { SnapshotKind } from "./storj.js";

/** Where the goldens live, relative to this file. */
const GOLDEN_DIR = resolve(import.meta.dirname, "../../tests/golden/snapshots");

/** Where the golden status documents live (`tests/test_status.py`). */
const STATUS_DIR = resolve(import.meta.dirname, "../../tests/golden/status");

/** Where the golden station indexes live (`tests/test_station_index.py`). */
const STATIONS_DIR = resolve(import.meta.dirname, "../../tests/golden/stations");

const SCENARIOS = ["dry", "raining", "seasoned"] as const;
type Scenario = (typeof SCENARIOS)[number];

/** One golden document, parsed. */
function goldenDoc(scenario: Scenario, kind: SnapshotKind | "stations"): Record<string, unknown> {
  const dir = kind === "status" ? STATUS_DIR : kind === "stations" ? STATIONS_DIR : GOLDEN_DIR;
  const text = readFileSync(`${dir}/${scenario}.${kind}.json`, "utf8");
  return JSON.parse(text) as Record<string, unknown>;
}

/**
 * Each `age` request shifts by its own clock, so a start read from an
 * earlier `/dashboard` is off by the time since; match within this.
 */
const CURVE_MATCH_MS = 6 * 60 * 60_000;

/** The golden curve file nearest a recorded start, or null when none is near. */
function goldenCurve(scenario: Scenario, startMs: number): string | null {
  const dir = `${GOLDEN_DIR}/events`;
  if (!existsSync(dir)) return null;
  const starts = readdirSync(dir)
    .map((name) => new RegExp(`^${scenario}\\.(\\d+)\\.json$`).exec(name)?.[1])
    .filter((start): start is string => start !== undefined)
    .map(Number);
  const near = starts.find((start) => Math.abs(start - startMs) <= CURVE_MATCH_MS);
  return near === undefined ? null : readFileSync(`${dir}/${scenario}.${near}.json`, "utf8");
}

const VARIANTS = ["calm", "held-above", "held-below"] as const;
type Variant = (typeof VARIANTS)[number];

/** A dashboard edited to show one state no golden holds (`?variant=`). */
function applyVariant(doc: Record<string, unknown>, variant: Variant): Record<string, unknown> {
  if (variant === "calm") {
    const current = doc.current as Record<string, unknown>;
    return {
      ...doc,
      current: { ...current, wind_speed_mph: 0.6, wind_dir_deg: null, wind_gust_mph: 1.1 },
    };
  }
  const since = ((doc.observed_at_ms as number | null) ?? 0) - 2 * 3_600_000;
  const feature = {
    kind: "unusual",
    reading: "temperature",
    value: 64,
    unit: "f",
    percentile: 62,
    event_start_ms: null,
    since_ms: since,
    held: true,
    outside_usual: false,
    direction: variant === "held-above" ? "above" : "below",
  };
  return { ...doc, feature };
}

/** How far a served golden moves: milliseconds, and the station days that crosses. */
interface Shift {
  ms: number;
  days: number;
}

/** The station's days between two times' calendar days, in the golden's zone. */
function daysBetween(tz: string, fromMs: number, toMs: number): number {
  const format = new Intl.DateTimeFormat("en-CA", { timeZone: tz });
  const day = (ms: number) => Date.parse(format.format(ms));
  return Math.round((day(toMs) - day(fromMs)) / DAY_MS);
}

/** A time, or each time in a list of times, moved. */
function shiftTime(item: unknown, shift: Shift): unknown {
  if (typeof item === "number") return item + shift.ms;
  if (Array.isArray(item) && item.every((t) => typeof t === "number")) {
    return item.map((t: number) => t + shift.ms);
  }
  return shiftTimes(item, shift);
}

const ISO_DAY = /^\d{4}-\d{2}-\d{2}$/;

/**
 * Keys that hold an ISO day besides `*_day`: a day row's `day`, a day's
 * `key`, and the record depth's `unlocks_on` and next unlock `date` (#470).
 */
const DAY_KEYS = new Set(["day", "key", "unlocks_on", "date"]);
const DAY_SPAN = /^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})$/;

/** An ISO day, or a `first..last` span of them, moved; anything else as is. */
function shiftDay(item: unknown, shift: Shift): unknown {
  if (typeof item !== "string") return shiftTimes(item, shift);
  if (ISO_DAY.test(item)) return addDays(item, shift.days);
  const span = DAY_SPAN.exec(item);
  return span ? `${addDays(span[1]!, shift.days)}..${addDays(span[2]!, shift.days)}` : item;
}

/** Move every `_ms` time and every ISO day, at any depth. */
function shiftTimes(value: unknown, shift: Shift): unknown {
  if (Array.isArray(value)) return value.map((item) => shiftTimes(item, shift));
  if (typeof value !== "object" || value === null) return value;
  return Object.fromEntries(
    Object.entries(value).map(([key, item]) => [
      key,
      key.endsWith("_ms")
        ? shiftTime(item, shift)
        : key.endsWith("_day") || DAY_KEYS.has(key)
          ? shiftDay(item, shift)
          : shiftTimes(item, shift),
    ]),
  );
}

/** Read sources over one golden, shifted so it is `ageMinutes` old. */
function fixtureSources(
  scenario: Scenario,
  ageMinutes: number | null,
  nowMs: number,
  variant: Variant | null,
): ReadSources {
  const head = goldenDoc(scenario, "dashboard");
  const { mac, tz } = head.station as { mac: string; tz: string };
  const observed = head.observed_at_ms as number | null;
  const delta =
    ageMinutes === null || observed === null ? 0 : nowMs - ageMinutes * 60_000 - observed;
  const shift: Shift = {
    ms: delta,
    days: observed === null ? 0 : daysBetween(tz, observed, observed + delta),
  };
  return {
    readStations: async () => parseStationIndex(shiftTimes(goldenDoc(scenario, "stations"), shift)),
    readSnapshot: async (asked, kind) =>
      asked !== mac
        ? null
        : JSON.stringify(
            shiftTimes(
              variant !== null && kind === "dashboard"
                ? applyVariant(goldenDoc(scenario, kind), variant)
                : goldenDoc(scenario, kind),
              shift,
            ),
          ),
    readLive: async () => null,
    readCurve: async (asked, startMs) => {
      const text = asked === mac ? goldenCurve(scenario, startMs - delta) : null;
      return text === null ? null : JSON.stringify(shiftTimes(JSON.parse(text), shift));
    },
  };
}

/** The lane server's own query parameters. */
const DEV_PARAMS = ["fixture", "age", "variant"] as const;

/**
 * Answer a lane-server request for `/dashboard`, `/current`, `/event`,
 * `/status`, `/stations` or a client API path (`/api/v1/…`, ADR-0012).
 *
 * @param url - The request path and query, e.g. `/dashboard?fixture=raining`.
 * @param env - The environment (`LOOKOUT_FIXTURE`, `LOOKOUT_AGE_MIN`).
 * @param nowMs - The clock, for `age`.
 * @returns The response, or null for any other path.
 */
export async function devResponse(url: string, env: Env, nowMs: number): Promise<Response | null> {
  const parsed = new URL(url, "http://lane.local");
  if (parsed.pathname === "/api/v1/version") {
    // The lane server is never a Vercel build: the SHA is "local".
    return handleVersion(new Request(parsed), () => readRelease({}));
  }
  const handler = {
    "/dashboard": handleDashboard,
    "/current": handleCurrent,
    "/event": handleEvent,
    "/status": handleStatus,
    "/stations": handleStations,
    "/api/v1/dashboard": handleDashboardV1,
    "/api/v1/stations": handleStations,
  }[parsed.pathname];
  if (!handler) return null;

  const scenario = parsed.searchParams.get("fixture") ?? env.LOOKOUT_FIXTURE ?? "dry";
  if (!SCENARIOS.includes(scenario as Scenario)) {
    return errorResponse(400, `fixture must be one of ${SCENARIOS.join(", ")}`);
  }
  const ageText = parsed.searchParams.get("age") ?? env.LOOKOUT_AGE_MIN ?? "";
  const age = ageText === "" ? null : Number(ageText);
  if (age !== null && !Number.isFinite(age)) {
    return errorResponse(400, "age must be a number of minutes");
  }
  const variant = parsed.searchParams.get("variant");
  if (variant !== null && !VARIANTS.includes(variant as Variant)) {
    return errorResponse(400, `variant must be one of ${VARIANTS.join(", ")}`);
  }
  const sources = fixtureSources(scenario as Scenario, age, nowMs, variant as Variant | null);
  // `fixture` and `age` are the lane server's own: the real read functions
  // refuse them, so they are taken off before the handler sees the request,
  // and put back on any redirect it answers.
  const own = new URLSearchParams();
  for (const name of DEV_PARAMS) {
    const value = parsed.searchParams.get(name);
    if (value !== null) own.set(name, value);
    parsed.searchParams.delete(name);
  }
  const response = await handler(new Request(parsed), sources);
  const location = response.headers.get("location");
  if (location === null || !own.size) return response;
  const headers = new Headers(response.headers);
  headers.set("location", `${location}${location.includes("?") ? "&" : "?"}${own}`);
  return new Response(response.body, { status: response.status, headers });
}

/**
 * A Vite plugin serving `/dashboard`, `/current`, `/event`, `/status` and
 * `/stations`, and the client API's `/api/v1/dashboard` and `/api/v1/stations`,
 * from the goldens on the dev server, and on `vite preview` over the built page,
 * and `/api/v1/version` from the checkout.
 *
 * @returns The plugin.
 */
export function goldenReadFunctions(): Plugin {
  const serve = (server: ViteDevServer | PreviewServer) => {
    server.middlewares.use((req, res, next) => {
      devResponse(req.url ?? "/", process.env, Date.now())
        .then(async (response) => {
          if (!response) return next();
          res.statusCode = response.status;
          response.headers.forEach((value, name) => res.setHeader(name, value));
          res.end(await response.text());
        })
        .catch(next);
    });
  };
  return {
    name: "lookout-golden-read-functions",
    configureServer: serve,
    configurePreviewServer: serve,
  };
}
