/**
 * `SITE_STATIONS` (#751): a site serves only the stations the setting names,
 * in its order, the first of them being the default station. Driven through
 * the read functions the way Vercel calls them: `GET(request)` with
 * `process.env` set and `fetch` faked, so Storj serves a station index of
 * three stations and the golden documents, and Ambient a `/devices` body.
 * No network.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { golden, goldenCurveText, goldenText } from "./golden.js";

const MAC = "00:11:22:33:44:55";
const OTHER = "00:11:22:33:44:66";
const THIRD = "00:11:22:33:44:77";
/** A MAC the station index does not list. */
const STRANGER = "AA:BB:CC:DD:EE:FF";
const STORJ = "https://gateway.storj.test";
const AMBIENT = "https://ambient.test/v1";
const INDEX_KEY = "snapshot/stations.json";
/** An event the raining golden has a curve for. */
const EVENT = Date.UTC(2026, 0, 7, 4);

const ENV = {
  STORJ_ACCESS_KEY_ID: "test-access",
  STORJ_SECRET_ACCESS_KEY: "test-secret",
  STORJ_ENDPOINT_URL: STORJ,
  STORJ_BUCKET: "lookout",
  AMBIENT_API_KEY: "test-api",
  AMBIENT_APPLICATION_KEY: "test-app",
  AMBIENT_ENDPOINT: AMBIENT,
};

/** The station index's stations, in inventory order; null: none stored. */
let index: string[] | null;
let calls: Request[];

/** A station index document listing `macs`, as the refresh run writes it. */
function indexDocument(macs: string[]) {
  return {
    schema_version: 1,
    kind: "station_index",
    built_at_ms: 1_767_918_000_000,
    stations: macs.map((mac) => ({
      mac,
      name: `Station ${mac.slice(-2)}`,
      tz: "America/Los_Angeles",
      newest_reading_ms: 1_767_917_700_000,
      archive_start_ms: 1_651_683_600_000,
    })),
  };
}

/** Every indexed station has the raining golden as its snapshot documents. */
function storjAnswer(key: string): Response {
  if (key === INDEX_KEY) {
    return index === null
      ? new Response("NoSuchKey", { status: 404 })
      : Response.json(indexDocument(index));
  }
  const doc = /^snapshot\/(.+)\.(dashboard|context|status)\.json$/.exec(key);
  if (doc && index?.includes(doc[1]!)) {
    return new Response(goldenText("raining", doc[2] as "dashboard" | "context" | "status"));
  }
  const curve = /^snapshot\/(.+)\.events\/(\d+)\.json$/.exec(key);
  if (curve && index?.includes(curve[1]!)) {
    return new Response(goldenCurveText("raining", Number(curve[2])));
  }
  return new Response("NoSuchKey", { status: 404 });
}

function fakeFetch(input: RequestInfo | URL, init?: RequestInit) {
  const request = new Request(input, init);
  calls.push(request);
  const url = new URL(request.url);
  if (url.origin === STORJ) {
    const key = decodeURIComponent(url.pathname).replace("/lookout/", "");
    return Promise.resolve(storjAnswer(key));
  }
  if (url.origin + "/v1" === AMBIENT) {
    return Promise.resolve(
      Response.json(
        [MAC, OTHER, THIRD, STRANGER].map((mac) => ({
          macAddress: mac,
          info: { name: "Ambient Name" },
          lastData: { dateutc: 1_767_917_700_000, tempf: 59.5 },
        })),
      ),
    );
  }
  return Promise.reject(new Error(`unexpected fetch ${request.url}`));
}

type Get = (request: Request) => Promise<Response>;
let routes: Record<"dashboard" | "current" | "event" | "status" | "stations", Get>;

/**
 * Load the read functions fresh, as a new function instance does, with
 * `SITE_STATIONS` set to `value` (left unset when undefined).
 */
async function serve(value: string | undefined): Promise<void> {
  if (value !== undefined) vi.stubEnv("SITE_STATIONS", value);
  vi.resetModules();
  routes = {
    dashboard: (await import("../api/dashboard.js")).GET,
    current: (await import("../api/current.js")).GET,
    event: (await import("../api/event.js")).GET,
    status: (await import("../api/status.js")).GET,
    stations: (await import("../api/stations.js")).GET,
  };
}

beforeEach(() => {
  index = [MAC, OTHER, THIRD];
  calls = [];
  for (const [name, value] of Object.entries(ENV)) vi.stubEnv(name, value);
  vi.stubGlobal("fetch", vi.fn(fakeFetch));
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

const get = (path: string) => new Request(`https://lookout.test${path}`);

/** A station's one URL spelling: `?station=` with the MAC upper case, encoded. */
const station = (mac: string) => `station=${encodeURIComponent(mac)}`;

/** Each station read's path for a station, in its one spelling. */
const STATION_PATHS = {
  dashboard: (mac: string) => `/dashboard?${station(mac)}`,
  current: (mac: string) => `/current?${station(mac)}`,
  event: (mac: string) => `/event?start=${EVENT}&${station(mac)}`,
  status: (mac: string) => `/status?${station(mac)}`,
} as const;

/** The default station's path for each station read. */
const DEFAULT_PATHS = {
  dashboard: "/dashboard",
  current: "/current",
  event: `/event?start=${EVENT}`,
  status: "/status",
} as const;

/** The parts of a response a caller sees. */
async function seen(response: Response) {
  return {
    status: response.status,
    cache: response.headers.get("cache-control"),
    body: await response.text(),
  };
}

/** The snapshot keys read for a station, the station index's left out. */
const stationKeys = () =>
  calls
    .filter((c) => c.url.startsWith(STORJ))
    .map((c) => decodeURIComponent(new URL(c.url).pathname).replace("/lookout/", ""))
    .filter((key) => key !== INDEX_KEY);

const ambientCalls = () => calls.filter((c) => c.url.startsWith(AMBIENT));

/** The MACs `/stations` lists, in order. */
async function listed(): Promise<string[]> {
  const response = await routes.stations(get("/stations"));
  expect(response.status).toBe(200);
  const body = (await response.json()) as { stations: { mac: string }[] };
  return body.stations.map((s) => s.mac);
}

describe("SITE_STATIONS naming two of three stations in reverse order", () => {
  // Lower case and spaced, to show both are ignored.
  const SETTING = ` ${OTHER.toLowerCase()} , ${MAC.toLowerCase()} `;

  it("lists those two, in the setting's order, as the index spells them", async () => {
    await serve(SETTING);

    const response = await routes.stations(get("/stations"));
    const body = (await response.json()) as ReturnType<typeof indexDocument>;

    expect(body.stations.map((s) => s.mac)).toEqual([OTHER, MAC]);
    // The rest of the index is as the refresh run published it.
    expect(body).toEqual({ ...indexDocument([MAC, OTHER, THIRD]), stations: body.stations });
    expect(body.stations[0]).toEqual(indexDocument([OTHER]).stations[0]);
  });

  it.each(Object.keys(DEFAULT_PATHS) as (keyof typeof DEFAULT_PATHS)[])(
    "makes the first the default station for /%s",
    async (route) => {
      await serve(SETTING);

      const response = await routes[route](get(DEFAULT_PATHS[route]));

      expect(response.status).toBe(200);
      expect(stationKeys()[0]).toMatch(new RegExp(`^snapshot/${OTHER}\\.`));
    },
  );

  it("still serves the second when it is named", async () => {
    await serve(SETTING);

    const response = await routes.dashboard(get(STATION_PATHS.dashboard(MAC)));

    expect(response.status).toBe(200);
    expect(await response.json()).toEqual(golden("raining", "dashboard"));
    expect(stationKeys()).toEqual([`snapshot/${MAC}.dashboard.json`]);
  });

  it.each(Object.keys(STATION_PATHS) as (keyof typeof STATION_PATHS)[])(
    "answers /%s for the filtered-out station as for an unknown one, reading nothing for it",
    async (route) => {
      await serve(SETTING);
      const unknown = await seen(await routes[route](get(STATION_PATHS[route](STRANGER))));

      calls = [];
      const filtered = await seen(await routes[route](get(STATION_PATHS[route](THIRD))));

      expect(filtered).toEqual(unknown);
      expect(filtered.status).toBe(404);
      expect(stationKeys()).toEqual([]);
      expect(ambientCalls()).toEqual([]);
    },
  );
});

describe("SITE_STATIONS with a MAC the index does not list", () => {
  it("skips it without error", async () => {
    await serve(`${STRANGER},${THIRD},${MAC}`);

    expect(await listed()).toEqual([THIRD, MAC]);
    await routes.dashboard(get("/dashboard"));
    expect(stationKeys()).toEqual([`snapshot/${THIRD}.dashboard.json`]);
  });

  it("answers as before the first index when it names none of the index's stations", async () => {
    index = null;
    await serve(undefined);
    const before = {
      stations: await seen(await routes.stations(get("/stations"))),
      dashboard: await seen(await routes.dashboard(get("/dashboard"))),
    };

    index = [MAC, OTHER, THIRD];
    await serve(STRANGER);
    const none = {
      stations: await seen(await routes.stations(get("/stations"))),
      dashboard: await seen(await routes.dashboard(get("/dashboard"))),
    };

    expect(none).toEqual(before);
    expect(none.stations.status).toBe(404);
    expect(stationKeys()).toEqual([]);
  });
});

describe("SITE_STATIONS unset or empty", () => {
  it.each([
    ["unset", undefined],
    ["empty", ""],
    ["blank entries only", " , ,"],
  ])("serves the whole index in inventory order when %s", async (_, value) => {
    await serve(value);

    expect(await listed()).toEqual([MAC, OTHER, THIRD]);
    const response = await routes.dashboard(get(STATION_PATHS.dashboard(THIRD)));
    expect(response.status).toBe(200);
  });
});

it("lists a station named twice once, at its first place", async () => {
  await serve(`${OTHER},${MAC},${OTHER.toLowerCase()}`);

  expect(await listed()).toEqual([OTHER, MAC]);
});
