/**
 * `/current` across named Ambient accounts (#750): `AMBIENT_ACCOUNTS` lists
 * `<name>:<key>` pairs, tried in order; unset, `AMBIENT_API_KEY` is the one
 * account. Called the way Vercel calls it, `GET(request)` with `process.env`
 * set and `fetch` faked: Storj serves the station index and the raining
 * context, and Ambient answers `/devices` by API key. No network.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { golden, goldenText } from "./golden.js";

const MAC = "00:11:22:33:44:55";
const OTHER = "00:11:22:33:44:66";
const STORJ = "https://gateway.storj.test";
const AMBIENT = "https://ambient.test/v1";

const MATT_KEY = "matt-key-0123456789abcdef";
const KURT_KEY = "kurt-key-fedcba9876543210";
const SINGLE_KEY = "single-key-5555aaaa";
const APP_KEY = "app-key-77778888";
/** A real Ambient key: 64 hex characters, too long to pass for an account name. */
const REAL_KEY = "0123456789abcdef".repeat(4);
const KEYS = [MATT_KEY, KURT_KEY, SINGLE_KEY, APP_KEY, REAL_KEY];

const ENV = {
  STORJ_ACCESS_KEY_ID: "test-access",
  STORJ_SECRET_ACCESS_KEY: "test-secret",
  STORJ_ENDPOINT_URL: STORJ,
  STORJ_BUCKET: "lookout",
  AMBIENT_APPLICATION_KEY: APP_KEY,
  AMBIENT_ENDPOINT: AMBIENT,
};

/** How Ambient answers one API key: a device list, a status, or a rejection. */
type Answer = unknown[] | number | "reject";

let answers: Record<string, Answer>;
/** The API key of each `/devices` call, in order. */
let asked: string[];

function device(mac: string, dateutc: number) {
  return { macAddress: mac, info: { name: `Ambient ${mac.slice(-2)}` }, lastData: { dateutc } };
}

function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = new URL(new Request(input, init).url);
  if (url.origin === STORJ) {
    const key = decodeURIComponent(url.pathname).replace("/lookout/", "");
    if (key === "snapshot/stations.json") {
      return Promise.resolve(
        Response.json({
          schema_version: 1,
          kind: "station_index",
          built_at_ms: 0,
          stations: [MAC, OTHER].map((mac) => ({
            mac,
            name: null,
            tz: "America/Los_Angeles",
            newest_reading_ms: null,
            archive_start_ms: null,
          })),
        }),
      );
    }
    if (key === `snapshot/${MAC}.context.json`) {
      return Promise.resolve(new Response(goldenText("raining", "context")));
    }
    return Promise.resolve(new Response("NoSuchKey", { status: 404 }));
  }
  if (url.href.startsWith(`${AMBIENT}/devices`)) {
    const apiKey = url.searchParams.get("apiKey") ?? "";
    asked.push(apiKey);
    const answer = answers[apiKey] ?? 401;
    if (answer === "reject") {
      // What a network failure can look like: the URL, keys and all.
      return Promise.reject(new TypeError(`fetch failed: ${apiKey} ${url.href}`));
    }
    if (typeof answer === "number") {
      return Promise.resolve(new Response(`bad key ${apiKey}`, { status: answer }));
    }
    return Promise.resolve(Response.json(answer));
  }
  return Promise.reject(new Error(`unexpected fetch ${url.href}`));
}

let logged: ReturnType<typeof vi.spyOn>;
let currentGET: (request: Request) => Promise<Response>;
let dashboardGET: (request: Request) => Promise<Response>;

beforeEach(async () => {
  answers = {};
  asked = [];
  for (const [name, value] of Object.entries(ENV)) vi.stubEnv(name, value);
  vi.stubEnv("AMBIENT_API_KEY", "");
  vi.stubEnv("AMBIENT_ACCOUNTS", "");
  vi.stubGlobal("fetch", vi.fn(fakeFetch));
  logged = vi.spyOn(console, "error").mockImplementation(() => {});
  vi.resetModules();
  currentGET = (await import("../api/current.js")).GET;
  dashboardGET = (await import("../api/dashboard.js")).GET;
});

afterEach(() => {
  logged.mockRestore();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

const get = (path: string) => new Request(`https://lookout.test${path}`);

/** GET /current, asserting no key reaches the body or a logged error. */
async function current(path = "/current") {
  const response = await currentGET(get(path));
  const text = await response.text();
  const logText = logged.mock.calls.flat().map(String).join("\n");
  for (const key of KEYS) {
    expect(text).not.toContain(key);
    expect(logText).not.toContain(key);
  }
  return { response, body: JSON.parse(text) as Record<string, unknown>, logText };
}

describe("/current with named accounts", () => {
  it("returns the live reading for a station on the second account", async () => {
    vi.stubEnv("AMBIENT_ACCOUNTS", `matt:${MATT_KEY},kurt:${KURT_KEY}`);
    answers = { [MATT_KEY]: [device(OTHER, 111)], [KURT_KEY]: [device(MAC, 222)] };

    const { response, body } = await current();

    expect(response.status).toBe(200);
    expect(response.headers.get("cache-control")).toBe(
      "s-maxage=60, stale-while-revalidate=60, stale-if-error=300",
    );
    expect(body.last_data).toEqual({ dateutc: 222 });
    expect(body.context).toEqual(golden("raining", "context"));
    expect(asked).toEqual([MATT_KEY, KURT_KEY]);
  });

  it("asks no further account once one lists the station", async () => {
    vi.stubEnv("AMBIENT_ACCOUNTS", `matt:${MATT_KEY},kurt:${KURT_KEY}`);
    answers = { [MATT_KEY]: [device(MAC, 111)], [KURT_KEY]: [device(MAC, 222)] };

    const { body } = await current();

    expect(body.last_data).toEqual({ dateutc: 111 });
    expect(asked).toEqual([MATT_KEY]);
  });

  it.each([
    ["answers 401", 401],
    ["answers 429", 429],
    ["rejects", "reject"],
    ["returns no list", { error: "nope" }],
  ] as const)(
    "still returns a station on the second account when the first %s, naming the first",
    async (_label, first) => {
      vi.stubEnv("AMBIENT_ACCOUNTS", `matt:${MATT_KEY},kurt:${KURT_KEY}`);
      answers = { [MATT_KEY]: first as Answer, [KURT_KEY]: [device(MAC, 222)] };

      const { response, body, logText } = await current();

      expect(response.status).toBe(200);
      expect(body.last_data).toEqual({ dateutc: 222 });
      expect(logText).toContain("matt");
      expect(logText).not.toContain("kurt");
    },
  );

  it("fails the live read, naming every failed account, when no account that answered lists the station", async () => {
    vi.stubEnv("AMBIENT_ACCOUNTS", `matt:${MATT_KEY},kurt:${KURT_KEY}`);
    answers = { [MATT_KEY]: "reject", [KURT_KEY]: [device(OTHER, 222)] };

    const { response, body, logText } = await current();

    expect(response.status).toBe(200);
    expect(response.headers.get("cache-control")).toBe("s-maxage=15");
    expect(body.last_data).toBeNull();
    expect(body.context).toEqual(golden("raining", "context"));
    expect(logText).toContain("Ambient account matt");
    expect(logText).toContain("fetch failed");
  });

  it("fails the live read when every account fails, naming each", async () => {
    vi.stubEnv("AMBIENT_ACCOUNTS", `matt:${MATT_KEY},kurt:${KURT_KEY}`);
    answers = { [MATT_KEY]: 500, [KURT_KEY]: "reject" };

    const { response, body, logText } = await current();

    expect(response.status).toBe(200);
    expect(response.headers.get("cache-control")).toBe("s-maxage=15");
    expect(body.last_data).toBeNull();
    expect(logText).toContain("Ambient account matt");
    expect(logText).toContain("Ambient account kurt");
  });

  it("serves no live reading, as today, when every account answers and none lists the station", async () => {
    vi.stubEnv("AMBIENT_ACCOUNTS", `matt:${MATT_KEY},kurt:${KURT_KEY}`);
    answers = { [MATT_KEY]: [device(OTHER, 111)], [KURT_KEY]: [] };

    const { response, body } = await current();

    expect(response.status).toBe(200);
    expect(body.last_data).toBeNull();
    expect(asked).toEqual([MATT_KEY, KURT_KEY]);
    expect(logged).not.toHaveBeenCalled();
  });

  it("uses AMBIENT_ACCOUNTS in place of AMBIENT_API_KEY when both are set", async () => {
    vi.stubEnv("AMBIENT_ACCOUNTS", `kurt:${KURT_KEY}`);
    vi.stubEnv("AMBIENT_API_KEY", SINGLE_KEY);
    answers = { [KURT_KEY]: [device(MAC, 222)], [SINGLE_KEY]: [device(MAC, 999)] };

    const { body } = await current();

    expect(body.last_data).toEqual({ dateutc: 222 });
    expect(asked).toEqual([KURT_KEY]);
  });

  it("falls back to AMBIENT_API_KEY as the one account, named default", async () => {
    vi.stubEnv("AMBIENT_API_KEY", SINGLE_KEY);
    answers = { [SINGLE_KEY]: 403 };

    const { body, logText } = await current();

    expect(body.last_data).toBeNull();
    expect(asked).toEqual([SINGLE_KEY]);
    expect(logText).toContain("Ambient account default");
  });

  it("answers 500 naming both ways to give a key when neither is set", async () => {
    vi.stubEnv("AMBIENT_APPLICATION_KEY", "");

    const { response, body } = await current();

    expect(response.status).toBe(500);
    const error = body.error as string;
    expect(error).toContain("AMBIENT_ACCOUNTS");
    expect(error).toContain("AMBIENT_API_KEY");
    expect(error).toContain("AMBIENT_APPLICATION_KEY");
    expect(asked).toEqual([]);
  });

  it.each([
    ["an entry with no name", `matt:${MATT_KEY},:${KURT_KEY}`, "entry 2 has no name"],
    ["an entry with no key", `matt:${MATT_KEY},kurt:`, "entry 2 has no key"],
    ["an entry written key first", `matt:${MATT_KEY},${KURT_KEY}:`, "entry 2 has no key"],
    ["an entry that is a bare key", `matt:${MATT_KEY},${KURT_KEY}`, "entry 2 is not <name>:<key>"],
    ["an empty entry", `matt:${MATT_KEY},,kurt:${KURT_KEY}`, "entry 2 is empty"],
    ["a trailing comma", `matt:${MATT_KEY},`, "entry 2 is empty"],
    ["a repeated name", `matt:${MATT_KEY},matt:${KURT_KEY}`, "entry 2 repeats the name of entry 1"],
    [
      "a key in the name's place",
      `matt:${MATT_KEY},${REAL_KEY}:kurt`,
      "entry 2 has a name that is not",
    ],
    ["a first entry reversed", `${REAL_KEY}:${MATT_KEY}`, "entry 1 has a name that is not"],
    [
      "a name with a space",
      `matt:${MATT_KEY},kurt bird:${KURT_KEY}`,
      "entry 2 has a name that is not",
    ],
    ["a name of 33 characters", `${"x".repeat(33)}:${MATT_KEY}`, "entry 1 has a name that is not"],
    ["a name starting with punctuation", `-matt:${MATT_KEY}`, "entry 1 has a name that is not"],
  ])("answers 500 for %s, naming the entry and no key", async (_label, value, entry) => {
    vi.stubEnv("AMBIENT_ACCOUNTS", value);
    vi.stubEnv("AMBIENT_API_KEY", SINGLE_KEY);

    const { response, body, logText } = await current();

    expect(response.status).toBe(500);
    const error = body.error as string;
    expect(error).toContain("AMBIENT_ACCOUNTS");
    expect(error).toContain(entry);
    expect(logText).toContain(entry);
    expect(asked).toEqual([]);
  });

  it.each(["matt", "sisutl", "kestrel", "K2.west_1-b", "x".repeat(32)])(
    "takes %s as an account name",
    async (name) => {
      vi.stubEnv("AMBIENT_ACCOUNTS", `${name}:${KURT_KEY}`);
      answers = { [KURT_KEY]: [device(MAC, 222)] };

      const { response, body } = await current();

      expect(response.status).toBe(200);
      expect(body.last_data).toEqual({ dateutc: 222 });
    },
  );

  it.each(["", "   ", " \t "])(
    "treats AMBIENT_ACCOUNTS of %j as unset and falls back to AMBIENT_API_KEY",
    async (value) => {
      vi.stubEnv("AMBIENT_ACCOUNTS", value);
      vi.stubEnv("AMBIENT_API_KEY", SINGLE_KEY);
      answers = { [SINGLE_KEY]: [device(MAC, 333)] };

      const { response, body } = await current();

      expect(response.status).toBe(200);
      expect(body.last_data).toEqual({ dateutc: 333 });
      expect(asked).toEqual([SINGLE_KEY]);
    },
  );

  it("leaves the routes that never call Ambient alone when AMBIENT_ACCOUNTS is malformed", async () => {
    vi.stubEnv("AMBIENT_ACCOUNTS", KURT_KEY);
    const response = await dashboardGET(get("/dashboard"));
    expect(response.status).not.toBe(500);
    expect(asked).toEqual([]);
  });
});
