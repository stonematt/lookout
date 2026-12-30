import { describe, expect, it } from "vitest";

import { devResponse } from "../server/dev-fixtures.js";
import { golden } from "./golden.js";

const NOW = Date.UTC(2026, 9, 30, 12, 0);
const MIN = 60_000;

describe("the lane server's read functions", () => {
  it("serves the dry golden by default, as recorded", async () => {
    const response = await devResponse("/dashboard", {}, NOW);
    expect(response!.status).toBe(200);
    expect(await response!.json()).toEqual(golden("dry", "dashboard"));
  });

  it("serves another golden by name", async () => {
    const response = await devResponse("/dashboard?fixture=raining", {}, NOW);
    expect(await response!.json()).toEqual(golden("raining", "dashboard"));
  });

  it("serves the client API's paths as the site's own", async () => {
    for (const path of ["/dashboard", "/stations"]) {
      const site = await devResponse(`${path}?fixture=raining`, {}, NOW);
      const v1 = await devResponse(`/api/v1${path}?fixture=raining`, {}, NOW);
      expect(v1!.status).toBe(200);
      expect(await v1!.json()).toEqual(await site!.json());
    }
  });

  it("edits the dashboard for a variant no golden holds, and refuses an unknown one", async () => {
    type Doc = { current: Record<string, unknown>; feature: Record<string, unknown> };
    const calm = await devResponse("/dashboard?variant=calm", {}, NOW);
    expect(((await calm!.json()) as Doc).current).toMatchObject({
      wind_dir_deg: null,
      wind_speed_mph: 0.6,
    });
    const held = await devResponse("/dashboard?fixture=seasoned&variant=held-below", {}, NOW);
    expect(((await held!.json()) as Doc).feature).toMatchObject({
      outside_usual: false,
      direction: "below",
    });
    expect((await devResponse("/dashboard?variant=nope", {}, NOW))!.status).toBe(400);
  });

  it("takes the default golden from the environment", async () => {
    const response = await devResponse("/dashboard", { LOOKOUT_FIXTURE: "raining" }, NOW);
    expect(await response!.json()).toEqual(golden("raining", "dashboard"));
  });

  it("shifts every time so the newest observation is `age` minutes old", async () => {
    const recorded = golden("raining", "dashboard") as Record<string, number>;
    const response = await devResponse("/dashboard?fixture=raining&age=3", {}, NOW);
    const body = (await response!.json()) as Record<string, number> & {
      current: { last_rain_ms: number };
    };
    const delta = NOW - 3 * MIN - recorded.observed_at_ms!;
    expect(body.observed_at_ms).toBe(NOW - 3 * MIN);
    expect(body.built_at_ms).toBe(recorded.built_at_ms! + delta);
    expect(body.archive_newest_ms).toBe(recorded.archive_newest_ms! + delta);
    expect(body.current.last_rain_ms).toBe(recorded.observed_at_ms! + delta);
  });

  it("shifts every ISO day with the times, so day labels agree with them", async () => {
    type Doc = {
      gaps: {
        windows: { key: string; first_day: string; last_day: string }[];
        months: { key: string }[];
      };
      rain_tab: { recent: { first_day: string; wettest_hour: { day: string } | null } };
    };
    const recorded = golden("raining", "dashboard") as unknown as Doc;
    const response = await devResponse("/dashboard?fixture=raining&age=3", {}, NOW);
    const body = (await response!.json()) as Doc;
    const window = (doc: Doc, key: string) => doc.gaps.windows.find((w) => w.key === key)!;

    // NOW - 3 m is Oct 30, 4:57 am Pacific: today is Oct 30, 2026.
    expect(window(body, "today").first_day).toBe("2026-10-30");
    expect(window(body, "7d")).toMatchObject({ first_day: "2026-10-24", last_day: "2026-10-30" });
    // Recorded on Jan 8, 2026: 295 days earlier.
    expect(window(recorded, "today").first_day).toBe("2026-01-08");
    expect(recorded.rain_tab.recent.first_day).toBe("2025-10-11");
    expect(body.rain_tab.recent.first_day).toBe("2026-08-02");
    // A day named in a key, or a span of days, moves with it.
    const dayKeys = (doc: Doc) =>
      JSON.stringify(doc).match(/"key":"\d{4}-\d{2}-\d{2}(\.\.\d{4}-\d{2}-\d{2})?"/g) ?? [];
    expect(dayKeys(recorded)).toContain('"key":"2026-01-08"');
    expect(dayKeys(body)).toContain('"key":"2026-10-30"');
    expect(dayKeys(body)).not.toContain('"key":"2026-01-08"');
  });

  it("shifts the record depth's unlock days with the rest (#470)", async () => {
    type Depth = {
      record_depth: {
        comparisons: { key: string; unlocks_on: string | null }[];
        next_unlock: { key: string; date: string };
      };
    };
    const recorded = golden("raining", "dashboard") as unknown as Depth;
    const response = await devResponse("/dashboard?fixture=raining&age=3", {}, NOW);
    const body = (await response!.json()) as Depth;

    // Recorded Jan 10, 2026; 295 days later with the shift.
    expect(recorded.record_depth.next_unlock).toEqual({ key: "7d", date: "2026-01-10" });
    expect(body.record_depth.next_unlock).toEqual({ key: "7d", date: "2026-11-01" });
    const week = body.record_depth.comparisons.find((c) => c.key === "7d")!;
    expect(week.unlocks_on).toBe("2026-11-01");
  });

  it("serves /current from the context golden, with no live reading", async () => {
    const response = await devResponse("/current?fixture=raining", {}, NOW);
    const body = (await response!.json()) as Record<string, unknown>;
    expect(body.kind).toBe("current");
    expect(body.last_data).toBeNull();
    expect(body.context).toEqual(golden("raining", "context"));
  });

  it("serves /status from the status golden, shifted with the snapshot", async () => {
    const recorded = golden("raining", "status") as Record<string, number>;
    const dashboard = golden("raining", "dashboard") as { observed_at_ms: number };
    const response = await devResponse("/status?fixture=raining&age=3", {}, NOW);
    expect(response!.status).toBe(200);
    const body = (await response!.json()) as Record<string, unknown>;
    const delta = NOW - 3 * MIN - dashboard.observed_at_ms;
    expect(body.kind).toBe("status");
    expect(body.outcome).toBe("ok");
    expect(body.built_at_ms).toBe(recorded.built_at_ms! + delta);
    expect(body.ended_at_ms).toBe(recorded.ended_at_ms! + delta);
  });

  it("refuses an unknown golden", async () => {
    const response = await devResponse("/dashboard?fixture=nope", {}, NOW);
    expect(response!.status).toBe(400);
  });

  it("keeps its own parameters on a redirect the read function answers", async () => {
    const mac = (golden("raining", "dashboard") as { station: { mac: string } }).station.mac;
    const response = await devResponse(
      `/current?fixture=raining&age=3&station=%20${encodeURIComponent(mac)}`,
      {},
      NOW,
    );
    expect(response!.status).toBe(308);
    expect(response!.headers.get("location")).toBe(
      `current?station=${encodeURIComponent(mac)}&fixture=raining&age=3`,
    );
  });

  it("serves /stations from the golden station index, shifted with the snapshot", async () => {
    const dashboard = (await (await devResponse("/dashboard?age=3", {}, NOW))!.json()) as {
      observed_at_ms: number;
    };
    const response = await devResponse("/stations?age=3", {}, NOW);
    expect(response!.status).toBe(200);
    const index = (await response!.json()) as {
      stations: { mac: string; name: string; newest_reading_ms: number | null }[];
    };
    expect(index.stations.map((s) => s.name)).toEqual(["Fixture Station", "Salmon Run"]);
    expect(index.stations[0]!.newest_reading_ms).toBe(dashboard.observed_at_ms);
  });

  it("answers 404 for Salmon Run, in the golden index with no golden snapshot", async () => {
    const response = await devResponse(
      `/dashboard?station=${encodeURIComponent("00:11:22:33:44:66")}`,
      {},
      NOW,
    );
    expect(response!.status).toBe(404);
  });

  it("leaves every other path to Vite", async () => {
    expect(await devResponse("/src/main.ts", {}, NOW)).toBeNull();
  });
});
