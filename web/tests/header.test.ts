// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from "vitest";

import { figuresLag, figuresTime, mountHeader } from "../src/header.js";
import type { CurrentReading } from "../src/snapshot.js";
import { SCHEMA_VERSION, parseCurrent, parseDashboard } from "../src/snapshot.js";
import { FIXTURE_MAC, SALMON_MAC, golden, oneStation, twoStations } from "./golden.js";

const MIN = 60_000;
const HOUR = 60 * MIN;
const raining = parseDashboard(golden("raining", "dashboard"));
const dry = parseDashboard(golden("dry", "dashboard"));
const seasoned = parseDashboard(golden("seasoned", "dashboard"));
const RAINING_OBSERVED = 1767918300000; // Jan 8, 4:25 pm Pacific

let host: HTMLElement;
let clock: number;

beforeEach(() => {
  document.body.innerHTML = "<div id=host></div>";
  host = document.getElementById("host")!;
  clock = RAINING_OBSERVED + 3 * MIN;
});

const text = (selector: string) => host.querySelector(selector)?.textContent?.trim();
const stale = (selector = ".masthead-reading") =>
  host.querySelector(selector)?.getAttribute("data-stale");
const figuresShown = () => !host.querySelector<HTMLElement>(".masthead-figures")?.hidden;

/** A `/current` body whose live reading was taken at `observedAtMs`. */
function live(
  observedAtMs: number | null,
  station: CurrentReading["station"] = raining.station,
): CurrentReading {
  return parseCurrent({
    schema_version: SCHEMA_VERSION,
    kind: "current",
    station,
    observed_at_ms: observedAtMs,
    built_at_ms: null,
    last_data: observedAtMs === null ? null : { dateutc: observedAtMs },
    context: null,
  });
}

describe("the header", () => {
  it("shows the station, the reading time and a fresh data age", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);

    expect(text("h1")).toBe("Fixture Station");
    expect(text(".masthead-reading time")).toBe("Jan 8, 4:25 pm");
    expect(host.querySelector("time")?.getAttribute("datetime")).toBe("2026-01-09T00:25:00.000Z");
    expect(text(".masthead-reading .masthead-age")).toBe("3 m ago");
    expect(stale()).toBe("false");
  });

  it("turns stale at 15 minutes as the clock runs, with no new data", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);

    clock = RAINING_OBSERVED + 15 * MIN - 1;
    header.tick();
    expect(stale()).toBe("false");

    clock = RAINING_OBSERVED + 16 * MIN;
    header.tick();
    expect(stale()).toBe("true");
    expect(text(".masthead-reading .masthead-age")).toBe("Stale: 16 m old");
  });

  it("counts from the newest observation, not the snapshot build", () => {
    // The dry golden was built long ago: the age keeps counting from it.
    clock = Date.UTC(2026, 9, 30);
    const header = mountHeader(host, () => clock);
    header.showSnapshot(dry);
    expect(stale()).toBe("true");
    expect(text(".masthead-reading .masthead-age")).toMatch(/^Stale: \d+ d \d+ h old$/);
  });

  it("never moves back to an older observation", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    header.showCurrent(live(RAINING_OBSERVED - 60 * MIN));
    expect(text(".masthead-reading .masthead-age")).toBe("3 m ago");
    expect(text("h1")).toBe("Fixture Station");
  });

  it("moves forward to a newer live observation", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    header.showCurrent(live(RAINING_OBSERVED + 2 * MIN));
    expect(text(".masthead-reading .masthead-age")).toBe("1 m ago");
  });

  it("keeps a known station name when a later reading has none", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    header.showCurrent(live(RAINING_OBSERVED, { mac: raining.station.mac, name: null }));
    expect(text("h1")).toBe("Fixture Station");
  });

  it("names an unnamed station Lookout", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot({
      ...raining,
      station: { ...raining.station, name: null },
      observed_at_ms: null,
    });
    expect(text("h1")).toBe("Lookout");
    expect(text(".masthead-reading .masthead-age")).toBe("No reading yet");
    expect(stale()).toBe("true");
    expect(figuresShown()).toBe(false);
  });

  it("says when the snapshot could not be loaded, and offers a retry", () => {
    const header = mountHeader(host, () => clock);
    let retried = 0;
    header.fail(() => retried++);
    expect(text(".masthead-reading")).toContain("could not be loaded");
    expect(text(".masthead-reading .masthead-age")).toBe("");
    expect(figuresShown()).toBe(false);
    const retry = host.querySelector<HTMLButtonElement>(".masthead-retry")!;
    expect(retry.textContent).toBe("Try again");
    retry.click();
    expect(retried).toBe(1);
  });

  it("keeps the failure when only /current answers", () => {
    const header = mountHeader(host, () => clock);
    header.fail(() => undefined);
    header.showCurrent(live(clock - MIN));
    expect(text(".masthead-reading")).toContain("could not be loaded");
    expect(host.querySelector(".masthead-retry")).not.toBeNull();
    expect(text(".masthead-reading .masthead-age")).toBe("");

    // The retry brings the snapshot; the live reading it kept is not lost.
    header.showSnapshot(raining);
    expect(text(".masthead-reading .masthead-age")).toBe("1 m ago");
  });

  it("drops the failure once a reading arrives", () => {
    const header = mountHeader(host, () => clock);
    header.fail(() => undefined);
    header.showSnapshot(raining);
    expect(host.querySelector(".masthead-retry")).toBeNull();
    expect(text(".masthead-reading .masthead-age")).toBe("3 m ago");
  });
});

describe("the figures' own age", () => {
  it("stays out of the way when the snapshot and the live reading are both fresh", () => {
    clock = RAINING_OBSERVED + 4 * MIN;
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    header.showCurrent(live(RAINING_OBSERVED + 3 * MIN));

    expect(text(".masthead-reading .masthead-age")).toBe("1 m ago");
    expect(stale()).toBe("false");
    expect(figuresShown()).toBe(false);
  });

  it("names a 6-hour-old snapshot under a fresh live reading", () => {
    clock = RAINING_OBSERVED + 6 * HOUR;
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    header.showCurrent(live(clock - 2 * MIN));

    // The live reading is fresh, and says so.
    expect(text(".masthead-reading .masthead-age")).toBe("2 m ago");
    expect(stale()).toBe("false");
    // The page's figures do not borrow its freshness.
    expect(figuresShown()).toBe(true);
    expect(text(".masthead-figures time")).toBe("Jan 8, 4:25 pm");
    expect(text(".masthead-figures")).toMatch(/^Numbers below from Jan 8, 4:25 pm/);
    // Two lines: the reading line names its source, so neither time is mistaken.
    expect(text(".masthead-reading .masthead-when")).toMatch(/^Station last reported /);
    expect(text(".masthead-figures .masthead-age")).toBe("Stale: 6 h old");
    expect(stale(".masthead-figures")).toBe("true");
  });

  it("keeps counting an old snapshot when /current fails", () => {
    clock = RAINING_OBSERVED + 6 * HOUR;
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    // No showCurrent: /current could not be read.

    // One age, the snapshot's own, stale on its own clock.
    expect(text(".masthead-reading .masthead-when")).toBe("Reading Jan 8, 4:25 pm");
    expect(text(".masthead-reading .masthead-age")).toBe("Stale: 6 h old");
    expect(stale()).toBe("true");
    expect(figuresShown()).toBe(false);
  });

  it("appears once the figures go stale while the live reading stays fresh", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    expect(figuresShown()).toBe(false);

    // The page stays open; /current keeps arriving, the snapshot does not.
    clock = RAINING_OBSERVED + 16 * MIN;
    header.showCurrent(live(clock - 1 * MIN));
    expect(stale()).toBe("false");
    expect(figuresShown()).toBe(true);
    expect(text(".masthead-figures .masthead-age")).toBe("Stale: 16 m old");

    clock = RAINING_OBSERVED + 31 * MIN;
    header.tick();
    expect(text(".masthead-figures .masthead-age")).toBe("Stale: 31 m old");
  });

  it("stays hidden while both are stale and close together", () => {
    clock = RAINING_OBSERVED + 40 * MIN;
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    header.showCurrent(live(RAINING_OBSERVED + 10 * MIN));
    expect(stale()).toBe("true");
    expect(figuresShown()).toBe(false);
  });

  it("shows when both are stale but far apart", () => {
    clock = RAINING_OBSERVED + 6 * HOUR;
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    header.showCurrent(live(clock - HOUR));
    expect(text(".masthead-reading .masthead-age")).toBe("Stale: 1 h old");
    expect(figuresShown()).toBe(true);
    expect(text(".masthead-figures .masthead-age")).toBe("Stale: 6 h old");
  });

  it("turns stale at the snapshot's own limit, and forgets it with the station", () => {
    clock = RAINING_OBSERVED + 6 * MIN;
    const header = mountHeader(host, () => clock);
    header.showSnapshot({ ...raining, stale_after_minutes: 5 });
    expect(stale()).toBe("true");

    header.reset();
    header.showCurrent(live(RAINING_OBSERVED));
    expect(stale()).toBe("false");
  });

  it("decides the figures' line from the two times alone", () => {
    const now = RAINING_OBSERVED + HOUR;
    expect(figuresLag(now - MIN, now - 10 * MIN, now, 15 * MIN)).toBe(false); // both fresh
    expect(figuresLag(now - MIN, now - 16 * MIN, now, 15 * MIN)).toBe(true); // figures stale
    expect(figuresLag(now - 20 * MIN, now - 30 * MIN, now, 15 * MIN)).toBe(false); // close
    expect(figuresLag(now - 20 * MIN, now - 40 * MIN, now, 15 * MIN)).toBe(true); // far apart
    expect(figuresLag(null, now - HOUR, now, 15 * MIN)).toBe(false);
    expect(figuresLag(now, null, now, 15 * MIN)).toBe(false);
  });

  it("dates the figures by the snapshot's observation, else its build", () => {
    expect(figuresTime(raining)).toBe(RAINING_OBSERVED);
    expect(figuresTime({ ...raining, observed_at_ms: null })).toBe(raining.built_at_ms);
  });
});

const select = () => host.querySelector<HTMLSelectElement>("select.station-select");

describe("the station selector", () => {
  it("lists the station index by name, in order, the default station selected", () => {
    const header = mountHeader(host, () => clock);
    header.showStations(twoStations(), null, () => undefined);

    const options = [...select()!.options];
    expect(options.map((o) => o.textContent)).toEqual(["Fixture Station", "Salmon Run"]);
    expect(options.map((o) => o.value)).toEqual([FIXTURE_MAC, SALMON_MAC]);
    expect(select()!.value).toBe(FIXTURE_MAC);
    expect(select()!.getAttribute("aria-label")).toBe("Station");
    // The selector is the page's heading: the name is said once.
    expect(host.querySelector("h1 select")).toBe(select());
  });

  it("selects the station the page was opened on, in any case", () => {
    const header = mountHeader(host, () => clock);
    header.showStations(twoStations(), SALMON_MAC.toLowerCase(), () => undefined);
    expect(select()!.value).toBe(SALMON_MAC);
  });

  it("selects nothing for a station the index does not list", () => {
    const header = mountHeader(host, () => clock);
    header.showStations(twoStations(), "AA:BB:CC:DD:EE:FF", () => undefined);
    expect(select()!.selectedIndex).toBe(-1);
  });

  it("calls back with the MAC a visitor chooses", () => {
    const header = mountHeader(host, () => clock);
    const chosen = vi.fn();
    header.showStations(twoStations(), null, chosen);

    select()!.value = SALMON_MAC;
    select()!.dispatchEvent(new Event("change"));
    expect(chosen).toHaveBeenCalledWith(SALMON_MAC);
  });

  it("is not drawn for a one-station index, which leaves the name as it was", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    header.showStations(oneStation(), null, () => undefined);
    expect(select()).toBeNull();
    expect(text("h1")).toBe("Fixture Station");
  });

  it("keeps an open choice when the same index is shown again", () => {
    const header = mountHeader(host, () => clock);
    header.showStations(twoStations(), null, () => undefined);
    const drawn = select();
    header.showStations(twoStations(), null, () => undefined);
    expect(select()).toBe(drawn);
  });
});

describe("the details strip", () => {
  it("shows the name, the newest reading and the archive start, in the station's zone", () => {
    const header = mountHeader(host, () => clock);
    header.showStations(twoStations(), null, () => undefined);
    header.showSnapshot(raining);

    expect(select()!.selectedOptions[0]!.textContent).toBe("Fixture Station");
    expect(text(".masthead-reading .masthead-when")).toBe("Reading Jan 8, 4:25 pm");
    // archive_start_ms 1651683600000 is May 4, 2022, 10:00 am Pacific.
    expect(text(".masthead-archive")).toBe("Archive from May 4, 2022");
    expect(host.querySelector(".masthead-archive time")?.getAttribute("datetime")).toBe(
      "2022-05-04",
    );
  });

  it("shows for a one-station index too", () => {
    const header = mountHeader(host, () => clock);
    header.showStations(oneStation(), null, () => undefined);
    header.showSnapshot(raining);
    expect(text("h1")).toBe("Fixture Station");
    expect(text(".masthead-archive")).toBe("Archive from May 4, 2022");
  });

  it("leaves out an archive start that is not known yet", () => {
    const header = mountHeader(host, () => clock);
    header.showStations(twoStations(), null, () => undefined);
    header.showStations(twoStations(), SALMON_MAC, () => undefined);
    expect(host.querySelector<HTMLElement>(".masthead-archive")!.hidden).toBe(true);
  });

  it("tells an unnamed station apart by the end of its MAC", () => {
    const index = twoStations();
    index.stations[1] = { ...index.stations[1]!, name: null };
    const header = mountHeader(host, () => clock);
    header.showStations(index, null, () => undefined);
    expect(select()!.options[1]!.textContent).toBe("Unnamed station …44:66");
  });

  it("starts over for a newly chosen station, keeping nothing of the last one's reading", () => {
    const header = mountHeader(host, () => clock);
    header.showStations(twoStations(), null, () => undefined);
    header.showSnapshot(raining);
    header.showCurrent(live(RAINING_OBSERVED + 2 * MIN));

    header.reset();
    header.showStations(twoStations(), SALMON_MAC, () => undefined);
    expect(text(".masthead-reading")).toBe("Loading the newest reading");
    expect(figuresShown()).toBe(false);

    // The new station's older reading is shown, not the last station's newer one.
    const salmon = { mac: SALMON_MAC, name: "Salmon Run" };
    header.showCurrent(live(RAINING_OBSERVED - 60 * MIN, salmon));
    expect(text(".masthead-reading .masthead-age")).toBe("Stale: 1 h 3 m old");
  });
});

describe("the battery line", () => {
  const lines = () =>
    [...host.querySelectorAll(".masthead-battery")].map((el) => el.textContent?.trim());

  it("names each low battery under the freshness line", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(seasoned);

    expect(lines()).toEqual(["Sensor 1 battery low"]);
    const ages = host.querySelector(".masthead-ages")!;
    expect(ages.lastElementChild?.className).toBe("masthead-batteries");
  });

  it("is absent when every flag is OK", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(raining);
    expect(lines()).toEqual([]);
    header.showSnapshot(dry);
    expect(lines()).toEqual([]);
  });

  it("clears when the next snapshot has no low flag, and on reset", () => {
    const header = mountHeader(host, () => clock);
    header.showSnapshot(seasoned);
    header.showSnapshot(raining);
    expect(lines()).toEqual([]);
    header.showSnapshot(seasoned);
    header.reset();
    expect(lines()).toEqual([]);
  });

  it("draws one line per low sensor, in the snapshot's order", () => {
    const doc = golden("seasoned", "dashboard") as { battery_flags: { low: boolean }[] };
    for (const flag of doc.battery_flags) flag.low = true;
    const header = mountHeader(host, () => clock);
    header.showSnapshot(parseDashboard(doc));
    expect(lines()).toEqual([
      "Outdoor sensor battery low",
      "Console battery low",
      "Sensor 1 battery low",
      "Rain gauge battery low",
    ]);
  });

  it("escapes a sensor name", () => {
    const doc = golden("seasoned", "dashboard") as { battery_flags: { name: string }[] };
    doc.battery_flags[2]!.name = "<b>x</b>";
    const header = mountHeader(host, () => clock);
    header.showSnapshot(parseDashboard(doc));
    expect(host.querySelector(".masthead-battery b")).toBeNull();
  });

  it("shows no line, and does not throw, for a snapshot without battery_flags", () => {
    const doc = golden("seasoned", "dashboard") as Record<string, unknown>;
    delete doc.battery_flags;
    const header = mountHeader(host, () => clock);
    expect(() => header.showSnapshot(parseDashboard(doc))).not.toThrow();
    expect(lines()).toEqual([]);
  });

  it("rejects a malformed battery_flags", () => {
    const doc = golden("seasoned", "dashboard") as Record<string, unknown>;
    doc.battery_flags = [{ key: "batt1", name: 3, low: true }];
    expect(() => parseDashboard(doc)).toThrow();
  });
});
