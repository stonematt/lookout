/**
 * The stations one site serves (`SITE_STATIONS`, #751).
 *
 * A site may name, in an env var, which stations of the station index it
 * serves and in what order: comma-separated MACs, in any case. The index is
 * filtered once, where the sources are built (`server/env.ts`), so
 * `/stations`, the default station (the filtered index's first) and every
 * `?station=` lookup agree with no handler knowing of the setting: a station
 * filtered out answers exactly as one the index does not list.
 *
 * A named MAC the index does not list is left out without error, so a site
 * can name a station before its first publish. When none of the named
 * stations is in the index, the site has no index yet, and answers as it
 * does before the refresh run's first publish. Unset or empty, the site
 * serves the whole index.
 */
import type { StationIndex } from "../src/stations.js";
import type { StationsReader } from "./storj.js";

/**
 * The MACs a `SITE_STATIONS` value names, upper case, in order, each once.
 *
 * @param value - The env var's value; undefined when unset.
 * @returns The MACs; empty when the value names none.
 */
export function siteStationMacs(value: string | undefined): string[] {
  const macs = (value ?? "")
    .split(",")
    .map((mac) => mac.trim().toUpperCase())
    .filter((mac) => mac !== "");
  return [...new Set(macs)];
}

/**
 * The station index as a site naming `macs` serves it.
 *
 * @param index - The station index, as the refresh run publishes it.
 * @param macs - The MACs the site names, upper case, in order, each once.
 * @returns The index holding only those stations, in that order; null
 *   when it lists none of them.
 */
export function siteIndex(index: StationIndex, macs: readonly string[]): StationIndex | null {
  const stations = macs.flatMap((mac) =>
    index.stations.filter((entry) => entry.mac.toUpperCase() === mac),
  );
  return stations.length ? { ...index, stations } : null;
}

/**
 * A station index reader that serves only the stations `value` names.
 *
 * @param read - Reads the whole station index.
 * @param value - The `SITE_STATIONS` value; undefined when unset.
 * @returns `read` itself when the value names no station, else a reader of
 *   the site's own index (null when the index lists none of them).
 */
export function siteStationsReader(
  read: StationsReader,
  value: string | undefined,
): StationsReader {
  const macs = siteStationMacs(value);
  if (!macs.length) return read;
  return async () => {
    const index = await read();
    return index === null ? null : siteIndex(index, macs);
  };
}
