/**
 * Read the live reading from the Ambient Weather Network.
 *
 * One call to `/devices` returns every station on an account with its
 * newest `lastData`; the station is picked by MAC address, never by position.
 * The site may name several accounts (`AMBIENT_ACCOUNTS`, read by
 * `ambientAccountsFromEnv`); the reader asks each in list order and uses the
 * first that lists the station. Output names an account, never its key.
 */
import type { LastData } from "../src/snapshot.js";
import { describeError } from "./errors.js";

/** Ambient's endpoint when `AMBIENT_ENDPOINT` is not set. */
export const DEFAULT_AMBIENT_ENDPOINT = "https://rt.ambientweather.net/v1";

/** How long one Ambient call may take, body included, before it fails. */
export const AMBIENT_TIMEOUT_MS = 5_000;

/** One Ambient account: a name for output and the API key that reads it. */
export interface AmbientAccount {
  name: string;
  apiKey: string;
}

/** The name the one account from `AMBIENT_API_KEY` goes by in output. */
export const DEFAULT_ACCOUNT_NAME = "default";

/**
 * An account name is a short label: it reaches logs, responses and the status
 * document, so a key (64 characters) must never pass for one. The Python
 * parser (`lookout/secrets_loader.py`) uses the same pattern.
 */
const ACCOUNT_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$/;
const NAME_RULE = "1-32 letters, digits, _ . or -, starting with a letter or digit";

/** What Ambient needs to answer. */
export interface AmbientConfig {
  /** Tried in order; the first that lists the station is used. */
  accounts: readonly AmbientAccount[];
  /** The one application key every account shares. */
  applicationKey: string;
  endpoint: string;
}

/** One station's live reading as Ambient reports it. */
export interface LiveReading {
  lastData: LastData;
  /** The station's name in Ambient, or null. */
  name: string | null;
}

/**
 * Read one station's live reading; null when Ambient does not list it.
 * Rejects with an `AmbientReadError` when Ambient fails.
 */
export type LiveReader = (mac: string) => Promise<LiveReading | null>;

/** Ambient did not answer with a device list. */
export class AmbientReadError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AmbientReadError";
  }
}

/** `AMBIENT_ACCOUNTS` is malformed; the message names the entry, never a key. */
export class AmbientAccountsError extends Error {
  constructor(message: string) {
    super(`AMBIENT_ACCOUNTS ${message}`);
    this.name = "AmbientAccountsError";
  }
}

/**
 * The accounts `AMBIENT_ACCOUNTS` lists, `<name>:<key>,<name>:<key>`, in order.
 *
 * An entry is named in errors by its position only: an entry written the
 * wrong way round (`<key>:`) or all key (no `:`) must never be echoed. A name
 * must be a short label (`ACCOUNT_NAME_PATTERN`), so `<key>:<name>` is refused
 * too. The rules and messages match the Python parser's.
 *
 * @param text - The variable's value.
 * @returns The accounts, in the order given.
 * @throws AmbientAccountsError for an empty entry, a missing name or key, a
 *   name that is not a short label, or a repeated name.
 */
export function parseAmbientAccounts(text: string): AmbientAccount[] {
  const accounts: AmbientAccount[] = [];
  text.split(",").forEach((raw, index) => {
    const entry = `entry ${index + 1}`;
    if (!raw.trim()) throw new AmbientAccountsError(`${entry} is empty`);
    const colon = raw.indexOf(":");
    if (colon < 0) throw new AmbientAccountsError(`${entry} is not <name>:<key>`);
    const name = raw.slice(0, colon).trim();
    const apiKey = raw.slice(colon + 1).trim();
    if (!name) throw new AmbientAccountsError(`${entry} has no name`);
    if (!apiKey) throw new AmbientAccountsError(`${entry} has no key`);
    if (!ACCOUNT_NAME_PATTERN.test(name)) {
      throw new AmbientAccountsError(`${entry} has a name that is not ${NAME_RULE}`);
    }
    const first = accounts.findIndex((account) => account.name === name);
    if (first >= 0) {
      throw new AmbientAccountsError(`${entry} repeats the name of entry ${first + 1}`);
    }
    accounts.push({ name, apiKey });
  });
  return accounts;
}

/**
 * The accounts the environment names: `AMBIENT_ACCOUNTS` when set and not
 * blank, else `AMBIENT_API_KEY` as the one account, named `default`.
 *
 * @param accountsText - `AMBIENT_ACCOUNTS`, or undefined.
 * @param apiKey - `AMBIENT_API_KEY`, or undefined.
 * @returns The accounts, in the order to try them; empty when neither is set.
 * @throws AmbientAccountsError when `AMBIENT_ACCOUNTS` is malformed.
 */
export function ambientAccountsFromEnv(
  accountsText: string | undefined,
  apiKey: string | undefined,
): AmbientAccount[] {
  if (accountsText?.trim()) return parseAmbientAccounts(accountsText);
  if (apiKey?.trim()) return [{ name: DEFAULT_ACCOUNT_NAME, apiKey: apiKey.trim() }];
  return [];
}

/** The parts of an Ambient `/devices` entry this module reads. */
interface AmbientDevice {
  macAddress?: unknown;
  info?: { name?: unknown } | null;
  lastData?: unknown;
}

/**
 * One account's device list from `/devices`.
 *
 * @param config - The application key and endpoint.
 * @param account - The account to ask.
 * @param fetchImpl - The fetch to call Ambient with.
 * @param timeoutMs - How long the call may take before it fails.
 * @param keys - Every key in play, taken out of any error text.
 * @returns The devices the account lists.
 * @throws AmbientReadError naming the account, never a key.
 */
async function listDevices(
  config: AmbientConfig,
  account: AmbientAccount,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  keys: readonly string[],
): Promise<AmbientDevice[]> {
  const where = `Ambient account ${account.name}`;
  const url = new URL(`${config.endpoint.replace(/\/+$/, "")}/devices`);
  url.searchParams.set("apiKey", account.apiKey);
  url.searchParams.set("applicationKey", config.applicationKey);
  let devices: unknown;
  try {
    const response = await fetchImpl(url, { signal: AbortSignal.timeout(timeoutMs) });
    if (!response.ok) {
      throw new AmbientReadError(`${where}: ${response.status} on /devices`);
    }
    devices = await response.json();
  } catch (error) {
    if (error instanceof AmbientReadError) throw error;
    // A network error can carry the URL, and the URL carries the keys.
    throw new AmbientReadError(`${where}: /devices fetch failed: ${describeError(error, keys)}`);
  }
  if (!Array.isArray(devices)) {
    throw new AmbientReadError(`${where}: /devices did not return a list`);
  }
  return devices as AmbientDevice[];
}

/**
 * A reader for live readings from Ambient.
 *
 * It asks each account's `/devices` in list order and uses the first device
 * whose MAC matches. An account that fails is skipped, and logged by name
 * when a later account lists the station. When no account lists it, the
 * reading is null if every account answered; if one did not, the read fails,
 * naming each failed account.
 *
 * @param config - The accounts, the application key and the endpoint.
 * @param fetchImpl - The fetch to call Ambient with.
 * @param timeoutMs - How long one call may take before it fails.
 * @returns The reader.
 */
export function ambientReader(
  config: AmbientConfig,
  fetchImpl: typeof fetch = fetch,
  timeoutMs: number = AMBIENT_TIMEOUT_MS,
): LiveReader {
  const keys = [...config.accounts.map((account) => account.apiKey), config.applicationKey];
  return async (mac) => {
    const failures: string[] = [];
    for (const account of config.accounts) {
      let devices: AmbientDevice[];
      try {
        devices = await listDevices(config, account, fetchImpl, timeoutMs, keys);
      } catch (error) {
        failures.push(describeError(error, keys));
        continue;
      }
      const device = devices.find(
        (d) => typeof d.macAddress === "string" && d.macAddress.toUpperCase() === mac,
      );
      if (!device) continue;
      for (const failure of failures) console.error("current: Ambient account skipped:", failure);
      const lastData = device.lastData as LastData | undefined;
      if (!lastData || typeof lastData.dateutc !== "number") return null;
      const name = device.info?.name;
      return { lastData, name: typeof name === "string" ? name : null };
    }
    if (failures.length) {
      throw new AmbientReadError(`${mac} not found; failed: ${failures.join("; ")}`);
    }
    return null;
  };
}
