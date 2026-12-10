/**
 * Build the read functions' sources from environment variables.
 *
 * Vercel sets these for Production and Preview (see `web/README.md`):
 * `STORJ_ACCESS_KEY_ID`, `STORJ_SECRET_ACCESS_KEY`, `STORJ_ENDPOINT_URL`,
 * `STORJ_BUCKET`, `AMBIENT_ACCOUNTS` (named accounts) or `AMBIENT_API_KEY`
 * (one account), `AMBIENT_APPLICATION_KEY`, and optionally
 * `AMBIENT_ENDPOINT`. Which stations are served, and the default one, come
 * from the station index on Storj (#272), narrowed and ordered by the
 * optional `SITE_STATIONS` (#751, `server/site-stations.ts`).
 */
import {
  AmbientAccountsError,
  DEFAULT_AMBIENT_ENDPOINT,
  ambientAccountsFromEnv,
  ambientReader,
} from "./ambient.js";
import type { ReadSources } from "./handlers.js";
import { errorResponse } from "./handlers.js";
import { siteStationsReader } from "./site-stations.js";
import { storjCurveReader, storjReader, storjStationsReader } from "./storj.js";

/** What every read function needs. */
export const REQUIRED_NAMES = [
  "STORJ_ACCESS_KEY_ID",
  "STORJ_SECRET_ACCESS_KEY",
  "STORJ_ENDPOINT_URL",
  "STORJ_BUCKET",
] as const;

/** What `/current` needs on top. */
export const LIVE_NAMES = ["AMBIENT_APPLICATION_KEY"] as const;

/** `/current` also needs one of these: named accounts, or the one key. */
export const LIVE_KEY_NAMES = ["AMBIENT_ACCOUNTS", "AMBIENT_API_KEY"] as const;

/** Environment variables, as `process.env` holds them. */
export type Env = Record<string, string | undefined>;

/** Some required environment variables are not set. */
export class MissingEnvError extends Error {
  constructor(readonly names: string[]) {
    super(`missing environment variables: ${names.join(", ")}`);
    this.name = "MissingEnvError";
  }
}

/**
 * The read sources the environment configures.
 *
 * @param env - The environment, usually `process.env`.
 * @param live - Whether `/current`'s Ambient source is needed.
 * @param fetchImpl - The fetch both sources call.
 * @returns The sources.
 * @throws MissingEnvError naming every unset variable.
 * @throws AmbientAccountsError naming a malformed `AMBIENT_ACCOUNTS` entry.
 */
export function sourcesFromEnv(
  env: Env,
  live: boolean,
  fetchImpl: typeof fetch = fetch,
): ReadSources {
  const needed: readonly string[] = live ? [...REQUIRED_NAMES, ...LIVE_NAMES] : REQUIRED_NAMES;
  const missing = needed.filter((name) => !env[name]?.trim());
  if (live && LIVE_KEY_NAMES.every((name) => !env[name]?.trim())) {
    missing.push(LIVE_KEY_NAMES.join(" or "));
  }
  if (missing.length) throw new MissingEnvError(missing);
  const value = (name: string) => env[name]!.trim();

  const storj = {
    accessKeyId: value("STORJ_ACCESS_KEY_ID"),
    secretAccessKey: value("STORJ_SECRET_ACCESS_KEY"),
    endpointUrl: value("STORJ_ENDPOINT_URL"),
    bucket: value("STORJ_BUCKET"),
  };
  const sources: ReadSources = {
    readStations: siteStationsReader(storjStationsReader(storj, fetchImpl), env.SITE_STATIONS),
    readSnapshot: storjReader(storj, fetchImpl),
    readCurve: storjCurveReader(storj, fetchImpl),
  };
  if (live) {
    sources.readLive = ambientReader(
      {
        accounts: ambientAccountsFromEnv(env.AMBIENT_ACCOUNTS, env.AMBIENT_API_KEY),
        applicationKey: value("AMBIENT_APPLICATION_KEY"),
        endpoint: env.AMBIENT_ENDPOINT?.trim() || DEFAULT_AMBIENT_ENDPOINT,
      },
      fetchImpl,
    );
  }
  return sources;
}

/**
 * Run a handler with sources from the environment, answering 500 (naming
 * the unset variables, or the malformed `AMBIENT_ACCOUNTS` entry, never
 * their values) when the environment is short.
 *
 * @param request - The incoming request.
 * @param env - The environment.
 * @param live - Whether the handler needs Ambient.
 * @param handler - The handler to run.
 * @returns The handler's response, or the 500.
 */
export function serveFromEnv(
  request: Request,
  env: Env,
  live: boolean,
  handler: (request: Request, sources: ReadSources) => Promise<Response>,
): Promise<Response> {
  let sources: ReadSources;
  try {
    // The default `fetch` is read per request, so a test's stub is the one used.
    sources = sourcesFromEnv(env, live);
  } catch (error) {
    if (error instanceof MissingEnvError || error instanceof AmbientAccountsError) {
      console.error(error.message);
      return Promise.resolve(errorResponse(500, error.message));
    }
    throw error;
  }
  return handler(request, sources);
}
