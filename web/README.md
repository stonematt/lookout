# Lookout web

The static site and its read functions, deployed on Vercel. The VPS
cron builds the snapshot in Python and publishes it on Storj; this side only
reads it (ADR-0003, `docs/adr/0003-vps-cron-precomputes-vercel-only-reads.md`).
Vite and TypeScript with no UI framework. Plotly.js is installed for the tab
charts. The design system is `DESIGN.md` at the repo root.

## Layout

`web/` is the Vercel project root.

| Path                                   | What it is                                                                                                                    |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `index.html`, `src/main.ts`            | The page: header plus tab shell, fed by `/dashboard`, then `/current`, and `/stations`; choosing a station writes `?station=` |
| `debug.html`, `src/debug.ts`           | The debug page: the raw `/current` answer for `?station=`, as tiles plus the body as received, with the station selector      |
| `privacy.html`                         | The privacy policy, served at `/privacy`: static HTML and CSS (`src/styles/privacy.css`), no script                           |
| `src/snapshot.ts`                      | The snapshot contract types and `parseDashboard` / `parseContext` / `parseCurrent`, shared by the browser and the functions   |
| `src/stations.ts`                      | The station index contract: `parseStationIndex`, `findStation`, `shownStation` (the default station when none is named)       |
| `src/load.ts`                          | `fetchDashboard` / `fetchCurrent` / `fetchStations` from the browser                                                          |
| `src/header.ts`                        | `mountHeader`: station name (the station selector with two or more stations), reading time, data age, archive start           |
| `src/tabs.ts`                          | `mountTabs`: the four sticky tabs, roving tabindex, URL hash                                                                  |
| `src/format.ts`                        | The One Format Rule: `formatStamp`, `formatDuration`, `dataAge`                                                               |
| `src/theme.ts`                         | The `?theme=light\|dark` override (the default follows the OS)                                                                |
| `src/styles/tokens.css`                | DESIGN.md tokens, light plus dark                                                                                             |
| `src/styles/base.css`                  | Base type, page column, header, tabs                                                                                          |
| `api/*.ts`                             | The Vercel functions; `vercel.json` rewrites `/dashboard`, `/current`, `/event`, `/status` and `/stations` to them            |
| `server/handlers.ts`                   | `handleDashboard` / `handleCurrent` / `handleStatus`, with no Vercel or env in them                                           |
| `server/storj.ts`, `server/ambient.ts` | The Storj (SigV4 via `aws4fetch`) and Ambient readers                                                                         |
| `server/env.ts`                        | Builds the readers from `process.env` and answers 500 naming unset variables                                                  |
| `server/site-stations.ts`              | `SITE_STATIONS`: narrows and orders the station index the read functions serve                                                |
| `server/release.ts`                    | `/api/v1/version` (`api/v1/version.ts`); the `VERSION` and SHA baked into the page (`src/release.ts`) and debug.html          |
| `api/v1/*.ts`                          | The client API for installed apps (ADR-0012), at its own paths with no rewrite                                                |
| `server/dev-fixtures.ts`               | The lane server's read functions, served from the goldens                                                                     |
| `server/clean-paths.ts`                | The lane and preview servers' copy of the `vercel.json` rewrites to built pages (`/privacy`)                                  |
| `tests/`                               | Vitest. `tests/golden.ts` loads `tests/golden/snapshots/` from the repo root, in place                                        |
| `scripts/layout-check.mjs`             | Layout facts on every tab: sideways scroll, chart width, touching stat values (`npm run layout-check`)                        |
| `scripts/shots.mjs`                    | Headless screenshots at 390px and 1280px, light and dark                                                                      |

## Commands

```bash
cd web
npm ci                 # install from the lockfile
npm run dev -- --port 5177   # the lane server (below)
npm run typecheck      # tsc --noEmit
npm run build          # typecheck, then vite build into dist/
npm test               # vitest run
npm run shots -- http://localhost:5177 <out-dir> "" "fixture=raining&age=3"
```

The web gate is `npm run build && npm test`. `build` runs the typecheck.
`npm run shots` needs the browser once: `npx playwright install chromium`.

`npm run layout-check` builds with `VITE_LANE_SERVER=1`, serves the build itself
and visits every tab at 320, 390, 760 and 1440px, light and dark, on the `dry`
and `raining` goldens and a `live` case (the raining golden with every Rain and
Solar window valid and holding wide, 5-digit values, as live data does). It
exits 1, naming the view, on page sideways scroll, a chart narrower than the
box that holds it, or stat values whose text boxes touch. It takes about a
minute and is a CI step. `-- --prove` adds the pre-fix Solar window CSS (#395)
to the `live` case and passes only if the check then fails there (a failure in
any other case still fails the run). Given a base URL, `node scripts/layout-check.mjs
http://localhost:5177` checks that running server (a `VITE_LANE_SERVER=1`
build under `vite preview`, or the lane server) and skips the build and preview.

## The lane server

```bash
cd web && npm run dev -- --port <port>
```

This serves this worktree's `web/` on that port. `/dashboard`, `/current` and
`/event` come from the golden snapshot documents in `tests/golden/snapshots/`,
and `/status` from `tests/golden/status/`, run through the real handlers. `/api/v1/dashboard` and `/api/v1/stations` come from the same goldens. `/api/v1/version` answers the checkout's `VERSION` with the SHA `local`. It needs no secrets and makes no network calls.
Stop it with Ctrl-C, or `kill` its PID.

- `?fixture=dry|raining|seasoned` on the page picks the golden (`seasoned` has
  two earlier years around its date). The default is `dry`,
  or whatever `LOOKOUT_FIXTURE` names.
- `?age=<minutes>` shifts every `_ms` time so that the newest observation is
  that many minutes old (or set `LOOKOUT_AGE_MIN`). Without it the goldens are
  served as recorded, which means long stale. Only the `_ms` times move.
  Decided values such as month labels and window texts (the Rain by month
  grid, the "so far" sentences) keep the date the golden was built, so a
  shifted date can sit beside another month's label. A real snapshot boxes
  the reading's own month.
- `?variant=calm|held-above|held-below` edits the served dashboard to show a
  state no golden holds: a light wind with a null direction (`calm`), or a
  held temperature reading back inside its usual range, named by side. Python
  decides these in real snapshots; the variants are only to look at.
- `?theme=light|dark` forces a theme.
- `/current` has `last_data: null` here, because Ambient is never called in
  dev.

Example: `http://localhost:5177/?fixture=raining&age=3#rain`.

Vercel deploys only `main`, `dev` and `uat/**` branches. `git.deploymentEnabled` in `vercel.json` is an allowlist: a catch-all `"**": false`, and true for those three. Vercel deploys a branch when at least one matching rule is true, so every other branch creates no deployment. `ignoreCommand` runs `scripts/vercel-ignore.sh`, which repeats the allowlist as a backstop. A release's UAT preview is a `uat/<slug>` branch pushed from its goal branch tip; `.claude/swarm-profile.md` has the flow.

## Security headers

`vercel.json` sets `Content-Security-Policy`, `X-Content-Type-Options`,
`Referrer-Policy` and `X-Frame-Options` on every path. Scripts, fetches,
fonts and images come from this origin only; styles also allow
`'unsafe-inline'`, because Plotly injects a `<style>` element and sets style
attributes, as does the temperature chart's gradient. Neither `vite` nor
`vite preview` applies `vercel.json`, so check the page against the policy
with the built site:

```
VITE_LANE_SERVER=1 npm run build && npx vite preview --port 5177 --strictPort
node scripts/csp-check.mjs http://localhost:5177 [screenshot-dir]
```

It opens every tab at 390px and 1280px in both themes over both goldens,
draws a live and a completed Rain Event's charts, and fails on any CSP
violation. `LOOKOUT_NO_HEADERS=1` runs it without the headers, for baseline
screenshots. `vite preview` serves the goldens the same way the dev server
does. The build needs `VITE_LANE_SERVER=1`: without it the page, as
deployed, does not send `fixture` or `age`, which the deployed functions reject.

## Read functions

The CDN keys its cache on the whole URL, so each read function reads Storj or
Ambient only at one URL per request: the bare path, plus its own parameters
in one spelling (`/event`'s `?start=<ms>`, then `station`). Before any read,
an unknown or repeated query parameter answers 400 (uncached), and another
spelling of the same request answers 308 to the one URL. `fixture` and `age`
are the lane server's only: the deployed functions refuse them.

`/dashboard`, `/current`, `/event` and `/status` serve one station (#272): the
one `?station=<MAC>` names, if the station index lists it, or the default
station (the index's first) without it. The one spelling of `station` is the
MAC in upper case, URL-encoded (`?station=98%3ACD%3AAC%3A22%3A0D%3AE5`); any
other spelling is a 308 to it. A malformed MAC is a 400 and a MAC the index
does not list a 404, both uncached; a station in the index with no snapshot
yet is a 404 cached `s-maxage=15`, so the next 5-minute refresh run fills it.
The default station named outright is served at its own URL, not redirected
to the bare path. Each function instance reads the station index at most
once a minute and keeps the last good copy through a failed read; before any
good read, a station read answers 502 (`s-maxage=15`), and before the
refresh run has published an index, 404 (`s-maxage=15`).

- `GET /dashboard`: the station's `snapshot/<MAC>.dashboard.json`, as Storj
  holds it, with `Cache-Control: s-maxage=300, stale-while-revalidate=300,
stale-if-error=300`. It answers 404 when the station has no snapshot, 502
  when Storj fails or the document breaks the contract (both `s-maxage=15`),
  and 500 when an env var is unset.
- `GET /current`: `{schema_version, kind: "current", station, observed_at_ms,
built_at_ms, last_data, context}`. `last_data` is Ambient's live `lastData`,
  and `context` is `snapshot/<MAC>.context.json`. Either can be null when its
  source fails; it answers 502 only when both fail. `observed_at_ms` is the
  newer of the live `dateutc` and the context's observation. When both halves are
  read, it is cached with `s-maxage=60, stale-while-revalidate=60,
stale-if-error=300` so that Ambient is called at most about once a minute
  per region. A partial body (an Ambient 429 included) and the 502 are cached
  with `s-maxage=15`, so that a rate-limit episode does not feed itself with
  a call per visitor, and a blip is not served on for long.

- `GET /stations`: the station index, `snapshot/stations.json`, as the
  refresh run publishes it last on every run (#272): `{schema_version: 1,
kind: "station_index", built_at_ms, stations: [{mac, name, tz,
newest_reading_ms, archive_start_ms}]}`, in station inventory order, the
  first being the default station. It has its own `schema_version`, outside
  the dashboard contract. It takes no parameters. Cached like `/dashboard`;
  404 before the refresh run has published one, 502 when Storj fails or the
  index breaks its contract (both `s-maxage=15`).
- `GET /status`: the refresh run's status document,
  `snapshot/<MAC>.status.json`, as Storj holds it (#268): `{kind: "status",
station_mac, version, sha, started_at_ms, ended_at_ms, outcome, error,
built_at_ms}`. The refresh run writes it at the end of every run, success or
  failure: `outcome` is `ok` or `failed`, `error` the failure's exception
  class name (never its message), `sha` the checkout's `git rev-parse HEAD`
  (null when git cannot say) and `built_at_ms` the published snapshot's (null
  when the run published none). It is outside the snapshot contract; the
  dashboard never reads it, and debug.html reads only its `version` and `sha`. Cached `s-maxage=60, stale-if-error=300`; 404 before
  any run has written one, 502 when Storj fails or holds something other than
  a status document (both `s-maxage=15`).
- `GET /api/v1/stations` and `GET /api/v1/dashboard`: the client API, for
  Lookout's own installed clients such as the iOS app (ADR-0012). They answer
  as `/stations` and `/dashboard` do, through the same handlers, at their own
  paths with no rewrite. Two things differ. v1 fixes the shape of both
  documents (`tests/test_client_api_shape.py` guards it), and
  `/api/v1/dashboard` serves `schema_version` 5 only, a 502 for any other,
  even one this site reads. A field added since schema 5, such as
  `stale_after_minutes`, is absent until that deployment's refresh run
  writes it. A path the deployment lacks answers Vercel's own
  404, with no JSON `error`; a client tells an older server by that.
- `GET /api/v1/version`: the deployed release, `{version, sha}`: the root
  `VERSION` (`YYYY.MM.N`) and the first 7 of `VERCEL_GIT_COMMIT_SHA`
  (`local` without it). The first versioned client API (ADR-0007), served by
  `api/v1/version.ts` at its own path, with no rewrite. It takes no
  parameters (any is a 400). Cached `s-maxage=60`; 500 (`no-store`) when
  `VERSION` cannot be read. The page itself never calls it: the build bakes
  the same values in (`src/release.ts`), and fails when `VERSION` cannot be read.

Vercel's CDN does not cache a 5xx response, so a 502's `s-maxage=15` holds
only for other caches; there, `stale-if-error` lets the CDN keep serving the
last good copy instead. Each Ambient and Storj fetch times out after 5
seconds, so a hung upstream fails the read rather than stalling it.

## Environment variables

These are set on Vercel for Production and Preview. `.env.example` lists them
with no values.

| Name                      | Used by    | Value                                                        |
| ------------------------- | ---------- | ------------------------------------------------------------ |
| `STORJ_ACCESS_KEY_ID`     | both       | read-only S3 credential, limited to `sj://lookout/snapshot/` |
| `STORJ_SECRET_ACCESS_KEY` | both       | same credential                                              |
| `STORJ_ENDPOINT_URL`      | both       | that credential's S3 gateway endpoint                        |
| `STORJ_BUCKET`            | both       | `lookout`                                                    |
| `AMBIENT_API_KEY`         | `/current` | Vercel's own Ambient key, or the VPS key                     |
| `AMBIENT_ACCOUNTS`        | `/current` | optional named accounts, in place of `AMBIENT_API_KEY`       |
| `AMBIENT_APPLICATION_KEY` | `/current` | the existing application key                                 |
| `AMBIENT_ENDPOINT`        | `/current` | optional, default `https://rt.ambientweather.net/v1`         |

`HC_PING_KEY` is for the VPS only and is not set on Vercel. There is no
`STATION_MAC` (#272): the station index names the stations and the default
one, so a station added to the station inventory is served after its first
refresh run, with no Vercel change.

### Named Ambient accounts

When the stations sit on more than one Ambient account, set
`AMBIENT_ACCOUNTS` instead of `AMBIENT_API_KEY`:

```
AMBIENT_ACCOUNTS=matt:<api key>,kurt:<api key>
```

Each entry is a short name, a colon, and that account's API key; entries are
separated by commas. A name is 1 to 32 letters, digits, `_`, `.` or `-`,
starting with a letter or digit (`matt`, `kestrel`), so an Ambient key (64
characters) can never pass for one. `AMBIENT_APPLICATION_KEY` stays one key,
shared by every account. When `AMBIENT_ACCOUNTS` is set it replaces
`AMBIENT_API_KEY`; when it is unset or blank, `AMBIENT_API_KEY` is the one
account, named `default`. `/current` needs one of the two, and answers 500
naming both when neither is set.

For each `/current` read, the function asks each account's `/devices` in list
order and uses the first device whose MAC matches; later accounts are not
asked. An account whose call fails is skipped and logged by name while
another lists the station. If no account lists the station, the live reading
is empty, as it is with one account; if an account failed on the way, the
read counts as failed (cached for 15 seconds) and the log names each failed
account. Every log line and response names an account, never its key.

A malformed `AMBIENT_ACCOUNTS` (an empty entry, an entry with no `:`, no
name or no key, a name that is not a short label, or a repeated name) makes
`/current` answer 500 naming the entry by position only, so it never echoes a
key, even from an entry written key first. The other read functions do not
read it. The Python side (`lookout/secrets_loader.py`) parses the same
variable by the same rules, with the same messages.

### Serving some stations (`SITE_STATIONS`)

`SITE_STATIONS` is optional, on every read function: comma-separated MACs, in
any case (`98:CD:AC:22:0D:E5,98:cd:ac:22:0d:e6`). A site that sets it serves
only those stations of the station index, in the setting's order, and the
first of them that the index lists is its default station (#751). The filter
is applied once, to the index as the read functions read it
(`server/site-stations.ts`), so:

- `/stations` lists only those stations, in that order, and the station
  selector shows only them;
- `/dashboard`, `/current`, `/event` and `/status` without `?station=` serve
  the first of them;
- a `?station=` the setting leaves out answers as a MAC the index does not
  list: a 404, uncached, with no snapshot or Ambient read for it.

A MAC the index does not list is skipped without error, so a site can name a
station before its first refresh run publishes it. When the setting names no
station the index lists, the site answers as before the first index is
published: `/stations` and the station reads are a 404 (`s-maxage=15`) until
the refresh run publishes one of them. Unset, empty or blank, the site serves
the whole index, as it does without the setting. The lane server ignores it:
it serves the goldens' one station.

## Deploy checklist (owner)

1. In Storj, create an S3 access grant that is **read-only** and limited to
   `sj://lookout/snapshot/`. Keep its access key, secret and gateway endpoint.
2. In Vercel (account `mstone-3228`, team "Matt Stone's projects"), import
   `stonematt/lookout` as a new project. Set **Root Directory** to `web`.
   The framework preset is Vite, which `vercel.json` also sets. Set the
   production branch.
3. Add the environment variables above for Production and Preview.
4. Deploy. Check `https://<domain>/stations` (the station index),
   `https://<domain>/dashboard` (JSON with the cache header),
   `https://<domain>/current` (JSON with `last_data` not null),
   `https://<domain>/status` (the last refresh run's outcome) and the page
   (station name, reading time, a fresh data age).
5. For the iOS app, the domain must answer over HTTPS with a certificate the
   phone trusts. Vercel does this for its own and custom domains; a
   deployment hosted elsewhere needs its own certificate.
6. Make sure the production URL is public: Deployment Protection must not
   cover Production. Preview deployments stay behind Vercel login, which is
   the Hobby default.
