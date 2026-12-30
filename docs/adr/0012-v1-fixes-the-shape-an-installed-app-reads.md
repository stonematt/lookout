# `/api/v1` fixes the document shape an installed app reads

## Status

accepted (2026-12-29). Decided with Matt in the versioned API grill (issue
#802). Fills in the first client-facing API that
[ADR-0007](0007-calendar-release-versions-and-versioned-api-paths.md) left
open. [ADR-0008](0008-site-reads-snapshot-versions-n-and-n-minus-1.md)
still governs the site.

## Context

The iOS app is a second reader of the snapshot, and it decides nothing.
ADR-0008 lets the site read `SCHEMA_VERSION` N and N−1, which works because
the site redeploys within minutes. An installed app can stay on an old
build for weeks, and every fix waits for App Review. The snapshot had four
version bumps between 2026-10-30 and 2026-11-24, three of them breaking.
Each breaking one would have locked out an installed app.

The app's user can also point it at another person's Lookout deployment,
which may run an older release than Matt's.

## Decision

1. **The path fixes the shape.** A document under `/api/v1` keeps a shape
   that every v1 reader can read. v1 is snapshot schema 5 plus additions,
   and its dashboard document says `schema_version` 5 for as long as v1
   lives. The station index keeps its own version, 1.
2. **v1 starts with two documents:** `/api/v1/stations` and
   `/api/v1/dashboard?station=<MAC>`. They behave as `/stations` and
   `/dashboard` do, through the same handlers. Another document joins when
   a client needs it, which is an additive change.
3. **The promise is for Lookout's own clients**, on any Lookout deployment.
   The paths need no key, and they are not an API for other developers.
4. **The refresh run produces the v1 shape.** Until the first breaking
   schema bump, v1 serves the dashboard document as it is. From that bump
   on, the refresh run publishes a separate v1 document beside it. The bump
   still ships in two releases (ADR-0008): in the first, the v1 path learns
   to read the separate document when there is one; in the second, the
   refresh run writes it together with the new schema.
5. **A schema bump alone never creates an API version.** v2 is added only
   when the app needs something v1 cannot carry.
6. **v1 answers for at least 90 days after an App Store build that reads v2
   is released.** The time counts from the app's release, so App Review
   does not use it up. After that, v1 answers `410 Gone`.
7. **The app can tell which side is behind.** `410` means the app is
   behind. A `404` for the version it wants, while `/api/v1/version` still
   answers, means the server is behind. Lookout's own `404` (an unlisted
   station, a document not published yet) carries a JSON `error` and is
   not this signal; a path the server lacks has no such body.
   `/api/v1/version` therefore outlives the v1 documents. Each app build
   reads one API version.

## Considered options

- **The path fixes only the URL, and `schema_version` moves underneath.**
  The app would show "please update" at a version it cannot read. Rejected:
  every breaking bump would stop installed apps.
- **The Vercel function converts a new document back to the v1 shape.**
  Rejected: a removed field or a changed meaning cannot always be rebuilt
  from the new document, and Python owns every decision (ADR-0003).
- **Publish a separate v1 document from the start.** Rejected for now: it
  would be a copy of the dashboard document until the first breaking bump.
- **A new API version for each breaking bump.** Rejected: the site's
  changes would set the pace for the app, and several versions would be
  alive at once.

## Consequences

- After the first breaking bump, the refresh run writes two dashboard
  shapes for each station until v1 retires.
- A v1 field that the site no longer uses stays until v1 retires. A test
  must fail when a v1 field disappears or changes type.
- The 90 days are a judgement. Lookout has no count of installed builds to
  base them on.
- When the app moves to v2, a friend's deployment must update before the
  app can read it again.
- The app must handle both signals in point 7 before its App Store listing,
  because an installed build cannot learn them later.
- TestFlight builds that read `/stations` and `/dashboard` are outside this
  promise. A schema bump breaks them until a build on the v1 paths is out.
