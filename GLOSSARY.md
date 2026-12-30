# Lookout — Domain Context

Glossary of load-bearing terms. Add entries as they crystallize during design
sessions. Keep entries terse and meaningful to a domain expert (weather data
operator, not language nitpicker).

## Glossary

### dateutc

Canonical timestamp column on every weather-station row. Stored as **int64
epoch milliseconds, UTC**. This is the one true timestamp; alternative names
(`timestamp`, `ts`, `date`, `dt_utc`) are rejected — if seen on input, they
get renamed to `dateutc`.

Why int64 ms (not tz-aware datetime): parquet round-trip stability. April 2026
incident: pandas 3.0 silently changed parquet timestamp resolution and
collapsed real ms values to fractional ones — int64 ms persists losslessly.

Display conversions (to UTC datetime, to Pacific datetime) are derived at the
boundary; the stored representation is always int64 ms.

### normalize (dateutc normalizer)

The single function that validates and casts a DataFrame's `dateutc` column
to canonical form: int64 ms UTC, drops invalid rows (NaN, ≤ 0, below the
post-2020 floor), de-duplicates, sorts ascending. Lives at
`lookout/utils/dateutc.py`. All archive ingest and load paths go through it.

Its ascending order is not the stored order. The archive in storage is
newest first, whichever command saved it: every writer saves through
`storj.save_archive`, which sorts it so. Readers that need the latest
reading take the greatest `dateutc` (`trend_utils.newest_row`), not the
first row.

### station

One physical Ambient Weather station, keyed by its MAC address. Each
station owns its own IANA timezone (the API's `tz` field, e.g.
`"America/Los_Angeles"`). All operator-facing day-granularity reasoning
("yesterday's high", "days since last rain") is in the station's local
zone — the station is the **timezone-aware unit**, not the dataframe or
the codebase. See
[ADR-0002](docs/adr/0002-station-local-time-as-analytical-frame.md).

Stations have names. **Lookout Post** is the one station today; a second,
**Salmon Run**, is coming at a new location. Lookout, the product, is the
dashboard, not a station.
_Avoid_: "lookout post" or "post" as the general term.

The station's zone is Ambient's metadata for that station, read on every
build and published with the snapshot. A station Ambient sends no zone
for does not build; its zone is never guessed. Archive rows carry no zone:
an archive belongs to one station, so a stored zone matters only if a
station moves. Both stations are in Pacific time. See
[ADR-0005](docs/adr/0005-station-time-zone-from-ambient-per-build.md).

### station inventory

The ordered list of stations Lookout archives. Its order is the priority
order. A person adds a station to it; nothing adds one automatically. See
[ADR-0006](docs/adr/0006-station-inventory-on-storj-written-by-hand.md).
It is stored at `station_inventory.json`, outside `snapshot/`, and only
`stations add` writes it, after a backup.
_Avoid_: "station list", "STATIONS".

### station index

The published list of stations the site can show, in inventory order,
with each station's MAC, name, zone, newest reading and archive start. The
refresh run publishes it last, at `snapshot/stations.json`, after every
station; a station whose run failed keeps its entry from the last good
index, and one that has never published is not listed. The site reads it,
never the station inventory, and serves `?station=` only for a station it
lists. It has its own `schema_version`, outside the snapshot's
(`lookout/snapshot/station_index.py`).

### default station

The station used when none is chosen. For a job that works on one station
and is not told which, it is the first station in the station inventory:
Lookout Post (`station_inventory.resolve_station`); there is no pinned MAC.
For a site, it is the first station that site shows. A site set to show
only some of the station index has its own default station.

### station selector

The dropdown on the dashboard that chooses which one station every tab
shows. It lists each station by name. It never mixes stations: a view
that combines stations is the blended dashboard, which comes later.
_Avoid_: "navigator", "station picker".

### blended dashboard

A later view that combines stations. Not built yet.

### post-2020 floor

`POST_2020_MS = 1577836800000` (2020-01-01 UTC, ms). Minimum legal
`dateutc`. Rows below the floor are treated as corrupt and dropped at
normalize time. The floor exists because small positive integers (e.g.
1–28,800,000 ms) survive a naive `> 0` guard but map to 1969-12-31 PT after
tz conversion and collapse downstream date ranges. See
[ADR-0001](docs/adr/0001-dateutc-post-2020-floor.md) for why the floor
stays even after pinning `pandas < 3`.

### water year

Rain's season: the year Lookout totals rain over, Oct 1 through Sep 30, in
the station's local zone, named by the year it ends in. Season totals,
year-to-date rain, the almanac's year rows and year-over-year accumulation
all use it, so a winter's rain is never split across two years. It is a
fixed calendar span; the weather-driven wet stretch is **wet mode**.
_Avoid_: rain year, rain season, season year, calendar year (for rain totals).

### snapshot

The precomputed state of the dashboard for one station: what each tab
shows, built by the refresh run from the archive, the live reading and the
catalogs, and published to Storj as JSON under `snapshot/` (ADR-0003). The
Vercel site reads it and computes nothing itself. Its full form is the
**dashboard document** (`snapshot/<MAC>.dashboard.json`), versioned by
`schema_version`; the contract rules live in `lookout/snapshot/model.py`.
_Avoid_: cache, export, payload.

### client API

The versioned paths (`/api/v1/…`) that Lookout's own installed clients, the
iOS app and its widgets, read snapshot documents from. The version in the
path fixes the shape of the documents, on every Lookout deployment; the
snapshot's `schema_version` is the separate contract between the refresh run
and the site. See
[ADR-0012](docs/adr/0012-v1-fixes-the-shape-an-installed-app-reads.md).
_Avoid_: public API, app API, mobile API.

### context block

The small part of the snapshot that `/current` serves next to Ambient's live
`lastData`: the station, the build and observation times, current conditions,
the active rain event and the widget view (`CONTEXT_FIELDS`). Published as
`snapshot/<MAC>.context.json`, so a live reading always arrives with the
context it is read against.
_Avoid_: context file, mini snapshot.

### status document

The JSON the refresh run writes at `snapshot/<MAC>.status.json`, one per
station in the station inventory, at the end of every run it does not skip,
success or failure; a run that cannot open the archive-writer lock file is a
failed run and writes them too. It names the code version and checkout SHA
the run started on, that station's outcome (`ok` or `failed`: one station's
failure leaves the others' documents `ok`, while the run exits 1) and, on
failure, the exception class, with a `reason` when no working Ambient
account lists the station (naming the account, never a key); the site
serves one at `/status`. A run skipped for a held lock writes none. It is
not part of the snapshot, so `SCHEMA_VERSION` does not cover it
(`lookout/snapshot/status.py`).
_Avoid_: heartbeat (that is the Healthchecks ping), run log.

### stale

A snapshot is stale once its newest reading is 15 minutes old or older.
Lookout decides the limit; the reader counts the age on its own clock,
because an old snapshot cannot know how old it is now.
_Avoid_: outdated, expired; offline (that is the reader without a
connection).

### gap status

The verdict on one month or window of the archive before any value is
computed over it: **valid** (every day counted), **prorated** (a few days
missing, at most 10%: a total is scaled over the missing days and shown with
`≈`) or **invalid** (too much missing: the value is null, never computed, and
the span is hatched). The days it judges are **counted days**. Every value
over a month or window goes through it
(`lookout.snapshot.gaps.comparable`).
_Avoid_: coverage (the readings-per-hour grid), data quality, completeness.

### archive

A station's stored readings, one row for each `dateutc`. It holds only
what Ambient sends; Ambient's own computed fields (feels-like, dew point)
count as raw. Values Lookout derives, such as the hour or a wind bin, are
never stored: readers compute them. The archive is the one thing Lookout
cannot regenerate, so no routine write may drop a stored reading or blank
a stored value. Only an explicit repair may.
_Avoid_: history, the parquet, the data file.

### archive merge

How fetched readings join the archive. Ambient is the source of truth:
for each value Ambient sends, Ambient's value wins; where Ambient sends
nothing, the stored value stays. A merge reports readings **added**,
values **filled** (stored had none) and values **updated** (Ambient's
differs). A deliberate correction is a **replace**, never a merge.
_Avoid_: combine, overwrite, "fetched wins".

### archive store

The one module that saves a station's archive
(`lookout.storage.archive_store`). An archive writer opens the archive
through it and names the change: a **merge** of fetched readings, or a
**replace** for a repair. A merge that changes nothing writes nothing and
takes no backup; one that changes something takes the day's backup, then
saves, refusing to drop a stored reading or blank a stored value. A
replace names its reason, takes a repair backup every time, saves even
what drops or blanks, then reads the archive back raw and checks it. It
refuses to save unless this process
holds the archive-writer lock. It is a module, not a command: the command
is the archive writer.
A station's first archive is a **create** (`stations add`): it refuses when
an archive is found, raises when the read failed, and takes no backup.
_Avoid_: archive writer (the command), storage layer, saver.

### archive writer

A command that saves the archive or a catalog (the Event Catalog or the
energy catalog), of which at most one runs on a host at a time. The refresh
run, catchup, `diagnostics fill-gap`, `diagnostics fill-history`,
`diagnostics energy-catalog --save`,
`diagnostics event-catalog --save`, `repair_rain --write` and
`stations add` are archive writers; each takes the per-host archive-writer lock
(`lookout.utils.archive_lock`) before it does any work, and an archive
writer saves the archive through the **archive store**. A read-only command,
or a writer run without its save flag, is not one and takes no lock.
_Avoid_: saver, cron job (the refresh run is one writer among several).

### counted day

A station-local day the archive can speak for: at least 80% of its due
5-minute readings are archived. For rain, a counted day also needs a reading
of the daily rain counter; a counted day without one is a gap for rain, but
not for temperature or solar, so a dead rain gauge never hatches their
windows. A day that is not counted is unknown, never dry or calm. Rain
consumers judge it through the **rain day kind**.
_Avoid_: covered day, valid day (valid is a gap status, not a day).

### daily rain series

The maximum daily rain counter for each station-local day, extracted
once per snapshot build beside the **counted days**. Today's value comes
from the live reading's daily counter when the live reading is today. It
is the one place a day's rain amount is read, so the feature and the Rain
tab agree.

### rain day kind

The rain view over the **counted days** and the **daily rain series**: a
day is a rain gap when it is not counted, or counted with no counter value.
The Rain tab, the almanac, rain events and the dry spell judge their
windows through it; temperature, solar and the gaps section use the plain
counted day.
_Avoid_: rain coverage.

### Event Catalog

The stored list of rain events detected from a station's archive. It
is derived: detection can always rebuild it from the archive. A rebuild is
not free, though: history that detection no longer reproduces, such as
events shaped by earlier rain corrections, is lost unless a backup is kept.
So a rebuild is a human act, never a side effect of a failed read.
_Avoid_: rain catalog, events file.

### event category

A rain event's size: sprinkle (under 0.05 in), shower, rain (0.5 in or a
peak of 0.5 in/hr) or storm (2.0 in or a peak of 1.0 in/hr). Python decides
it (`lookout.core.event_category`) and the snapshot carries it; the event
list filters on it and hides sprinkles by default.
_Avoid_: event class, event type.

### read outcome (found / missing / failed)

Every storage read ends in exactly one of three outcomes:

- **found**: the object exists and was read.
- **missing**: storage says the object does not exist.
- **failed**: we could not learn whether the object exists, or it exists
  but cannot be read (network error, timeout, corrupt file).

Missing and failed are never interchangeable: a failed read is never acted
on as "nothing stored". A missing archive is an error too: adding a station
is a human act, never inferred from an absent archive. See
[ADR-0004](docs/adr/0004-failed-storage-read-aborts.md).
_Avoid_: "empty" for either missing or failed.

### curve file

A completed rain event's readings, as its accumulation and rain rate at
each archived reading, written once to Storj as
`snapshot/<MAC>.events/<start_ms>.json` and never rewritten, since a
completed event's readings do not change. The ongoing event's curve rides in
the snapshot instead. Keyed by the event's start, not
its catalog `event_id`, which an ongoing event does not keep.
_Avoid_: event file, event chart data.

### feature

The one reading the Overview's full-width feature tile shows, and the one
every widget's view follows. Picked by the Feature Rule (ADR-0009, rain
clause per ADR-0011), first that holds: rain while **last rain** is within
3 h; a reading
(temperature, humidity, pressure or solar; never wind gust) outside its usual
band for this hour (below the 10th or above the 90th percentile), the
furthest out winning; a dry spell longer than the usual dry spell; otherwise
temperature, as a usual day. Its subject is its kind, and for an unusual
reading which reading. A subject is held for 3 hours from when it was first
chosen, unless rain starts: a held feature keeps its subject while the
rule picks another, with its values as they are now. It replaced the lead
(the snapshot's `hero_lead`, gone in schema 4) and decides the **widget
view**.
_Avoid_: lead, headline, hero, hero metric, featured stat, highlight;
sticky (for the hold).

### widget view

Which view a widget shows now, picked in the snapshot so every widget shows
the same one (`lookout.snapshot.widget`). It has no rules of its own: it is
the **feature** mapped to a widget's three views (ADR-0009). Rain gives
**rain_event**, a long dry spell **dry_spell**, anything else
**temperature_ranges**, now against today, 7, 30 and 365 days.
_Avoid_: widget mode, widget state.

### dry spell

A run of dry days with a rain day (at least 0.01 in, one tip of the gauge)
on each side. A day the archive cannot count breaks the run, so a gap never
reads as dry. The **usual dry spell** is the median completed dry spell over
the last 365 days. One definition serves the Rain tab, the feature and the
widget view (`lookout.core.rainfall_analysis.dry_spells`). Until a whole dry
day has passed since the **last rain** there is no dry spell yet: it reads
"No dry spell yet" with last rain under it, never "0 dry days" (#694).
_Avoid_: drought, days without rain (for the spell itself).

### last rain

The time of the archive's last gauge tip, after carryover corrections. It
is **raining** while last rain is within 30 minutes. Last rain answers "when
did it last rain"; it never measures a **dry spell**, which counts whole dry
days.
Ambient's own `lastRain` stamp is a different value from a different source;
where a snapshot carries both, a client shows last rain.
_Avoid_: lastRain (Ambient's field, for this measure), time since rain.

### wet hour

A station-local clock hour with at least one tip of the gauge (0.01 in).
Whole hours, because drizzle can take 30 to 60 minutes per tip. Only a
**countable hour** can be wet; any other hour is neither wet nor dry.
_Avoid_: rainy hour, hours of rain (for a prorated count).

### countable hour

A station-local clock hour that has readings and no gap over 30 minutes
between them. The gap from the reading before the hour to its first reading
counts as part of the hour. An hour with a longer gap, or no reading, is not
countable: it is drawn hatched and is never wet or dry (#647).
_Avoid_: known hour, valid hour.

### wet share

Wet hours divided by the hours the archive can count, over a window. A
missing hour lowers the countable hours, never the share. Published with the
wet and countable hour counts it rests on. It decides **wet mode**; the site
never shows it as a percent. Wet time reads in hours, as wet hours of
countable hours ("19 h of 168").
_Avoid_: percent of time raining, rain fraction.

### wet mode

The state in which the rain surfaces tell how much of the time it has been
raining, rather than how long it has been dry (**dry mode**). The weather
decides it: wet mode starts when the last 7 days' **wet share** reaches 15%
and ends when the last 14 days' share falls below 2%. When too little of the
last 14 days can be counted, the calendar decides instead (Nov 1 to Apr 30
is wet). It is not a season; rain's season is the **water year** (#647).
_Avoid_: wet season, rainy season.

### usual event

The median total of completed rain events. The live (ongoing) event is never
part of the median it is measured against. The Rain events catalog (all-time
and per water year) uses this one rule (#375).
_Avoid_: median event (for a median that counts the live event).

### usual rain to date

The median, over earlier **water years**, of each year's rain from Oct 1 to
this date, read at the same place the Rain tab's year-over-year finding
compares; an even count takes the mean of the middle two. A year counts when
its window to this date is valid or prorated and it covers the date: at
least half its hours from Oct 1 to this date countable, the rule **usual wet
hours to date** uses. This water year's rain to date is published as a whole
percent of it, as in "74% of usual", with the count of years it rests on
(`rain_tab.usual_to_date`, #539), and the verdict read from that percent:
"about the same" within 15% of 100, else "wetter" or "drier" (#640). There is
none before an earlier year covers the date, and no percent of a usual of 0.
_Avoid_: normal rainfall, average to date.

### usual range

A window's usual rain on the Rain tab's window strip: the same window, a
whole number of years back, in each earlier year whose window is valid or
prorated (the water year's rests on the years **usual rain to date** does).
From three such years it is their 25th to 75th percentile, as usual wet
hours' band is; with one or two, the span of their plain values; with none,
there is no range and the window carries its rain alone. A window outside
it is marked "above usual range" or "below usual range", words kept apart
from the water year's verdict; the "today" window is never "below", its
rain still growing (#640, #690), and the water-year window carries its dot
and range with no mark, as only the verdict judges the water year
(#647 call 2).
_Avoid_: normal range, usual band (for an hour-of-day band).

### usual wet hours to date

The range of wet hours this water year would have to date if it were as wet
as earlier years: the 25th to 75th percentile of earlier **water years'**
**wet share** from Oct 1 to this date, times this year's countable hours.
Built from the share, not the hour count, because earlier years have
different gaps. There is none before an earlier year covers the date (#647).
_Avoid_: normal wet hours, average wet time.

### tile title

The heading over a tile's number. Where the number counts a window or
depends on a mode, the title names what it counts, as in "Highs over usual"
(over, under or at usual) or "Wet hours" against "Dry spell". The snapshot
carries the title text, and the zoom heading and the sources footer read
the same title. A window with a gap reads "gap in record", never a zero.
Other titles are fixed names (#647).
_Avoid_: label, caption, header (for this heading).

### usual band

What a reading usually does at each hour of the day around this date: the
median and the middle half of that hour's readings over ±7 days around this
date in every earlier year. Before the station has an earlier year, the band
comes from its own recent days instead, the last 14 at most, and says so;
with under 20 days of readings it is the median only. Once an earlier year
covers the date, recent days are no longer used. "Usual" is the house word.
_Avoid_: normal, normal range, climate normal, average day.

### now against the usual

The current temperature minus the **usual band**'s median for its
station-local hour, in whole degrees F, as in "+8° on usual for 2 pm". The
snapshot decides the hour, the difference and the band's basis
(`usual_band.now_delta`); there is none while the reading is stale (the
Feature Rule's 15-minute test) or the band has no median for that hour.
One value serves the Overview's top line and the Temperature tile (#518).
_Avoid_: anomaly, departure, delta from normal.

### highs against usual

The mean of the last ten days' highs minus the mean of their usual highs
(each day's median daily high over ±7 days in earlier years), in whole
degrees F, as in "+5° highs over usual". Only days with both a high and a
usual high count, and the count is published with it
(`temperature_context.ten_day_highs`, #540). There is none when no day has
both, as before a station's first earlier year.
_Avoid_: ten-day anomaly, average departure.
