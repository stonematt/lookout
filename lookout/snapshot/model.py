"""
model.py: The dashboard snapshot, the contract between Python and TypeScript.

`build_snapshot` returns a `Snapshot`; the refresh run publishes its two JSON
documents on Storj and the Vercel site reads them:

- `Snapshot.dashboard()` -> `snapshot/<MAC>.dashboard.json`, served by
  `/dashboard`: every field of the snapshot.
- `Snapshot.context()` -> `snapshot/<MAC>.context.json`, which `/current`
  serves next to the live `lastData`: the fields named in `CONTEXT_FIELDS`.

JSON shape rules, so both sides can rely on them:

- Every document carries `schema_version` (`SCHEMA_VERSION`) and `kind`
  ("dashboard", "context", or "event_curve" for a curve file).
- Times are integers, epoch milliseconds UTC, in fields ending `_ms`.
- Station-local calendar days (ADR-0002) are ISO dates, "YYYY-MM-DD", in
  fields ending `_day`.
- Units are imperial and named in the field (`_f`, `_in`, `_mph`, `_inhg`).
- A value that is not known is `null`, never NaN and never left out.
- Trends are words: "rising", "falling" or "steady".
- A value computed over a month or a window is null when that month's or
  window's `GapStatus` is "invalid": compute it through
  `lookout.snapshot.gaps.comparable`, which never runs an invalid one.

Adding a field is not a breaking change: add it to the dataclass and both
sides' goldens, keep `SCHEMA_VERSION`. Renaming, removing or changing the
meaning of a field is breaking: bump `SCHEMA_VERSION` in the same change.
Correcting a wrong value is not: a value that was wrongly a number and is
now null as unknown (an hour with no readings, #147), an optional value
now null in a case the reader already handles (`RainEvents.open_curve`
while no event is live), or one once null now always sent
(`EventSeason.status`, #156), keeps `SCHEMA_VERSION`. Curve files are never
rewritten, so the site reads every version listed in its
`CURVE_SCHEMA_VERSIONS` (`web/src/snapshot.ts`): a bump that leaves the curve
shape alone adds the new version there; one that changes it makes the site
refuse every curve file already written.

Installed apps read the dashboard document at `/api/v1`, which stays at
schema 5 (ADR-0012). There, a field that starts to be null is breaking too,
even as a correction: `tests/test_client_api_shape.py` holds what was
promised.

Golden documents for the TypeScript tests live in `tests/golden/snapshots/`
(see `tests/test_snapshot.py` for how to regenerate them).
"""

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Literal, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

SCHEMA_VERSION = 5

# The dashboard fields the context block carries, in order.
CONTEXT_FIELDS: Tuple[str, ...] = (
    "station",
    "built_at_ms",
    "observed_at_ms",
    "current",
    "active_rain_event",
    "widget_view",
)


class StationZoneMissing(ValueError):
    """
    Ambient sent no usable time zone for the station (ADR-0005).

    No zone is guessed in its place: the refresh run fails and the last good
    snapshot stays up.
    """


@dataclass(frozen=True)
class StationLocation:
    """
    Where a station stands, from its Ambient device (`info.coords.coords`).

    :param lat: Latitude, decimal degrees north.
    :param lon: Longitude, decimal degrees east.
    """

    lat: float
    lon: float

    @classmethod
    def from_device(cls, device: Dict[str, Any]) -> Optional["StationLocation"]:
        """
        Read the coordinates of an Ambient `/devices` entry.

        :param device: One entry; its `info.coords.coords` holds `lat`, `lon`.
        :return: The location, or None when Ambient sent no usable
            coordinates.
        """
        coords = ((device.get("info") or {}).get("coords") or {}).get("coords")
        if not isinstance(coords, dict):
            return None
        lat, lon = coords.get("lat"), coords.get("lon")
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in (lat, lon)
        ):
            return None
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        return cls(lat=float(lat), lon=float(lon))


@dataclass(frozen=True)
class Station:
    """
    The station a snapshot describes.

    :param mac: Its MAC address, the key of every file it has on Storj.
    :param name: Its human-readable name in Ambient, or None when unnamed.
    :param tz: Its IANA time zone, from Ambient (ADR-0005): the zone every
        station-local day, hour and month of the build is in.
    :param location: Its coordinates, from Ambient, read with the zone on
        every build; None when Ambient sent none. The sun and moon block is
        computed from it. It is not published: no document carries it.
    """

    mac: str
    name: Optional[str]
    tz: str
    location: Optional[StationLocation] = None

    def published(self) -> Dict[str, Any]:
        """
        The station as every document names it: MAC, name and zone.

        The coordinates are left out: they place the sun and moon, and no
        document publishes them.

        :return: A JSON-ready dict.
        """
        return {"mac": self.mac, "name": self.name, "tz": self.tz}

    @classmethod
    def from_device(cls, device: Dict[str, Any]) -> "Station":
        """
        Read the station from an Ambient `/devices` entry.

        Its zone is the `tz` of the device's latest reading, read on every
        build; there is no fallback zone.

        :param device: One entry, with `macAddress`, `info.name` and
            `lastData.tz`.
        :return: The station.
        :raises StationZoneMissing: If `lastData.tz` is absent, or is not a
            time zone this host knows.
        """
        mac = device["macAddress"]
        tz = (device.get("lastData") or {}).get("tz")
        if not isinstance(tz, str) or not tz:
            raise StationZoneMissing(f"Ambient sent no time zone for {mac}")
        try:
            ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise StationZoneMissing(
                f"Ambient sent an unknown time zone for {mac}: {tz!r}"
            ) from e
        return cls(
            mac=mac,
            name=(device.get("info") or {}).get("name"),
            tz=tz,
            location=StationLocation.from_device(device),
        )


@dataclass(frozen=True)
class SnapshotConditions:
    """
    The newest reading, live where the live reading reports it.

    Each value is read once, from the newest row of the stitched history
    (`lookout.snapshot.current.stitch_live`), so every view shows the same
    number. None when the station did not report that quantity. Ambient
    names in brackets.

    :param temperature_f: Outdoor temperature (`tempf`).
    :param feels_like_f: Feels-like temperature (`feelsLike`).
    :param dew_point_f: Dew point (`dewPoint`).
    :param humidity_pct: Outdoor relative humidity (`humidity`).
    :param barometer_inhg: Relative barometric pressure (`baromrelin`).
    :param wind_speed_mph: Wind speed (`windspeedmph`).
    :param wind_gust_mph: Wind gust (`windgustmph`).
    :param wind_dir_deg: Wind direction in degrees (`winddir`).
    :param rain_rate_in_hr: Rain over the last hour (`hourlyrainin`).
    :param rain_today_in: Rain since local midnight (`dailyrainin`).
    :param rain_event_in: Rain in the current event (`eventrainin`).
    :param solar_wm2: Solar radiation (`solarradiation`).
    :param uv_index: UV index (`uv`).
    :param last_rain_ms: Ambient's own `lastRain` stamp, as sent. It is not
        **last rain** (GLOSSARY), which is `RainNow.last_rain_ms` and the one
        a client shows.
    :param temp_trend: Against 24 h before: "rising", "falling", "steady".
    :param barometer_trend: Against 3 h before: "rising", "falling", "steady".
    """

    temperature_f: Optional[float]
    feels_like_f: Optional[float]
    dew_point_f: Optional[float]
    humidity_pct: Optional[float]
    barometer_inhg: Optional[float]
    wind_speed_mph: Optional[float]
    wind_gust_mph: Optional[float]
    wind_dir_deg: Optional[float]
    rain_rate_in_hr: Optional[float]
    rain_today_in: Optional[float]
    rain_event_in: Optional[float]
    solar_wm2: Optional[float]
    uv_index: Optional[float]
    last_rain_ms: Optional[int]
    temp_trend: Optional[str]
    barometer_trend: Optional[str]


@dataclass(frozen=True)
class ActiveRainEvent:
    """
    The rain event still under way: open in the Event Catalog and still
    reporting event rain live. This is the one "raining now" decision: the
    Rain Events tab marks the same event `live`.

    :param event_id: Its Event Catalog id.
    :param start_ms: When it started.
    :param duration_minutes: From its start to the newest observation.
    :param total_in: Its rain so far: the live `eventrainin`.
    :param avg_rate_in_hr: `total_in` over its duration, None at zero length.
    """

    event_id: str
    start_ms: int
    duration_minutes: float
    total_in: float
    avg_rate_in_hr: Optional[float]


GapState = Literal["valid", "prorated", "invalid"]
GapReason = Literal[
    "gap", "low_coverage", "not_archived", "before_archive", "in_progress"
]


@dataclass(frozen=True)
class GapStatus:
    """
    One month's or one window's gap status: the One Gap Status Rule.

    Computed by `lookout.snapshot.gaps`, which holds the rules.

    :param key: Which one: "YYYY-MM" for a month, else the window's name
        ("today", "yesterday", "7d", "30d", "90d", "365d", "water_year",
        "full_history").
    :param first_day: Its first station-local day.
    :param last_day: Its last station-local day, inclusive.
    :param days: How many days it spans.
    :param missing_days: Its days that cannot be counted: no archived rows,
        low coverage, after the archive ends, before it began, or not yet come.
    :param status: "valid"; "prorated" (shown with ≈: up to 10% of its days
        missing, a total scaled to the whole window); or "invalid" (no value
        is computed).
    :param reason: Why it is not valid: "gap", "low_coverage",
        "not_archived", "before_archive" or "in_progress"; None when valid.
    :param shown: Whether the record is deep enough to show it (#463): the
        archive's first station-local day is on or before `first_day`. A
        window that is shown still reports its gaps by `status` and `reason`;
        one that is not is hidden, not hatched. False for an empty archive.
    """

    key: str
    first_day: str
    last_day: str
    days: int
    missing_days: int
    status: GapState
    reason: Optional[GapReason]
    shown: bool


@dataclass(frozen=True)
class Gaps:
    """
    The gap status of every month in the archive and every standard window.

    :param months: Each station-local month, oldest first, from the archive's
        first month through the current one.
    :param windows: The standard windows ending today, in the order `key`
        lists them. Views with windows of their own call
        `lookout.snapshot.gaps.window_status`.
    """

    months: Tuple[GapStatus, ...]
    windows: Tuple[GapStatus, ...]


@dataclass(frozen=True)
class ConditionRibbon:
    """
    The last 48 hours in 15-minute slots, for the Overview's first screen.

    Slot `i` starts at `start_ms + i * slot_minutes` minutes; the last slot
    holds the newest observation. The per-slot tuples are parallel; None
    means the slot has no reading for that value. A slot without a rain
    value is not known from the archive (a gap, or the span only the live
    reading covers) and is hatched. See `lookout.snapshot.ribbon`.

    :param start_ms: When the first slot starts.
    :param slot_minutes: Each slot's length (15).
    :param temperature_f: The newest outdoor temperature in each slot.
    :param rain_in: The rain that fell in each slot, from the daily counter.
    :param daylight: Whether the sun was up (any solar radiation) in each slot.
    :param temperature_low_f: The lowest reading over the 48 hours, live
        included.
    :param temperature_high_f: The highest reading over the 48 hours.
    :param rain_hours: Hours of slots with rain.
    :param known_hours: Hours of slots with a rain value.
    """

    start_ms: int
    slot_minutes: int
    temperature_f: Tuple[Optional[float], ...]
    rain_in: Tuple[Optional[float], ...]
    daylight: Tuple[Optional[bool], ...]
    temperature_low_f: Optional[float]
    temperature_high_f: Optional[float]
    rain_hours: float
    known_hours: float


WidgetView = Literal["rain_event", "dry_spell", "temperature_ranges"]


@dataclass(frozen=True)
class DrySpellNow:
    """
    The current dry spell against the usual dry spell, computed once.

    The widget view, the Feature Rule and the Rain tab all read this one
    value, so they never disagree.

    :param days_since_rain: Whole dry days since the last rain day
        (GLOSSARY dry spell; version 5, #668): completed station-local
        days under one tip, back from yesterday. 0 with rain today or
        yesterday (no dry spell yet); a day not counted for rain stops the
        count, and None when no known dry day lies before it.
    :param usual_days: The usual dry spell: the median completed dry spell
        over the last 365 days; None when that window is not comparable
        (a young station). `days_since_rain` is still present then.
    """

    days_since_rain: Optional[int]
    usual_days: Optional[float]


@dataclass(frozen=True)
class RainSlots:
    """
    The rain of the now story's chart (#661): the `STORY_HOURS` up to the
    build time in slots of `slot_minutes`, oldest first, from the one counter
    helper (`lookout.core.rain_counter`), so a counter reset never reads as
    rain or as a loss.

    Slot `i` holds the readings after `start_ms + i * slot_minutes` minutes
    and up to the next slot's start; the last slot ends at the build time.

    :param start_ms: The window's start: the build time less `STORY_HOURS`.
    :param slot_minutes: Each slot's length, 5.
    :param rain_in: Each slot's rain, the sum of what its readings add; None
        for a slot with no reading (missing, never dry). A reading after a
        gap holds the gap's rain.
    :param total_in: The event's running total at each slot's end, ending
        at `RainNow.event_total_in`; None for a slot that ends before the
        event's start, and for every slot when no event holds last rain.
    """

    start_ms: int
    slot_minutes: int
    rain_in: Tuple[Optional[float], ...]
    total_in: Tuple[Optional[float], ...]


@dataclass(frozen=True)
class RainNow:
    """
    Last rain and the now story (ADR-0011, `lookout.snapshot.rain_now`).

    The now story (`raining`, the rate and the event) is told while last
    rain is within 3 hours of the build time, exactly while the Feature
    Rule picks rain; outside it `raining` is False and the rest is None.

    :param last_rain_ms: **Last rain**: the newest reading the daily
        counter rose on, after carryover corrections (not Ambient's
        `lastRain`); None when no reading shows a tip.
    :param raining: Whether last rain is within 30 minutes of the build
        time.
    :param rate_in_hr: The rain in the 60 minutes up to the build time, in
        inches, which is the rate in inches per hour; None outside the now
        story.
    :param event_start_ms: The current rain event's start (Ambient's event
        bounds, the key of its `rain_events` row): the live event, else the
        newest ended event that holds last rain; None outside the now story
        or when no event holds it.
    :param event_total_in: That event's rain: the live `eventrainin`, or
        the ended event's total; None when `event_start_ms` is.
    :param last_3_hours: The rain of the story's chart, every 5 minutes
        with the event's running total (`RainSlots`, #661); None outside
        the now story. A version 4 addition (ADR-0008).
    """

    last_rain_ms: Optional[int]
    raining: bool
    rate_in_hr: Optional[float]
    event_start_ms: Optional[int]
    event_total_in: Optional[float]
    last_3_hours: Optional[RainSlots] = None


@dataclass(frozen=True)
class WetHoursWindow:
    """
    One window's wet hours of its countable hours (GLOSSARY wet hour,
    countable hour), and what it is missing.

    :param days: The window's length in days: 7 or 30.
    :param hours: Every hour in it: 168 or 720.
    :param wet_hours: Its countable hours with at least one tip.
    :param countable_hours: Its hours with readings and no gap over 30
        minutes; the label reads wet hours of these ("19 h of 168").
    :param missing_hours: Its hours that are not countable: never wet,
        never dry; `hours` less `countable_hours`.
    :param missing_days: The station-local days it touches with no
        countable hour in it ("5 d missing").
    """

    days: int
    hours: int
    wet_hours: int
    countable_hours: int
    missing_hours: int
    missing_days: int


@dataclass(frozen=True)
class WetHoursDay:
    """
    One station-local day of the wet-hour strip.

    :param day: The day, "YYYY-MM-DD".
    :param wet_hours: Its wet hours, 0-24 (25 on a fall-back day); null
        with no countable hour.
    :param countable_hours: Its countable hours, today's so far; null with
        none.
    """

    day: str
    wet_hours: Optional[int]
    countable_hours: Optional[int]


@dataclass(frozen=True)
class WetHours:
    """
    The wet hours over the last 7 and 30 days, and the 30-day strip (#657).

    Each window ends with the last whole hour before the build, in the
    station zone; the hour in progress is in neither. Every hour is judged
    by the one wet-hour helper (`lookout.core.wet_hours`).

    :param through_ms: The windows' end, exclusive: the start of the hour
        in progress.
    :param last_7_days: The 168 hours before it.
    :param last_30_days: The 720 hours before it.
    :param days: Today and the 29 days before it, oldest first.
    """

    through_ms: int
    last_7_days: WetHoursWindow
    last_30_days: WetHoursWindow
    days: Tuple[WetHoursDay, ...]


UsualWetBand = Literal["percentile", "range"]


@dataclass(frozen=True)
class EarlierWetYear:
    """
    One earlier water year that covers this date, for usual wet hours.

    :param water_year: Named by the year it ends in.
    :param wet_hours: Its own wet hours from Oct 1 to this date.
    :param countable_hours: Its own countable hours over the same span: at
        least half the span's hours, or the year would not count.
    :param usual_hours: Its wet share (`wet_hours` of `countable_hours`)
        times this year's countable hours, in whole hours: the wet hours
        this year would have if it were as wet as that year.
    """

    water_year: int
    wet_hours: int
    countable_hours: int
    usual_hours: int


@dataclass(frozen=True)
class UsualWetHours:
    """
    Usual wet hours to date (GLOSSARY): earlier water years' wet share from
    Oct 1 to this date, times this year's countable hours (#663).

    An earlier year counts only if at least half its hours from Oct 1 to
    this date are countable. With 3 or more such years the usual is the
    25th to 75th percentile band of their shares; with 1 or 2, the plain
    values and no band. With none there is no `UsualWetHours`.

    :param years: N, the earlier water years it rests on; at least 1.
    :param earlier: Each of those years, oldest first.
    :param low_hours: The band's low end, the 25th percentile, in whole
        hours; None below 3 years.
    :param high_hours: The band's high end, the 75th percentile; None below
        3 years.
    :param band: What the site calls the band: "percentile" from 4 years,
        "range" (of N earlier years, not a percentile) at 3; None below 3.
    """

    years: int
    earlier: Tuple[EarlierWetYear, ...]
    low_hours: Optional[int]
    high_hours: Optional[int]
    band: Optional[UsualWetBand]


@dataclass(frozen=True)
class WetHoursToDate:
    """
    This water year's wet hours since Oct 1 against usual wet hours to
    date (#663). Every hour is judged by the one wet-hour helper
    (`lookout.core.wet_hours`), over whole station-local hours ending, as
    the Overview's windows do (`WetHours.through_ms`), at the start of the
    hour in progress.

    :param water_year: This water year, named by the year it ends in.
    :param first_day: Its Oct 1, "YYYY-MM-DD".
    :param through_ms: The span's end, exclusive: the start of the hour in
        progress.
    :param hours: Every hour from Oct 1 to `through_ms`.
    :param wet_hours: Its countable hours with at least one tip.
    :param countable_hours: Its countable hours.
    :param missing_hours: `hours` less `countable_hours`: never wet, never
        dry.
    :param usual: Usual wet hours to date; None when no earlier water year
        covers this date.
    """

    water_year: int
    first_day: str
    through_ms: int
    hours: int
    wet_hours: int
    countable_hours: int
    missing_hours: int
    usual: Optional[UsualWetHours]


WetModeName = Literal["wet", "dry"]
WetModeDecider = Literal["weather", "calendar"]


@dataclass(frozen=True)
class WetMode:
    """
    Today's wet mode or dry mode (GLOSSARY wet mode, #658): the rain
    surfaces tell how much of the time it has rained, or how long it has
    been dry. Replayed over the archive alone (`lookout.core.wet_mode`), so
    a rebuild gives the same mode; the site orders the mosaic by it.

    :param mode: "wet" or "dry".
    :param decided_by: "weather" (the wet share of the days before today)
        or "calendar" (fewer than half the last 14 days' hours countable:
        Nov 1 to Apr 30 is wet).
    """

    mode: WetModeName
    decided_by: WetModeDecider


@dataclass(frozen=True)
class TileTitles:
    """
    The title text of each tile whose title follows its mode or its data
    (GLOSSARY tile title, #647). The tile, its zoom heading and the sources
    footer read the same text. A tile not named here keeps its fixed name.

    :param wet_or_dry: The wet-or-dry tile: "Wet hours" in wet mode, "Dry
        spell" in dry mode.
    :param ten_days: The ten-day temperature tile, named by its number
        (`TemperatureContext.ten_day_highs`): "Highs over usual", "Highs
        under usual" or "Highs at usual"; "Gap in record" when a day the
        record covers is missing from the window, so a gap never reads as
        level; "Last 10 days" when there is nothing to compare. Added in
        version 4 (#665, ADR-0008).
    """

    wet_or_dry: str
    ten_days: str


FeatureKind = Literal["rain", "unusual", "dry_spell", "quiet"]
FeatureReading = Literal["temperature", "humidity", "pressure", "solar"]
FeatureDirection = Literal["above", "below"]
FeatureUnit = Literal["f", "pct", "inhg", "wm2"]


@dataclass(frozen=True)
class Feature:
    """
    The feature: what the Overview's feature tile shows and every widget's
    view follows, picked by the Feature Rule (ADR-0009,
    `lookout.snapshot.feature`).

    :param kind: The first rule that holds: "rain", "unusual", "dry_spell"
        or "quiet" (temperature, a usual day); or, while `held`, the kind
        kept from the last published feature.
    :param reading: For "unusual", the reading furthest out (or the held
        one): "temperature", "humidity", "pressure" or "solar"; else None.
    :param value: For "unusual", that reading's current value in `unit`;
        else None.
    :param unit: For "unusual", the value's unit: "f", "pct", "inhg" or
        "wm2"; else None.
    :param percentile: For "unusual", where the value sits among its usual
        readings at this hour, 0 to 100: the share below it, a reading equal
        to it counting half, rounded to a whole number. Computed this build,
        held or not. Outside 10 to 90 it stays outside when rounded; a held
        reading back inside the band still publishes its whole percentile,
        with `outside_usual` false. None for every kind but "unusual".
    :param event_start_ms: For "rain", the `start_ms` of the event the rule
        held on, the key of its `rain_events` row: the live event when one
        is live, else the newest ended event. None for every other kind.
    :param since_ms: When this subject (the kind, and for "unusual" the
        reading) was first chosen, the build time of that build: the hold
        counts from it.
    :param held: True when the rule picks a different subject this build
        and the hold keeps this one, chosen under 3 hours ago
        (`lookout.snapshot.feature.HOLD_HOURS`).
    :param outside_usual: For "unusual", whether `percentile` is outside 10
        to 90 this build: always True unless `held`, so a held reading back
        inside its usual band says so. None for every other kind.
    :param direction: For "unusual", the side of its usual band the reading
        was on when its subject was chosen: "above" or "below" (#584). A held
        reading keeps it, even after its percentile crosses 50. None for
        every other kind, and for a held reading published before the field
        (its side is not guessed).
    """

    kind: FeatureKind
    reading: Optional[FeatureReading]
    value: Optional[float]
    unit: Optional[FeatureUnit]
    percentile: Optional[int]
    event_start_ms: Optional[int]
    since_ms: int
    held: bool
    outside_usual: Optional[bool]
    direction: Optional[FeatureDirection] = None


@dataclass(frozen=True)
class TemperaturePeriod:
    """
    The temperature across one window: the Overview's range bars.

    Computed from the live-stitched readings over the window's counted days,
    only when its gap status allows (the five values are null for an invalid
    window; a prorated one is shown with a tilde, its readings those of the
    counted days).

    :param status: The window's gap status; `status.key` names it ("today",
        "yesterday", "7d", "30d", "90d", "365d").
    :param low: The lowest reading.
    :param q1: The 25th percentile of readings.
    :param q3: The 75th percentile of readings.
    :param high: The highest reading.
    :param readings: How many readings the values are over.
    :param position: Where the current temperature sits against the middle
        half: "above", "below" or "inside"; null when the window or the
        reading is unknown.
    """

    status: GapStatus
    low: Optional[float]
    q1: Optional[float]
    q3: Optional[float]
    high: Optional[float]
    readings: int
    position: Optional[Literal["above", "below", "inside"]]


@dataclass(frozen=True)
class TemperatureDay:
    """
    One day of the ten-day high-low list, against normal.

    Normal for a day is the median daily low and median daily high over the
    days within 7 either side of this date in earlier years, each year used
    only when that 15-day window's gap status allows.

    :param day: The station-local day, "YYYY-MM-DD".
    :param status: The day's own gap status; its low and high are null when
        invalid.
    :param low: The day's lowest reading (so far, for today).
    :param high: The day's highest reading.
    :param usual_low: The median daily low in earlier years; null with none.
    :param usual_high: The median daily high.
    :param usual_years: The earlier years it is over, newest first.
    :param usual_days: How many days it is over.
    """

    day: str
    status: GapStatus
    low: Optional[float]
    high: Optional[float]
    usual_low: Optional[float]
    usual_high: Optional[float]
    usual_years: Tuple[int, ...]
    usual_days: int


@dataclass(frozen=True)
class TenDayHighs:
    """
    The last ten days' highs against their usual highs (#540): the Last 10
    days tile's one number, such as "+5° highs over usual", decided here so
    the site only words it.

    :param delta_f: The mean of the ten-day list's highs minus the mean of
        their usual highs, over the paired days only, in whole degrees F,
        rounded half away from zero; a difference that rounds to zero is 0,
        never -0.
    :param days: How many days it is over: those with both a high and a
        usual high, 1 to 10.
    :param gap: Whether a day the record covers has no low or high (the
        days the tile's chart hatches). The tile then reads "Gap in record"
        and shows no number, so a gap never reads as level (#665). Added in
        version 4 (ADR-0008).
    """

    delta_f: int
    days: int
    gap: bool


@dataclass(frozen=True)
class NormalStrip:
    """
    One "now against normal" strip: the current value among past days.

    The past days are those within 7 either side of today's date in earlier
    years, each year used only when its 15-day window's gap status allows.
    A temperature dot is that day's mean at this local hour; a rain dot is
    that day's rain by this time of day, so "so far" compares like with like.

    :param kind: "temperature" or "rain".
    :param unit: "f" or "in".
    :param now: The current value (temperature, rain so far today).
    :param now_ms: When it was observed.
    :param values: One value per past day, ascending.
    :param below_pct: The whole percent of `values` strictly below `now`.
    :param equal_pct: The whole percent equal to `now` (rain ties at zero).
    :param above_pct: The whole percent strictly above `now`.
    :param years: The earlier years used, newest first.
    :param missing: "no_reading" or "no_comparison" when the strip cannot
        be drawn; else null.
    """

    kind: Literal["temperature", "rain"]
    unit: Literal["f", "in"]
    now: Optional[float]
    now_ms: Optional[int]
    values: Tuple[float, ...]
    below_pct: Optional[int]
    equal_pct: Optional[int]
    above_pct: Optional[int]
    years: Tuple[int, ...]
    missing: Optional[Literal["no_reading", "no_comparison"]]


@dataclass(frozen=True)
class UsualHour:
    """
    One station-local hour of the usual band.

    :param hour: The local wall-clock hour, 0 to 23. On a 25-hour day both
        1 am hours fall in hour 1; a 23-hour day adds nothing to hour 2.
    :param median: The median of the hour's readings over the band's days;
        null when there are none.
    :param q1: The 25th percentile, the middle half's low edge; null with
        no readings and always null for basis "median_only".
    :param q3: The 75th percentile, its high edge.
    :param readings: How many readings the values are over.
    """

    hour: int
    median: Optional[float]
    q1: Optional[float]
    q3: Optional[float]
    readings: int


UsualBasis = Literal["earlier_years", "recent_days", "median_only"]
"""Which days a usual band is over (see `UsualBand`)."""


@dataclass(frozen=True)
class UsualNow:
    """
    Now against the usual for this hour (#518): the Overview's one line,
    such as "+8° on usual for 2 pm", decided here so the site only words it.

    :param hour: The current reading's station-local hour, 0 to 23.
    :param delta_f: The current temperature minus this band's (today's)
        median for that hour, in whole degrees F, rounded half away from
        zero. Just after midnight a fresh reading from the evening before
        is still read against today's band, the one the hero draws.
    :param basis: The band's basis, so the line can say when the usual
        comes from recent days.
    """

    hour: int
    delta_f: int
    basis: UsualBasis


@dataclass(frozen=True)
class UsualBand:
    """
    What temperature usually does at each hour around today's date (#462).

    The basis is decided here, so the site labels the band without deciding
    anything (`lookout.snapshot.temperature.usual_window`):

    - "earlier_years": at least one earlier year's ±7-day window around
      today is comparable; the band is over every such year's counted days,
      and recent days are not used.
    - "recent_days": no earlier year, and 20 or more counted days before
      today; the band is over the counted days among the 14 before today.
    - "median_only": no earlier year, under 20 counted days before today;
      the same recent days, the median only.

    Today is never in its own band.

    :param basis: "earlier_years", "recent_days" or "median_only".
    :param unit: "f".
    :param years: The earlier years used, newest first; empty unless the
        basis is "earlier_years".
    :param days: N, how many counted days the band is over.
    :param hours: The 24 station-local hours, 0 to 23 in order.
    :param now_delta: Now against the usual for this hour; null when there
        is no current temperature, the reading is stale (the Feature Rule's
        freshness test, against the build's `now`), or the band has no
        median for its hour. Added after schema 3 shipped, so it is
        additive (ADR-0008).
    """

    basis: UsualBasis
    unit: Literal["f"]
    years: Tuple[int, ...]
    days: int
    hours: Tuple[UsualHour, ...]
    now_delta: Optional[UsualNow]


@dataclass(frozen=True)
class TemperatureContext:
    """
    The Overview's temperature context (#81).

    :param now: The current temperature (the range bars' now rule).
    :param now_ms: When it was observed.
    :param finding: The key of the window the headline places `now` in: the
        first of 30d, 7d, 90d, 365d, yesterday that can be compared; null
        when none can.
    :param periods: Today, yesterday, 7, 30, 90 and 365 days, in that order.
    :param ten_days: The last ten local days, oldest first, ending today.
    :param ten_day_years: Every earlier year the list's normal is over,
        newest first.
    :param ten_day_highs: The list's highs against their usual highs; null
        when no day has both a high and a usual high.
    :param strips: The temperature strip, then the rain strip.
    :param usual_band: Today's usual band by station-local hour, which the
        Overview hero draws today against.
    :param full_history: The Full history window (#463), keyed
        "full_history": the archive's first station-local day through today,
        its range read like any period's (null values when its gap status is
        invalid); null for an empty archive. Kept out of `periods`, which
        holds the standard windows.
    """

    now: Optional[float]
    now_ms: Optional[int]
    finding: Optional[str]
    periods: Tuple[TemperaturePeriod, ...]
    ten_days: Tuple[TemperatureDay, ...]
    ten_day_years: Tuple[int, ...]
    ten_day_highs: Optional[TenDayHighs]
    strips: Tuple[NormalStrip, ...]
    usual_band: UsualBand
    full_history: Optional[TemperaturePeriod]


@dataclass(frozen=True)
class RainEventRow:
    """
    One Event Catalog event, as the Rain Events tab lists it.

    An event is keyed by `start_ms`, not its catalog `event_id`: the catalog
    mints a new id for an ongoing event on every run, but its start (the
    first reading with event rain) never moves. The curve file and the
    page's `?event=` link both use the start.

    :param start_ms: When it started; its key.
    :param end_ms: Its last reading with event rain; the newest observation
        while it is live.
    :param duration_minutes: From start to end.
    :param total_in: Its rain: the live `eventrainin` while it is live.
    :param peak_rate_in_hr: Its highest rate between 5-minute readings.
    :param category: "sprinkle", "shower", "rain" or "storm", from its total
        and peak rate (`lookout.core.event_category`); the list hides
        sprinkles by default.
    :param quality: The catalog's rating: "excellent", "good", "fair",
        "poor", or "invalid" when the archive has no data in its range.
    :param completeness_pct: Readings present against expected, 0-100.
    :param max_gap_minutes: Its longest gap over 10 minutes; 0 for none.
    :param water_year: The water year it started in (named by its end).
    :param rank: Its place by total among every listed event, 1 the wettest.
    :param live: It is the snapshot's `active_rain_event`: the one "it is
        raining now" decision, which the hero reads too (open in the Event
        Catalog and the live reading still reporting event rain).
    :param has_curve: The archive holds readings in its range, so it has a
        curve; False shows totals only ("n/a: gap in record").
    """

    start_ms: int
    end_ms: int
    duration_minutes: float
    total_in: float
    peak_rate_in_hr: Optional[float]
    category: str
    quality: str
    completeness_pct: Optional[float]
    max_gap_minutes: Optional[float]
    water_year: int
    rank: int
    live: bool
    has_curve: bool


@dataclass(frozen=True)
class EventStats:
    """
    The summary metrics over a set of events (`summarize_events`).

    :param count: How many.
    :param total_in: Their totals added up: rain in events only, not the
        rain over a window. Rain outside any cataloged event (a shower under
        the catalog's minimum) is not in it, and an event counts whole in
        the water year it started in, so it can differ from
        `RainTab.water_years`, the water year's rain. It is not gap-judged:
        it sums the events listed, and a gap's missed events are missing
        from the list too.
    :param median_in: Their median total; None for no events.
    :param mean_duration_minutes: Their mean duration; None for no events.
    """

    count: int
    total_in: float
    median_in: Optional[float]
    mean_duration_minutes: Optional[float]


@dataclass(frozen=True)
class EventSeason:
    """
    The events that started in one water year, summarised.

    `stats` is an events-only sum (see `EventStats.total_in`): the listed
    events added up, never a window total, so it is not gap-judged and not
    made null. `status` beside it says whether the record over that water
    year is whole, so the sum is never read as the year's rain without it
    (#147).

    :param water_year: The water year, named by the year it ends in.
    :param stats: Its events' summary metrics.
    :param status: The water year's rain gap status, keyed
        "water_year_<year>": the same as its `RainTab.water_years` curve's
        (Oct 1 to Sep 30, or to today), and always sent, also for a year the
        archive does not reach (`CountedDays.rain.water_year_status`, #156).
    """

    water_year: int
    stats: EventStats
    status: GapStatus


@dataclass(frozen=True)
class EventCurve:
    """
    One event's time series, for its accumulation and rate charts.

    Parallel arrays, one entry per archive reading in the event, oldest
    first. A reading that follows a gap of more than 10 minutes has its gap
    length in `gap_minutes` and no rate: the rate across a gap is not known.

    A completed event's curve is published once, as its own document
    (`EventCurve.document`, key from `lookout.snapshot.curves.curve_key`);
    the curve of the live event (`Snapshot.active_rain_event`) rides in the
    snapshot (`RainEvents.open_curve`).

    :param start_ms: The event's start; its key.
    :param end_ms: Its end, or the newest reading while it is open.
    :param t_ms: Each reading's time.
    :param event_in: The event rain so far at each reading (`eventrainin`).
    :param rate_in_hr: The rain rate since the previous reading, None after
        a gap.
    :param gap_minutes: The gap before the reading when over 10 minutes,
        else None.
    """

    start_ms: int
    end_ms: int
    t_ms: Tuple[int, ...]
    event_in: Tuple[Optional[float], ...]
    rate_in_hr: Tuple[Optional[float], ...]
    gap_minutes: Tuple[Optional[float], ...]

    def document(self, station: "Station") -> Dict[str, Any]:
        """
        The curve file: `snapshot/<MAC>.events/<start_ms>.json`.

        :param station: The station the event belongs to.
        :return: A JSON-ready dict, headed like the snapshot documents.
        """
        return _document(
            "event_curve", {"station": station.published(), **asdict(self)}
        )


@dataclass(frozen=True)
class EventCounts:
    """
    The Rain Events page's headline: "10 events this water year · 3 in the
    last 7 days" (#666).

    Both count Event Catalog events by their start, the live one included,
    as `EventSeason` does: an event counts whole in the water year it
    started in, so the recent count is part of the water year's unless the
    water year turned within the 7 days.

    :param water_year: The build time's water year, named by its end.
    :param events: The events that started in it: its season's `stats.count`,
        and 0 before its first.
    :param last_7_days: The events that started in the 7 days (168 h)
        before the build time.
    """

    water_year: int
    events: int
    last_7_days: int


@dataclass(frozen=True)
class ScatterYear:
    """
    One water year's row of the Rain Events scatter (#666): its completed
    events, newest first, as parallel arrays.

    From the Event Catalog only: the live event is no point, and a point's
    total and category are the catalog's (a live row's are the live
    reading's).

    :param water_year: The water year, named by its end.
    :param start_ms: Each event's start; its key.
    :param total_in: Each event's catalog total, to 0.01 in.
    :param category: Each event's category (`lookout.core.event_category`),
        from its catalog total and peak rate: the dot's size.
    """

    water_year: int
    start_ms: Tuple[int, ...]
    total_in: Tuple[float, ...]
    category: Tuple[str, ...]


@dataclass(frozen=True)
class RainEvents:
    """
    The Rain Events tab: the Event Catalog's events and their summaries.

    :param events: Every event, newest first.
    :param all_time: The summary over every event.
    :param seasons: The summary per water year, newest first.
    :param open_curve: The curve of the live event, the snapshot's
        `active_rain_event` (open in the Event Catalog and still reporting
        event rain), live stitched; its curve file is written only once the
        catalog closes it. None when no event is live, even while the catalog
        still holds one open (#147): that event's file follows its close.
    :param counts: The page's headline counts (#666).
    :param scatter: The scatter's rows, newest first: this water year and
        the three before it, back to the catalog's oldest event's water year,
        a year with no events an empty row. Empty with no catalog.
    """

    events: Tuple[RainEventRow, ...]
    all_time: EventStats
    seasons: Tuple[EventSeason, ...]
    open_curve: Optional[EventCurve]
    counts: EventCounts
    scatter: Tuple[ScatterYear, ...]


@dataclass(frozen=True)
class RainWindow:
    """
    The rain over one standard window: an archive sum with today's live
    total in it (`lookout.snapshot.rain_tab`).

    :param key: The window, as `Gaps.windows` names it ("today", "7d",
        "water_year", ...).
    :param status: Its rain gap status (`days.CountedDays.rain`): the
        `Gaps.windows` status with the same key, except that a day whose rain
        counter has no reading is missing here, so its rain is never read as
        0. Show the total by this status, not the archive's.
    :param total_in: Its rain; prorated when its status is; None when invalid.
    """

    key: str
    status: GapStatus
    total_in: Optional[float]


@dataclass(frozen=True)
class RainHour:
    """
    One station-local hour's rain.

    :param day: The day.
    :param hour: The hour it starts, 0 to 23 local.
    :param rain_in: The rain that fell in it.
    """

    day: str
    hour: int
    rain_in: float


@dataclass(frozen=True)
class RainDay:
    """
    One station-local day's rain.

    :param day: The day.
    :param rain_in: Its total.
    """

    day: str
    rain_in: float


@dataclass(frozen=True)
class RecentRain:
    """
    Daily and hourly rain over the days of one standard window, for the
    Rain tab's daily bars and its accumulation heatmap.

    Per-day tuples are parallel, oldest first, from `first_day`. A day that
    cannot be counted (its one-day gap status is invalid) has a None total,
    its reason, and 24 None hours. Today's total is the live one.

    :param window: The standard window the days are ("90d"); its gap status
        and its total are the ones with that key.
    :param first_day: The first day.
    :param rain_in: Each day's total.
    :param reason: Why a day cannot be counted, None when it can.
    :param hourly_in: Each day's 24 local hours: the rain in each, None when
        it is not known: an hour still to come today, or one with no rain
        counter reading in the archive (#147; never 0). A day's known hours
        add up to its total, to rounding; rain counted during a missing hour
        lands in the next known one.
    :param first_hour_to_come: Why a null hour is null, decided once: on the
        last day (today), a null hour from this one on is still to come,
        after the build hour; 24 when none is. Every other null hour of a
        counted day has no readings in the record (#156).
    :param wettest_hour: The hour with the most rain; None when the window is
        invalid or dry.
    """

    window: str
    first_day: str
    rain_in: Tuple[Optional[float], ...]
    reason: Tuple[Optional[GapReason], ...]
    hourly_in: Tuple[Tuple[Optional[float], ...], ...]
    first_hour_to_come: int
    wettest_hour: Optional[RainHour]


@dataclass(frozen=True)
class DrySpell:
    """
    A run of dry days with a rain day on each side.

    :param first_day: Its first dry day.
    :param last_day: Its last dry day.
    :param days: How many days it ran.
    """

    first_day: str
    last_day: str
    days: int


@dataclass(frozen=True)
class DrySpells:
    """
    Dry spells and rain days in the record, for the Rain tab.

    A rain day has at least 0.01 in. Spells with a day not in the record are
    left out, so a missing day is never read as dry. The days since it last
    rained and the usual dry spell are `Snapshot.dry_spell`'s, so the
    Overview and the Rain tab show one number.

    :param longest: The longest completed dry spell in the record.
    :param water_year_rain_days: Rain days this water year; prorated when
        its status is; None when invalid.
    :param water_year_wettest: The wettest day this water year; None when
        the water year is invalid or dry.
    """

    longest: Optional[DrySpell]
    water_year_rain_days: Optional[float]
    water_year_wettest: Optional[RainDay]


@dataclass(frozen=True)
class WaterYearCurve:
    """
    One water year's cumulative rain, day by day from Oct 1.

    Place `i` is the day `i` days after Oct 1, with Feb 29 folded into
    Feb 28 (`lookout.core.rainfall_analysis.water_year_day_index`), so every
    year has the same 365 places. Each value is the window from Oct 1 to
    that day, through the gap rules: prorated when that window is, None when
    it is invalid.

    :param water_year: Named by the year it ends in.
    :param first_day: Its Oct 1.
    :param cumulative_in: The rain from Oct 1 through each day so far.
    :param prorated: Whether each value is prorated (≈).
    :param status: The gap status of the whole year so far.
    :param total_in: The rain over the whole year so far: the last value.
    :param to_date_in: The value at `RainTab.day_index`, the place of today,
        so years compare to the same date; None when it is invalid or the
        year has not reached it.
    :param reason: Why each place's day is not in the record for rain, the
        rain day kind's reason as `RecentRain.reason` gives it ("gap",
        "before_archive", ...); None for a counted day (#662). Feb 29 folds
        into Feb 28's place, missing when either day is. A version 4
        addition (ADR-0008): the site reads it as absent from an older
        snapshot.
    """

    water_year: int
    first_day: str
    cumulative_in: Tuple[Optional[float], ...]
    prorated: Tuple[bool, ...]
    status: GapStatus
    total_in: Optional[float]
    to_date_in: Optional[float]
    reason: Tuple[Optional[GapReason], ...]


Verdict = Literal["wetter", "drier", "about the same"]


@dataclass(frozen=True)
class UsualToDate:
    """
    This water year's rain to date against the usual rain to date (#539).

    The usual is the median, over the earlier water years whose curve has a
    value at `RainTab.day_index` (`WaterYearCurve.to_date_in`: the window
    from Oct 1 to this date is valid or prorated) and that cover this date
    (`UsualWetHours.earlier`: at least half their hours from Oct 1 to this
    date countable, #647), of that value. An even count of years takes the
    mean of the middle two.

    :param usual_in: The usual rain by this date.
    :param years: How many earlier water years the usual rests on; at least 1.
    :param percent: This year's `to_date_in` as a percent of `usual_in`,
        rounded to a whole percent; None when this year's value is None or
        the usual is 0.
    :param verdict: The water year's verdict (#640): "about the same" when
        `percent` is within 15 of 100, else "wetter" or "drier"; read from
        the published percent, so the two never disagree. Against a usual
        of 0, any rain is "wetter" and none "about the same". None when this
        year's value is None. Absent (None) from a snapshot written before
        R1 of #647.
    :param water_years: The earlier water years the usual rests on, oldest
        first, so a finding can name them; `years` of them. Empty in a
        snapshot written before R1 of #647.
    """

    usual_in: float
    years: int
    percent: Optional[int]
    verdict: Optional[Verdict] = None
    water_years: Tuple[int, ...] = ()


StripMark = Literal["above usual range", "below usual range"]
StripBand = Literal["percentile", "range"]


@dataclass(frozen=True)
class EarlierWindowRain:
    """
    One earlier year's rain over the same window (#640).

    :param last_day: That window's last day, "YYYY-MM-DD": this window's,
        a whole number of years back (Feb 29 as Feb 28).
    :param rain_in: Its rain; prorated when its window is.
    """

    last_day: str
    rain_in: float


@dataclass(frozen=True)
class StripWindow:
    """
    One window of the Rain tab's window strip (#640, spec #647): its rain
    against its usual range from the same window in earlier years.

    An earlier year counts when its window is valid or prorated by the gap
    rules; the water year's counts exactly when `UsualToDate` does. With 3
    or more such years the range is their 25th to 75th percentile; with 1
    or 2 it spans their plain values.

    :param key: The window, as `RainTab.windows` names it.
    :param rain_in: Its rain, `RainWindow.total_in`; None when invalid.
    :param years: N, the earlier years the range rests on.
    :param earlier: Each of those years' rain, oldest first.
    :param low_in: The range's low end; None with no earlier year.
    :param high_in: The range's high end; None with no earlier year.
    :param band: What the site calls the range: "percentile" from 4 years,
        "range" (of N earlier years) at 3; None below 3, the plain values.
    :param mark: "above usual range", "below usual range" or None, by
        GLOSSARY "usual range": words distinct from the verdict's.
    """

    key: str
    rain_in: Optional[float]
    years: int
    earlier: Tuple[EarlierWindowRain, ...]
    low_in: Optional[float]
    high_in: Optional[float]
    band: Optional[StripBand]
    mark: Optional[StripMark]


@dataclass(frozen=True)
class RainTab:
    """
    Everything the Rain tab shows (`lookout.snapshot.rain_tab`). Every rain
    total is an archive sum with today's live total stitched in.

    :param windows: The rain over each standard window, in `Gaps.windows`
        order.
    :param recent: Daily and hourly rain over the last 90 days.
    :param dry_spells: The current dry spell against the record.
    :param day_index: Today's place in the water-year curves.
    :param water_years: Every water year the archive reaches, oldest first.
    :param usual_to_date: This water year's rain to date against the usual,
        with its verdict; None when no earlier water year both has a value
        at `day_index` and covers this date.
    :param wet_hours_to_date: Wet hours since Oct 1 against usual wet hours
        to date (`lookout.snapshot.wet_hours.wet_hours_to_date`, #663).
    :param window_strip: Each window's rain against its usual range, in
        `windows` order (#640); empty in a snapshot written before R1.
    """

    windows: Tuple[RainWindow, ...]
    recent: RecentRain
    dry_spells: DrySpells
    day_index: int
    water_years: Tuple[WaterYearCurve, ...]
    usual_to_date: Optional[UsualToDate]
    wet_hours_to_date: Optional[WetHoursToDate] = None
    window_strip: Tuple[StripWindow, ...] = ()


@dataclass(frozen=True)
class AlmanacMonth:
    """
    One calendar month's rain in the almanac grid (`lookout.snapshot.almanac`).

    :param status: The month's gap status, keyed "YYYY-MM"; the current month
        is invalid, "in_progress", until its last day has ended.
    :param rain_in: Its rain; prorated when its status is; None when invalid.
    :param to_date: For the current month only, the window from its first
        day to today; None for every other month.
    :param to_date_in: The rain over `to_date`, live today included; None
        when that window is invalid or there is none.
    """

    status: GapStatus
    rain_in: Optional[float]
    to_date: Optional[GapStatus]
    to_date_in: Optional[float]


@dataclass(frozen=True)
class AlmanacYear:
    """
    One water year's row of the almanac grid: Oct through Sep.

    :param water_year: Named by the year it ends in (GLOSSARY.md).
    :param months: Twelve months, Oct first; None for a month not begun.
    :param season: The whole water year, Oct 1 to Sep 30, keyed
        "water_year_<year>"; invalid, "in_progress", while it runs.
    :param season_in: Its rain; None when invalid. The current season's
        rain so far is `Almanac.rolling`'s "water_year" window.
    """

    water_year: int
    months: Tuple[Optional[AlmanacMonth], ...]
    season: GapStatus
    season_in: Optional[float]


@dataclass(frozen=True)
class RollingYear:
    """
    One year's rain over a rolling window ending on today's date that year.

    :param year: The calendar year the window ends in: the table's column.
    :param status: The window's rain gap status. The current year's is the
        `RainTab.windows` status with the same key.
    :param rain_in: Its rain; prorated when its status is; None when invalid.
    :param water_year: The water year the window ends in; the season row
        ("water_year", since Oct 1) is named by it, not by `year`, which is
        one behind from Oct through Dec (#147).
    """

    year: int
    status: GapStatus
    rain_in: Optional[float]
    water_year: int


@dataclass(frozen=True)
class RollingWindow:
    """
    One row of the rolling-window rain table.

    :param key: "7d", "30d", "90d", "365d" or "water_year" (since Oct 1).
    :param years: The window ending today, then the same window ending on
        the same date in each earlier year the archive reaches, newest first.
    """

    key: str
    years: Tuple[RollingYear, ...]


@dataclass(frozen=True)
class GridFinding:
    """
    Which month leads the almanac grid's finding, and which earlier months
    it is set against; the site words it, the grid's cells hold the rain.

    :param month: The leading month's status key, "YYYY-MM": the newest
        month with rain, found by walking the rows newest first and each
        row from September back to October.
    :param earlier: The same calendar month's status keys in older rows
        that have rain, newest first, at most three.
    """

    month: str
    earlier: Tuple[str, ...]


@dataclass(frozen=True)
class Almanac:
    """
    The Overview's almanac grid and rolling-window rain table (#82). Every
    total is an archive sum with today's live total stitched in.

    :param years: Water-year rows, newest first.
    :param rolling: The rolling windows, shortest first, the season last.
    :param grid_finding: The grid's finding; None when no month has rain
        to lead with.
    """

    years: Tuple[AlmanacYear, ...]
    rolling: Tuple[RollingWindow, ...]
    grid_finding: Optional[GridFinding]


@dataclass(frozen=True)
class SolarWindow:
    """
    The solar energy over one standard window.

    :param key: The window's key in `Gaps.windows`.
    :param energy_kwh_m2: kWh per m² from the energy catalog, prorated when
        the window is; None when it is invalid.
    :param status: Its gap status for solar: the archive's, with any day the
        energy catalog lacks judged missing too (#123).
    """

    key: str
    energy_kwh_m2: Optional[float]
    status: GapStatus


@dataclass(frozen=True)
class SolarDays:
    """
    Each day's solar energy, from the archive's first day through today.

    Tuples are parallel, oldest first, from `first_day`. A day that cannot be
    counted has a None total and its reason; today's is the energy so far.

    :param first_day: The archive's first day.
    :param energy_kwh_m2: Each day's kWh per m².
    :param reason: Why a day cannot be counted, None when it can.
    """

    first_day: str
    energy_kwh_m2: Tuple[Optional[float], ...]
    reason: Tuple[Optional[GapReason], ...]


@dataclass(frozen=True)
class SolarMonth:
    """
    One month's solar energy.

    :param key: "YYYY-MM", its key in `Gaps.months`.
    :param energy_kwh_m2: kWh per m², prorated when the month is; None when
        it is invalid (the month under way is).
    :param status: Its gap status for solar, as `SolarWindow.status`.
    :param to_date_kwh_m2: For the month under way only: the energy measured
        so far, today included, under the same counted-days and prorate
        rules; None on every other month.
    :param projected_kwh_m2: For the month under way only: the projected
        full-month total from its completed days; None on every other month,
        on the month's first day, and when it cannot be projected.
    :param projection: How `projected_kwh_m2` was made: "past_years" (this
        month's days so far scaled by past years' full-month to same-days
        ratio) or "days_elapsed" (scaled by days in month over days so far);
        None when there is no projection.
    """

    key: str
    energy_kwh_m2: Optional[float]
    status: GapStatus
    to_date_kwh_m2: Optional[float] = None
    projected_kwh_m2: Optional[float] = None
    projection: Optional[Literal["past_years", "days_elapsed"]] = None


@dataclass(frozen=True)
class SolarRecent:
    """
    Each recent day's energy, 15 minutes at a time, for picking a day.

    :param window: The standard window the days are ("90d").
    :param first_day: The first day.
    :param slot_minutes: The slot length, 15.
    :param energy_wh_m2: Each day's slots by local clock, midnight first
        (96: on a daylight-saving day the missing hour is None and the
        repeated one is summed). A day that cannot be counted, a slot the
        catalog has no period for, and a slot still to come are None.
    """

    window: str
    first_day: str
    slot_minutes: int
    energy_wh_m2: Tuple[Tuple[Optional[float], ...], ...]


@dataclass(frozen=True)
class SolarTrace:
    """
    The 24-hour view: the solar trace up to the newest observation, over
    the usual range for each time of day.

    Slot `i` starts `i * step_minutes` after `start_ms`; the last slot is
    the newest observation's, so it holds the live reading. A slot with no
    reading (a gap, or the span only the live reading covers) is None. The
    usual tuples are parallel to `solar_wm2`.

    :param start_ms: The first slot.
    :param step_minutes: The slot length, 5 (a duration, so not an `_ms`
        field: those are epoch times).
    :param solar_wm2: Each slot's solar radiation.
    :param usual: The gap status of the comparison days: the 30 before today.
    :param usual_low_wm2: The 25th percentile at each slot's time of day over
        the comparison days; None when `usual` is invalid.
    :param usual_median_wm2: The median, likewise.
    :param usual_high_wm2: The 75th percentile, likewise.
    :param energy: The gap status of yesterday and today, the days the 24
        hours reach.
    :param energy_kwh_m2: The energy over the 24 hours, from the catalog;
        None when `energy` is invalid.
    :param previous_kwh_m2: The energy over the 24 hours before; None when
        the days they reach cannot all be counted.
    """

    start_ms: int
    step_minutes: int
    solar_wm2: Tuple[Optional[float], ...]
    usual: GapStatus
    usual_low_wm2: Optional[Tuple[Optional[float], ...]]
    usual_median_wm2: Optional[Tuple[Optional[float], ...]]
    usual_high_wm2: Optional[Tuple[Optional[float], ...]]
    energy: GapStatus
    energy_kwh_m2: Optional[float]
    previous_kwh_m2: Optional[float]


@dataclass(frozen=True)
class SolarTab:
    """
    Everything the Solar tab shows (`lookout.snapshot.solar`), from the
    energy catalog and, for the 24-hour view, the live-stitched history.

    :param windows: The energy over each standard window but the water year.
    :param days: Every day's energy, for the daily bars and day heatmaps.
    :param months: Every month's energy, for the year-by-month heatmap.
    :param recent: The last 90 days, 15 minutes at a time.
    :param last_24h: The 24-hour view, or None without an observation.
    """

    windows: Tuple[SolarWindow, ...]
    days: SolarDays
    months: Tuple[SolarMonth, ...]
    recent: SolarRecent
    last_24h: Optional[SolarTrace]


CatalogName = Literal["events", "energy"]


MoonPhase = Literal[
    "new",
    "waxing crescent",
    "first quarter",
    "waxing gibbous",
    "full",
    "waning gibbous",
    "last quarter",
    "waning crescent",
]


@dataclass(frozen=True)
class SunMoon:
    """
    The sun and moon for the station-local day (`lookout.snapshot.sun_moon`).

    Absent (None on the snapshot) when the station has no coordinates.

    :param sunrise_ms: Today's sunrise, on the station-local day.
    :param sunset_ms: Today's sunset, on the station-local day.
    :param daylight_minutes: Sunrise to sunset, in whole minutes.
    :param daylight_change_minutes: Today's daylight against yesterday's,
        signed: positive while days lengthen, negative while they shorten.
    :param moon_phase: The named phase of the moon today.
    :param moon_illumination_pct: The lit share of the moon's disc, 0 to 100.
    :param days_to_full_moon: Whole days to the next full moon; 0 on a full
        moon day.
    """

    sunrise_ms: int
    sunset_ms: int
    daylight_minutes: int
    daylight_change_minutes: int
    moon_phase: MoonPhase
    moon_illumination_pct: int
    days_to_full_moon: int


@dataclass(frozen=True)
class StaleCatalog:
    """
    A catalog this run could not bring up to date (#118).

    The run caught the catalog's update error, logged it and built the
    snapshot from the last good catalog in storage; the site shows that
    catalog's figures as old.

    :param catalog: "events" (the Event Catalog, the Rain Events tab) or
        "energy" (the energy catalog, the Solar tab).
    :param as_of_ms: The newest time the last good catalog covers: its
        latest event end or energy period end. None when none is stored.
    """

    catalog: CatalogName
    as_of_ms: Optional[int]


@dataclass(frozen=True)
class DepthComparison:
    """
    One comparison's record depth (#463): whether the record supports it.

    :param key: The comparison: a standard window ("today", "yesterday",
        "7d", "30d", "90d", "365d", "water_year", as `Gaps.windows` keys
        them), "earlier_year" (today's date in an earlier year, ±7 days: the
        usual band's earlier years, the strips, the ten-day usual and the
        almanac's earlier-year columns) or "full_history".
    :param shown: Whether the record covers it. A window's is its gap
        status's `shown`.
    :param unlocks_on: The station-local date, "YYYY-MM-DD", it is first
        shown; null when it is shown already or the archive is empty.
    """

    key: str
    shown: bool
    unlocks_on: Optional[str]


@dataclass(frozen=True)
class DepthTile:
    """
    Whether one Overview tile has the record it needs (#463).

    :param key: The tile: "temperature", "rain", "last_10_days",
        "dry_spell", "wind", "pressure", "humidity", "sun", "daylight" or
        "inside".
    :param needs: The comparison it needs (a `DepthComparison.key`); null
        for a tile that needs no record (daylight, inside).
    :param shown: Whether it is shown: its comparison is. Inside is shown
        while the station has a current indoor sensor (#466), whatever the
        record's depth.
    """

    key: str
    needs: Optional[str]
    shown: bool


@dataclass(frozen=True)
class NextUnlock:
    """
    The comparison the record unlocks next (#463).

    :param key: Its `DepthComparison.key`.
    :param date: The station-local date, "YYYY-MM-DD", it is first shown.
    """

    key: str
    date: str


@dataclass(frozen=True)
class RecordDepth:
    """
    How deep the station's record is, and what that shows (#463).

    The site hides a window row, a tile or an almanac column the record does
    not support and prints one next-unlock line instead of hatched rows
    (`lookout.snapshot.depth`).

    :param first_day: The archive's first station-local day; null when it
        is empty.
    :param days: Station-local days from `first_day` through today; 0 when
        empty.
    :param comparisons: Each comparison, the standard windows first, then
        "earlier_year" and "full_history".
    :param tiles: Each Overview tile in the mosaic's order, Inside last.
    :param next_unlock: The comparison not yet shown that unlocks first;
        null when every comparison is shown or the archive is empty.
    """

    first_day: Optional[str]
    days: int
    comparisons: Tuple[DepthComparison, ...]
    tiles: Tuple[DepthTile, ...]
    next_unlock: Optional[NextUnlock]


@dataclass(frozen=True)
class WindBin:
    """
    One of the wind rose's 16 direction bins (#465).

    Directions are where the wind blows from, in degrees clockwise from
    north. A bin holds readings from `from_deg` up to, not including,
    `to_deg`; the N bin wraps through 0.

    :param direction: Its compass point: "N", "NNE", ... "NNW".
    :param centre_deg: Its centre: 0, 22.5, ... 337.5.
    :param from_deg: Its first degree, inclusive (348.75 for N).
    :param to_deg: Its last degree, exclusive (11.25 for N).
    :param readings: How many windy readings came from it.
    :param average_mph: Their average wind speed (`windspeedmph`), to one
        decimal; null with no readings.
    :param gust_mph: Their highest gust (`windgustmph`); null with none.
    """

    direction: str
    centre_deg: float
    from_deg: float
    to_deg: float
    readings: int
    average_mph: Optional[float]
    gust_mph: Optional[float]


@dataclass(frozen=True)
class WindPoint:
    """
    One of the wind rose's 8 compass points (#465): 45° centred on it.

    :param direction: "N", "NE", "E", "SE", "S", "SW", "W" or "NW".
    :param centre_deg: Its centre: 0, 45, ... 315.
    :param readings: How many windy readings came from it.
    :param share_pct: Their share of the window's windy readings, as a whole
        percent; null when the window has no windy reading or is invalid.
        Rounded each on its own, so the eight may not sum to exactly 100.
    """

    direction: str
    centre_deg: float
    readings: int
    share_pct: Optional[int]


@dataclass(frozen=True)
class WindRoseWindow:
    """
    The wind rose over one window back from the build time (#465).

    A reading is calm when its speed is under `WindRose.calm_below_mph` or
    it has no direction; every other reading with a speed is windy. Calm
    readings have no direction, so they are left out of the bins and
    points and counted only in the calm share.

    :param key: "24h", "7d" or "30d": the window's name. Find a window by
        this key, not by `status.key`, which differs ("wind_7d").
    :param hours: Its span: the readings after the build time minus this
        many hours, through the build time.
    :param status: The gap status of the station-local days it touches,
        keyed "wind_" + `key` ("wind_7d"): 168 h touches 8 local days, so it
        is not the standard "7d" window. `status.shown` says whether the
        record covers it.
        Every value below is null, and every count 0, when it is invalid.
    :param readings: How many readings with a wind speed it holds.
    :param calm_readings: How many of them are calm.
    :param calm_pct: The calm share of `readings`, as a whole percent; null
        with no readings.
    :param bins: The 16 direction bins, clockwise from N.
    :param points: The 8 compass points, clockwise from N.
    """

    key: str
    hours: int
    status: GapStatus
    readings: int
    calm_readings: int
    calm_pct: Optional[int]
    bins: Tuple[WindBin, ...]
    points: Tuple[WindPoint, ...]


@dataclass(frozen=True)
class WindRose:
    """
    Where the wind comes from, over 24 h, 7 days and 30 days (#465).

    Built by `lookout.snapshot.wind`, from the live-stitched readings.

    :param calm_below_mph: The calm threshold: a reading under this speed is
        calm (Beaufort force 0).
    :param windows: The windows, shortest first.
    """

    calm_below_mph: float
    windows: Tuple[WindRoseWindow, ...]


@dataclass(frozen=True)
class IndoorTrace:
    """
    An indoor sensor's last 24 hours as hourly means (#466).

    Slot `i` covers `start_ms + i * slot_minutes` minutes up to the next
    slot; the last slot is the hour holding the history's newest reading.

    :param start_ms: When the first slot starts.
    :param slot_minutes: Each slot's length: 60.
    :param temperature_f: The mean temperature in each slot, to one decimal;
        null for a slot with no reading.
    """

    start_ms: int
    slot_minutes: int
    temperature_f: Tuple[Optional[float], ...]


@dataclass(frozen=True)
class OutdoorTrace:
    """
    The outdoor pressure and humidity over the last 24 hours, hourly (#554).

    The Pressure and Humidity tiles' mini charts. The slots are the indoor
    traces' (`IndoorTrace`): slot `i` covers `start_ms + i * slot_minutes`
    minutes up to the next slot, and the last is the hour holding the
    history's newest reading (`lookout.snapshot.trace`).

    :param start_ms: When the first slot starts.
    :param slot_minutes: Each slot's length: 60.
    :param pressure_inhg: The mean relative pressure (`baromrelin`) in each
        slot, to two decimals; null for a slot with no reading.
    :param humidity_pct: The mean outdoor humidity (`humidity`) in each
        slot, to whole percent; null for a slot with no reading.
    """

    start_ms: int
    slot_minutes: int
    pressure_inhg: Tuple[Optional[float], ...]
    humidity_pct: Tuple[Optional[float], ...]


@dataclass(frozen=True)
class IndoorSensor:
    """
    One indoor sensor still reporting (#466): the console or a numbered one.

    A sensor is current while its temperature has a reading in the last 24
    hours of the history, measured back from the newest reading
    (`lookout.snapshot.indoor`).

    :param key: "in" for the console (`tempinf`, `humidityin`), else the
        sensor's number as text ("1" for `temp1f`, `humidity1`).
    :param name: The name the site prints: "Console", "Sensor 1", ...
    :param temperature_f: Its newest temperature in that window, to one
        decimal.
    :param humidity_pct: Its newest humidity in that window; null when it
        reports none.
    :param observed_at_ms: When its newest temperature was read.
    :param trace: Its last 24 hours, hourly.
    """

    key: str
    name: str
    temperature_f: float
    humidity_pct: Optional[float]
    observed_at_ms: int
    trace: IndoorTrace


@dataclass(frozen=True)
class BatteryFlag:
    """
    One sensor's battery, while the sensor still reports it (#466).

    Ambient sends 1 for OK and 0 for low. A flag with no reading in the last
    24 hours of the history, or with any other value, is not listed
    (`lookout.snapshot.indoor`).

    :param key: The Ambient column: "battout", "battin", "batt1", ...
    :param name: The sensor's name the site prints: "Outdoor sensor",
        "Console", "Sensor 1", "Rain gauge", ...
    :param low: Whether the battery reads low.
    """

    key: str
    name: str
    low: bool


@dataclass(frozen=True)
class Snapshot:
    """
    Everything one refresh run publishes for one station.

    :param station: The station.
    :param built_at_ms: When the snapshot was built (the injected `now`).
    :param observed_at_ms: The newest observation: the live reading, or the
        archive's newest row when that is newer or there is no live reading.
    :param archive_newest_ms: The archive's newest row, so the site can name
        the lag and mark the span only the live reading covers.
    :param current: Current conditions.
    :param active_rain_event: The active rain event, or None.
    :param gaps: The gap status of each month and standard window.
    :param condition_ribbon: The 48-hour condition ribbon, or None without
        an observation.
    :param rain_events: The Rain Events tab's list and summaries.
    :param dry_spell: Days since it last rained and the usual dry spell; the
        one value the feature, the widget view and the Rain tab read.
    :param rain_now: Last rain and the now story (ADR-0011): the one value
        the Feature Rule's rain clause reads.
    :param rain_tab: The Rain tab's data.
    :param temperature_context: The Overview's temperature across periods,
        ten-day list and "now against normal" strips.
    :param almanac: The Overview's almanac grid and rolling-window tables.
    :param solar_tab: The Solar tab's data, or None without an energy
        catalog.
    :param sun_moon: The sun and moon today, or None when the station has
        no coordinates.
    :param feature: The feature, by the Feature Rule (ADR-0009, its rain
        clause per ADR-0011).
    :param widget_view: Which view a widget shows now: "rain_event",
        "dry_spell" or "temperature_ranges", the feature mapped
        (`lookout.snapshot.widget`).
    :param record_depth: The record's depth: what each comparison and tile shows
        and the next unlock (`lookout.snapshot.depth`).
    :param wind_rose: Where the wind comes from over 24 h, 7 days and 30
        days (`lookout.snapshot.wind`).
    :param indoor: Each indoor sensor still reporting, the console first,
        then by number; empty when the station has none
        (`lookout.snapshot.indoor`).
    :param battery_flags: Each sensor battery still reporting, OK or low,
        with the name the site prints (`lookout.snapshot.indoor`).
    :param outdoor_trace: The outdoor pressure and humidity over the last 24
        hours, hourly, for their tiles' mini charts; None without an
        observation (`lookout.snapshot.trace`).
    :param wet_hours: The wet hours over the last 7 and 30 days and the
        30-day strip (`lookout.snapshot.wet_hours`).
    :param wet_mode: Today's wet or dry mode and what decided it
        (`lookout.snapshot.wet_mode`).
    :param tile_titles: The title text of the tiles whose title follows
        their mode or data (`lookout.snapshot.wet_mode` for the wet-or-dry
        tile).
    :param stale_after_minutes: How old the newest observation is when the
        snapshot turns **stale** (GLOSSARY): this old or older. A reader
        counts the age on its own clock and takes the limit from here.
    :param stale_catalogs: The catalogs this run could not update and built
        from as last stored; empty on a normal run. `build_snapshot` never
        sets it: the refresh run does, after a caught catalog failure.
    """

    station: Station
    built_at_ms: int
    observed_at_ms: Optional[int]
    archive_newest_ms: Optional[int]
    current: SnapshotConditions
    active_rain_event: Optional[ActiveRainEvent]
    gaps: Gaps
    condition_ribbon: Optional[ConditionRibbon]
    rain_events: RainEvents
    dry_spell: DrySpellNow
    rain_now: RainNow
    rain_tab: RainTab
    temperature_context: TemperatureContext
    almanac: Almanac
    solar_tab: Optional[SolarTab]
    sun_moon: Optional[SunMoon]
    feature: Feature
    widget_view: WidgetView
    record_depth: RecordDepth
    wind_rose: WindRose
    indoor: Tuple[IndoorSensor, ...]
    battery_flags: Tuple[BatteryFlag, ...]
    outdoor_trace: Optional[OutdoorTrace]
    wet_hours: WetHours
    wet_mode: WetMode
    tile_titles: TileTitles
    stale_after_minutes: int
    stale_catalogs: Tuple[StaleCatalog, ...] = ()

    def dashboard(self) -> Dict[str, Any]:
        """
        The dashboard document: every field.

        :return: A JSON-ready dict.
        """
        return _document("dashboard", self._published())

    def context(self) -> Dict[str, Any]:
        """
        The context block: the fields `/current` serves with `lastData`.

        :return: A JSON-ready dict.
        """
        fields = self._published()
        return _document("context", {name: fields[name] for name in CONTEXT_FIELDS})

    def _published(self) -> Dict[str, Any]:
        """
        Every field as a dict, the station as published (no coordinates).

        :return: The fields.
        """
        return {**asdict(self), "station": self.station.published()}


def _document(kind: str, fields: Dict[str, Any]) -> Dict[str, Any]:
    """
    Head a snapshot document with its version and kind, JSON-ready.

    :param kind: "dashboard" or "context".
    :param fields: The snapshot fields it carries.
    :return: The document.
    """
    return _plain({"schema_version": SCHEMA_VERSION, "kind": kind, **fields})


def _plain(value: Any) -> Any:
    """
    Make a value JSON-ready: NaN to None, numpy scalars to Python ones.

    :param value: A dict, list or scalar.
    :return: The same shape with only JSON types.
    """
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
