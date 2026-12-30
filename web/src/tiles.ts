/**
 * The tile: the one block shape every tab's sections take (DESIGN.md "Tile",
 * "Source note", "Layout", spec #332).
 *
 * A tile runs kicker, finding, standfirst, chart or stats, then its folded
 * lines, ending with "Source". This module offers the parts and the grid
 * they sit in:
 *
 * - `SectionOptions`: how a section shared with a zoom draws there (no
 *   source note, its finding a level under the zoom panel's title).
 * - `TileSection`: what a tab declares per section, in its registry: its id,
 *   accessible name, kicker, column span, whether it belongs to a phone tab's
 *   fixed top, whether it is the now tile or a mosaic tile,
 *   whether this snapshot draws it, and its `render`.
 * - `renderTiles`: renders a registry into a tab panel as a `.tile-grid` of
 *   `.tile` hosts, each opening with its kicker. The grid's columns follow
 *   the page layout switch (`layout.ts`): one on a phone, two from 760px,
 *   four from 1180px; a tile spans its declared columns, at most two in the
 *   two-column grid. On a phone (DESIGN.md "The Phone First-Screen Rule",
 *   "The Finding Row") the fixed top and any section kept open render as
 *   tiles; every other section is a finding row, a native `details` sharing
 *   one group name per tab, grouped in one tile. Closed, a row is its kicker
 *   over its finding with a chevron; open, the rest of the section. The page
 *   keeps one row open at a time in script too, where a browser does not
 *   honour `details name=`.
 * - `tileFinding`: the tile's finding, its `h2` (an `h4` in a zoom panel),
 *   which a section's `render` appends first.
 * - `fold`: a closed native disclosure in Source type, a 32px target.
 * - `sourceNote`: the folded source: closed, "Source · <what>, archived
 *   <time>", with a hatched chip (one per reason) when the archive lags the
 *   live reading by more than the stale limit or a gap hides part of the chart;
 *   open, the full method paragraph (`.ov-source`). `sectionSource` ends a
 *   section shared with a zoom in it, on its tab only.
 *
 * `tiles.css` also carries `.ov-source` and `.ov-sr` (screen-reader-only
 * text), so a tab that renders tiles needs no other stylesheet for them.
 * - `archiveLagMs`, `lagCaveat`: the archive lag the chip names, from the
 *   snapshot's own two times, never the browser clock. The Overview's notes
 *   carry no lag chip (#458); the Rain, Solar and Rain events tabs keep it.
 * - `hatchedCount`, `gapReasons`: how many statuses are hatched as not
 *   compared, and the chip's short reason naming those counts.
 * - `statCell`: one stat-strip cell as markup, for the Rain Events tab's
 *   catalog tile and open event row.
 *
 * Every value here comes from the snapshot: the archive time, the reading
 * time and the gap statuses Python decided. A tile states findings in the
 * live value; the lag lives only in its source note (DESIGN.md "The Live
 * Beats Archive Rule").
 */
import "./styles/tiles.css";

import { html, make, spoken } from "./dom.js";
import type { Html } from "./dom.js";
import { formatDuration, formatStamp, staleAfterMs } from "./format.js";
import { currentLayout } from "./layout.js";
import type { DashboardSnapshot, GapStatus } from "./snapshot.js";

/**
 * A one-row stat strip cell.
 *
 * @param value - The figure.
 * @param label - What it counts.
 * @returns The cell's markup.
 */
export function statCell(value: string, label: string): Html {
  return html`<div><dt>${label}</dt><dd>${value}</dd></div>`;
}

/** How many of the four-column grid's columns a tile spans. */
export type TileSpan = 1 | 2 | 3 | 4;

/** A section's entry in a sources footer (#604). */
export interface TileSource {
  /**
   * The footer's one line for the tile, after its name: the source and the
   * comparison, at most 12 words, ending in a full stop. "outdoor sensor,
   * against ±7 days around this date in earlier years."
   */
  line: string;
  /**
   * How it is worked out, in a sentence or a few: shown only inside the
   * footer's closed "How these are worked out" disclosure.
   */
  method: string;
}

/** One section of a tab, declared in that tab's registry. */
export interface TileSection {
  /** A stable id: the tile's `data-section`, for tests and styles. */
  id: string;
  /** The tile's accessible name. */
  label: string;
  /**
   * The tile's subject, sentence case, shown above its finding: fixed, or
   * read from the snapshot (the feature tile names its feature).
   */
  kicker: string | ((snapshot: DashboardSnapshot) => string);
  /**
   * Columns spanned in the four-column grid. Default 1. In the two-column
   * grid any span of 2 or more takes both columns; on a phone, one.
   */
  span?: TileSpan;
  /**
   * Whether the section belongs to its tab's fixed top on a phone (DESIGN.md
   * "The Phone First-Screen Rule"): shown open, never a finding row.
   */
  phoneTop?: boolean;
  /**
   * Whether the section stays an open tile on a phone below the fixed top,
   * never a finding row: a section that is itself an accordion (the Rain
   * events list).
   */
  phoneOpen?: boolean;
  /**
   * A mosaic tile (the Overview, #472): one link to its zoom. On a phone it
   * stays an open tile, never a finding row, and takes half the grid's
   * width, two to a row; on the grids, one column. Its kicker is its title,
   * an `h2`.
   */
  mosaic?: boolean;
  /**
   * Whether the tab draws the section for this snapshot; drawn by default.
   * A section not drawn is skipped, and the later ones move up.
   */
  shown?(snapshot: DashboardSnapshot): boolean;
  /**
   * The section's short source line and its method paragraph, for a tab
   * that gathers its sources in one footer instead of a fold on each tile
   * (the Overview, prototype decision 22, #604). No archive time: the header
   * says it.
   */
  source?(snapshot: DashboardSnapshot): TileSource;
  /**
   * For a section not drawn because the snapshot holds nothing for it, why,
   * in a sentence: the sources footer gives it in the section's place
   * (Daylight: "not known, as the station reports no location."). Null when
   * there is nothing to say.
   */
  absent?(snapshot: DashboardSnapshot): string | null;
  /**
   * The now tile: the one tile on `now-surface`. Its kicker is for screen
   * readers only, as the temperature beside its condition is its finding.
   */
  now?: boolean;
  /**
   * Fill the tile from the snapshot, after its kicker: the finding first
   * (`tileFinding`), then standfirst (not on the Overview), chart and folded
   * lines.
   *
   * @param host - The tile, attached to the panel, holding its kicker.
   * @param snapshot - The dashboard snapshot.
   */
  render(host: HTMLElement, snapshot: DashboardSnapshot): void;
}

/**
 * How a section's render draws: as its tab's tile, or in an Overview zoom
 * that shows the same section (one home per chart, #475).
 */
export interface SectionOptions {
  /**
   * Drawn in a zoom panel. The section then ends in no folded source note,
   * as the Overview's sources footer carries the tile's line (prototype
   * decision 22), and its finding is an `h4` under the panel's `h3` title,
   * so the zoom's headings nest (spec #460 story 56). Default false: the
   * tab's tile, its finding the `h2`.
   */
  zoom?: boolean;
}

/**
 * The kicker a section shows for a snapshot.
 *
 * @param section - The section.
 * @param snapshot - The dashboard snapshot.
 * @returns The kicker text.
 */
export function kickerText(section: TileSection, snapshot: DashboardSnapshot): string {
  return typeof section.kicker === "function" ? section.kicker(snapshot) : section.kicker;
}

function renderKicker(
  section: TileSection,
  snapshot: DashboardSnapshot,
  tag: "p" | "span" = "p",
): HTMLElement {
  const text = kickerText(section, snapshot);
  // The now tile's kicker is its heading for screen readers alone; a mosaic
  // tile's is its title.
  const node = section.now ? spoken(text, "h2") : make(section.mosaic ? "h2" : tag, "", text);
  node.classList.add("tile-kicker");
  node.dataset.part = "kicker";
  return node;
}

/** How `renderTiles` sets out a tab. */
export interface TileOptions {
  /**
   * Give no tile an accessible name of its own, so each is not a named
   * region: its content names it, and a screen reader hears its finding
   * once (the Overview, #472). By default each tile is a region named by
   * its registry label.
   */
  unnamed?: boolean;
}

/** The section's `data-` attributes, the same on a tile and a row. */
function mark(host: HTMLElement, section: TileSection): void {
  host.dataset.section = section.id;
  host.dataset.span = String(section.span ?? 1);
  if (section.phoneTop) host.dataset.phoneTop = "true";
  if (section.now) host.dataset.surface = "now";
  if (section.mosaic) host.dataset.mosaic = "true";
}

/**
 * A section as a finding row: a closed `details` in the tab's group. Its
 * summary holds the kicker, then (once the section has rendered) the
 * finding and the chevron; `finishRow` moves them there.
 */
function startRow(section: TileSection, snapshot: DashboardSnapshot, group: string): HTMLElement {
  const row = document.createElement("details");
  row.className = "tile-row";
  row.setAttribute("name", group);
  row.dataset.row = "true";
  mark(row, section);
  const line = document.createElement("summary");
  line.className = "tile-row-line";
  line.append(renderKicker(section, snapshot, "span"));
  row.append(line);
  return row;
}

/** Finish a rendered row: the finding into its summary, the rest in a body. */
function finishRow(row: HTMLElement): void {
  const line = row.querySelector<HTMLElement>(":scope > summary")!;
  const finding = row.querySelector<HTMLElement>(":scope > [data-part=finding]");
  if (finding) line.append(finding);
  const chevron = document.createElement("span");
  chevron.className = "tile-row-chevron";
  chevron.setAttribute("aria-hidden", "true");
  line.append(chevron);
  const body = document.createElement("div");
  body.className = "tile-row-body";
  body.append(...[...row.children].filter((child) => child !== line));
  row.append(body);
}

/**
 * Keep one finding row open in a grid: opening one closes the others, for
 * browsers (and happy-dom) that do not honour `details name=`.
 */
function exclusiveRows(grid: HTMLElement): void {
  grid.addEventListener(
    "toggle",
    (event) => {
      const opened = event.target;
      if (!(opened instanceof HTMLElement) || !opened.matches("details.tile-row[open]")) return;
      for (const other of grid.querySelectorAll<HTMLDetailsElement>("details.tile-row[open]")) {
        if (other !== opened) other.open = false;
      }
    },
    // `toggle` does not bubble; the grid hears it on the way down.
    true,
  );
}

/**
 * Render a tab's sections into its panel as a grid of tiles, replacing what
 * was there. Each tile is attached before its section renders, so a chart
 * can measure its width when it draws. On a phone, each section that is not
 * in the fixed top (nor kept open, nor a mosaic tile) renders
 * as a closed finding row; a run of rows shares one tile, and every row in
 * the panel one group name. A section whose `shown` says no is skipped.
 *
 * @param panel - The tab's panel.
 * @param snapshot - The dashboard snapshot.
 * @param sections - The tab's registry, in order.
 * @param options - How tiles are named.
 * @returns The grid.
 */
export function renderTiles(
  panel: HTMLElement,
  snapshot: DashboardSnapshot,
  sections: readonly TileSection[],
  options: TileOptions = {},
): HTMLElement {
  const grid = document.createElement("div");
  grid.className = "tile-grid";
  panel.replaceChildren(grid);
  const phone = currentLayout() === "phone";
  const group = `${panel.id || "tab"}-rows`;
  let rows: HTMLElement | null = null;
  for (const section of sections) {
    if (section.shown && !section.shown(snapshot)) continue;
    if (phone && !section.phoneTop && !section.phoneOpen && !section.mosaic) {
      if (!rows) {
        rows = document.createElement("section");
        rows.className = "tile tile-rows";
        rows.dataset.part = "rows";
        grid.append(rows);
      }
      const row = startRow(section, snapshot, group);
      rows.append(row);
      section.render(row, snapshot);
      finishRow(row);
      continue;
    }
    rows = null;
    const host = document.createElement("section");
    host.className = "tile";
    mark(host, section);
    if (!options.unnamed) host.setAttribute("aria-label", section.label);
    host.append(renderKicker(section, snapshot));
    grid.append(host);
    section.render(host, snapshot);
  }
  if (phone) exclusiveRows(grid);
  return grid;
}

/**
 * A tile's finding: what the data shows, with the number in it.
 *
 * @param text - The finding the section composes.
 * @param options - `lead`: the feature tile's or a tab's top finding, in
 *   Finding, lead type. `zoom`: drawn in a zoom panel, under its `h3`.
 * @returns The `h2`, or in a zoom panel the `h4`; it looks the same.
 */
export function tileFinding(
  text: string,
  options: { lead?: boolean; zoom?: boolean } = {},
): HTMLElement {
  const node = document.createElement(options.zoom ? "h4" : "h2");
  node.className = options.lead ? "tile-finding tile-finding-lead" : "tile-finding";
  node.dataset.part = "finding";
  node.textContent = text;
  return node;
}

/**
 * A closed disclosure at a tile's foot.
 *
 * @param summary - The closed line: text, or nodes (a source line and its chip).
 * @param body - What opening it shows.
 * @param part - Its `data-part`.
 * @returns The `details`, closed.
 */
export function fold(
  summary: string | readonly Node[],
  body: readonly Node[],
  part: string,
): HTMLDetailsElement {
  const details = document.createElement("details");
  details.className = "fold";
  details.dataset.part = part;
  const line = document.createElement("summary");
  line.className = "fold-line";
  if (typeof summary === "string") line.textContent = summary;
  else line.append(...summary);
  const inside = document.createElement("div");
  inside.className = "fold-body";
  inside.append(...body);
  details.append(line, inside);
  return details;
}

/**
 * How far the archive lags the live reading, from the snapshot's own times.
 *
 * @param snapshot - The dashboard snapshot.
 * @returns Milliseconds; 0 when either time is missing or the archive is level.
 */
export function archiveLagMs(snapshot: DashboardSnapshot): number {
  const { archive_newest_ms: archived, observed_at_ms: observed } = snapshot;
  if (archived === null || observed === null) return 0;
  return Math.max(0, observed - archived);
}

/**
 * The chip's short reason for the archive lag, past the stale limit.
 *
 * @param snapshot - The dashboard snapshot.
 * @returns E.g. "archive 3 h 0 m behind"; null within the limit.
 */
export function lagCaveat(snapshot: DashboardSnapshot): string | null {
  const lag = archiveLagMs(snapshot);
  return lag > staleAfterMs(snapshot) ? `archive ${formatDuration(lag)} behind` : null;
}

/** What a tile's source note says. */
export interface SourceNoteSpec {
  /** What the numbers come from, short: "five-minute readings". */
  what: string;
  /** The full method paragraph, shown when the note is opened. */
  method: string;
  /**
   * The short reason a gap status hides part of the chart, from the
   * snapshot's gap statuses ("5 windows not compared"); null when none does.
   */
  gaps?: string | null;
  /**
   * Whether the closed line carries the archive lag chip. Default true; the
   * Overview passes false, as the header states freshness once (#458).
   */
  lag?: boolean;
}

/**
 * The hatched chip: a 12px hatched swatch, then its reason, never on the
 * stripes.
 *
 * @param reason - The short reason.
 * @returns The chip.
 */
export function hatchChip(reason: string): HTMLElement {
  const chip = document.createElement("span");
  chip.className = "hatch-chip";
  chip.dataset.part = "caveat";
  const swatch = document.createElement("span");
  swatch.className = "hatch-swatch";
  swatch.setAttribute("aria-hidden", "true");
  const words = document.createElement("span");
  words.textContent = reason;
  chip.append(swatch, words);
  return chip;
}

/**
 * The closed source line's words.
 *
 * @param snapshot - The dashboard snapshot.
 * @param what - What the numbers come from.
 * @returns "Source · <what>, archived <time>".
 */
export function sourceLine(snapshot: DashboardSnapshot, what: string): string {
  const archived = snapshot.archive_newest_ms;
  // A time never breaks between its digits and "am" or "pm".
  const stamp = archived === null ? null : formatStamp(archived).replace(/ ([ap]m)$/, "\u00a0$1");
  const when = stamp === null ? "nothing archived yet" : `archived ${stamp}`;
  return `Source · ${what}, ${when}`;
}

/**
 * A tile's folded source note. The chip shows when the archive lags the
 * live reading past the stale limit (unless `spec.lag` is false), or a gap hides
 * part of the chart, and nowhere else; the in-chart hatch stays, and the
 * note explains it.
 *
 * @param snapshot - The dashboard snapshot.
 * @param spec - What the note says.
 * @returns The closed `details`; its body is the method paragraph,
 *   `data-part="source"`.
 */
export function sourceNote(snapshot: DashboardSnapshot, spec: SourceNoteSpec): HTMLDetailsElement {
  const words = document.createElement("span");
  words.className = "fold-words";
  words.textContent = sourceLine(snapshot, spec.what);
  const lag = spec.lag === false ? null : lagCaveat(snapshot);
  const reasons = [lag, spec.gaps ?? null].filter((r): r is string => r !== null);
  // One chip per reason, each a whole pill, wrapping as a unit.
  const line: Node[] = [words, ...reasons.map(hatchChip)];
  const method = document.createElement("p");
  method.className = "ov-source";
  method.dataset.part = "source";
  method.textContent = spec.method;
  return fold(line, [method], "source-note");
}

/**
 * How many of a set of gap statuses are hatched as not compared: invalid,
 * and not merely under way (the current window or month, compared once over).
 *
 * @param statuses - The windows' or months' gap statuses.
 * @returns The count.
 */
export function hatchedCount(statuses: readonly GapStatus[]): number {
  return statuses.filter((s) => s.status === "invalid" && s.reason !== "in_progress").length;
}

/**
 * Counts of several kinds of thing a gap hides, as one chip's short reason.
 *
 * @param counts - Each kind's count, singular and plural noun, in order.
 * @returns E.g. "5 windows, 2 days not compared", naming only the kinds
 *   with a count; null when none has one.
 */
export function gapReasons(counts: readonly [number, string, string][]): string | null {
  const parts = counts
    .filter(([count]) => count > 0)
    .map(([count, one, many]) => `${count} ${count === 1 ? one : many}`);
  return parts.length ? `${parts.join(", ")} not compared` : null;
}

/**
 * A shared section's folded source note at its foot, on its tab only: in a
 * zoom (`options.zoom`) the Overview's sources footer carries the line
 * (prototype decision 22). No lag chip: the header states freshness once
 * (#458).
 *
 * @param host - The tile.
 * @param snapshot - The dashboard snapshot.
 * @param options - How the section draws.
 * @param what - What the numbers come from, short.
 * @param sentences - The method paragraph's sentences; nulls are dropped.
 * @param gaps - What the chart hatches, as the chip's reason; null for none.
 */
export function sectionSource(
  host: HTMLElement,
  snapshot: DashboardSnapshot,
  options: SectionOptions,
  what: string,
  sentences: readonly (string | null)[],
  gaps: string | null,
): void {
  if (options.zoom) return;
  const method = sentences.filter(Boolean).join(" ");
  host.append(tileFolds(sourceNote(snapshot, { what, method, gaps, lag: false })));
}

/**
 * The folded lines at a tile's foot, in a group pushed to the tile's
 * bottom edge so tiles in a row line their source notes up.
 *
 * @param folds - The folds, "Source" last.
 * @returns The group.
 */
export function tileFolds(...folds: readonly HTMLElement[]): HTMLElement {
  const group = document.createElement("div");
  group.className = "tile-folds";
  group.append(...folds);
  return group;
}
