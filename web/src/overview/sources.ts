/**
 * The Overview's sources footer (prototype decision 22, #472; made short,
 * #604): one footer at the foot of the Overview. For each tile drawn, one
 * short line naming its source and comparison, at most about 12 words; for a
 * tile the snapshot leaves out (Daylight on a station with no location), why
 * (`TileSection.absent`, #477). The method paragraphs, #595's percentile rule
 * among them, sit behind one closed disclosure after the lines, "How these
 * are worked out". The Overview's tiles and zooms carry no "Source · …" fold
 * and no method paragraph; the Rain, Rain events and Solar tabs keep theirs.
 * No archive time is repeated here: the header's freshness line says it once.
 *
 * Each entry comes from its section's `source` (`TileSection.source`, in
 * `tiles.ts`): `line` for the short line, `method` for the disclosure. A
 * mosaic tile declares it in its definition (`MosaicTile.source`,
 * `mosaic.ts`), so a new tile brings its own.
 *
 * The footer ends with the release version line (#536): `releaseLine()` as
 * `p.ov-sources-version`, after the disclosure.
 *
 * Two quiet icon links sit on that line (#766): the debug page and the status
 * document, each carrying the page's `?station=`.
 *
 * A "Privacy" link to the policy page sits on its own line above it (#807).
 *
 * Offers `sourcesFooter`.
 */
import "./sources.css";

import { readUrl } from "../load.js";
import { releaseLine } from "../release.js";
import type { DashboardSnapshot } from "../snapshot.js";
import { fold, kickerText, type TileSection } from "../tiles.js";

/** One tile's entry: its short line, and its method or null for none. */
interface Entry {
  name: string;
  line: string;
  method: string | null;
}

/**
 * A section's name in the footer: a mosaic tile's title as the tile shows
 * it (a title may follow its mode, #658), any other section's label.
 */
function nameOf(snapshot: DashboardSnapshot, section: TileSection): string {
  return section.mosaic ? kickerText(section, snapshot) : section.label;
}

/** A section's entry, or null for none. */
function entryOf(snapshot: DashboardSnapshot, section: TileSection): Entry | null {
  const name = nameOf(snapshot, section);
  if (section.shown && !section.shown(snapshot)) {
    const why = section.absent?.(snapshot) ?? null;
    return why === null ? null : { name, line: why, method: null };
  }
  return section.source ? { name, ...section.source(snapshot) } : null;
}

/** A `dl` row: the tile's name as `dt`, the words as `dd`. */
function row(name: string, text: string, className: string): HTMLElement {
  const item = document.createElement("div");
  item.dataset.source = name;
  const term = document.createElement("dt");
  term.textContent = name;
  const body = document.createElement("dd");
  body.className = className;
  body.textContent = text;
  item.append(term, body);
  return item;
}

/** A `dl` of rows. */
function list(className: string, rows: readonly HTMLElement[]): HTMLDListElement {
  const dl = document.createElement("dl");
  dl.className = className;
  dl.append(...rows);
  return dl;
}

const SVG_NS = "http://www.w3.org/2000/svg";

/** A view's icon: a stroke-only inline SVG from path data, no external file. */
function icon(paths: readonly string[]): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  for (const d of paths) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

/** One icon link, named by its `aria-label` and `title`. */
function viewLink(name: string, href: string, svg: SVGSVGElement): HTMLAnchorElement {
  const a = document.createElement("a");
  a.className = "ov-sources-view";
  a.href = href;
  a.setAttribute("aria-label", name);
  a.title = name;
  a.append(svg);
  return a;
}

/**
 * The Debug and Status links, each for the station the page's URL names.
 *
 * @param search - The page's `location.search`.
 * @returns The two links, Debug first.
 */
function viewLinks(search: string): HTMLAnchorElement[] {
  const query = readUrl("/current", search).slice("/current".length);
  const bug = icon([
    "M5 6a3 4 0 0 1 6 0v3a3 4 0 0 1-6 0z",
    "M2 8h3M11 8h3M3 4l2 2M13 4l-2 2M3 13l2-2M13 13l-2-2",
  ]);
  const pulse = icon(["M1 8h3l2-5 3 10 2-5h4"]);
  return [
    viewLink("Debug page", `/debug.html${query}`, bug),
    viewLink("Status document", readUrl("/status", search), pulse),
  ];
}

/** The line linking the privacy policy. */
function privacyLine(): HTMLParagraphElement {
  const line = document.createElement("p");
  line.className = "ov-sources-privacy";
  const link = document.createElement("a");
  link.href = "/privacy";
  link.textContent = "Privacy";
  line.append(link);
  return line;
}

/**
 * The sources footer: a short line for each section drawn, or, for a
 * section not drawn because the snapshot holds nothing for it, why; then the
 * methods behind one closed disclosure; then the privacy link and the version
 * line.
 *
 * @param snapshot - The dashboard snapshot.
 * @param sections - The Overview's sections, in order, drawn or not.
 * @returns The `footer`, or null when no section has a line.
 */
export function sourcesFooter(
  snapshot: DashboardSnapshot,
  sections: readonly TileSection[],
): HTMLElement | null {
  const entries = sections
    .map((section) => entryOf(snapshot, section))
    .filter((entry): entry is Entry => entry !== null);
  if (!entries.length) return null;
  const footer = document.createElement("footer");
  footer.className = "ov-sources";
  footer.dataset.part = "sources";
  const heading = document.createElement("h2");
  heading.className = "ov-sources-heading";
  heading.id = "overview-sources";
  heading.textContent = "Sources";
  footer.setAttribute("aria-labelledby", heading.id);
  const lines = list(
    "ov-sources-list",
    entries.map((entry) => row(entry.name, entry.line, "ov-sources-line")),
  );
  footer.append(heading, lines);
  const methods = entries
    .filter((entry): entry is Entry & { method: string } => entry.method !== null)
    .map((entry) => row(entry.name, entry.method, "ov-sources-method"));
  if (methods.length) {
    const how = fold("How these are worked out", [list("ov-sources-methods", methods)], "how");
    how.classList.add("ov-sources-how");
    footer.append(how);
  }
  const version = document.createElement("p");
  version.className = "ov-sources-version";
  version.append(releaseLine(), ...viewLinks(location.search));
  footer.append(privacyLine(), version);
  return footer;
}
