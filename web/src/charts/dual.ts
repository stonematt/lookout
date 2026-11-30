/**
 * The dual rain chart's scale (spec #647): rain as columns on one axis and
 * the running total as a line on the other, each axis sized to its own
 * marks, the two sharing one set of grid lines. The Rain Events tab's open
 * row draws it (#419); the Overview's rain feature chart draws the same
 * form (#661).
 *
 * Offers `COLUMN_MIN_TOP`, `dualScale` and `dualTickText`.
 */
import { roundStep, zeroTicks } from "./svg.js";

/** The column axis never tops below this many inches. */
export const COLUMN_MIN_TOP = 0.02;

/**
 * The column axis's steps (times a power of ten). No step is more than 1.5
 * times the one below, so the tallest column lands between a third and a
 * half of the top.
 */
const COLUMN_LADDER = [1, 1.5, 2, 3, 4, 5, 6, 8, 10];

/** The tallest column sits at most this fraction of the column top: mid-height. */
const COLUMN_MAX_SHARE = 0.5;

/** Float slack when a need lands on a step. */
const STEP_TOLERANCE = 1e-12;

/** Both axes of a dual chart, the same count of ticks on one grid. */
export interface DualScale {
  /** The total (line) axis's top and ticks, from 0. */
  totalTop: number;
  totalTicks: number[];
  /** The column axis: its own round ticks, as many as the total axis's. */
  columnTop: number;
  columnTicks: number[];
}

/**
 * The column axis for `steps` steps: the smallest step on `COLUMN_LADDER`
 * whose top is at least twice the tallest column (and at least
 * `COLUMN_MIN_TOP`), so the tallest column sits between a third and a half
 * of the top.
 *
 * @param columnMax - The tallest column drawn.
 * @param steps - How many steps up the axis.
 * @returns The ticks, ascending from 0.
 */
function columnTicksFor(columnMax: number, steps: number): number[] {
  const need = Math.max(columnMax / COLUMN_MAX_SHARE, COLUMN_MIN_TOP) / steps;
  const step = roundStep(need, COLUMN_LADDER, STEP_TOLERANCE);
  return Array.from({ length: steps + 1 }, (_, i) => Number((i * step).toPrecision(6)));
}

/**
 * The two axes of a dual chart. The total axis fits the larger of the line
 * and the median level, with a little headroom; the column axis fits twice
 * the tallest column. Each picks its own round step, and both carry the same
 * number of ticks.
 *
 * @param totalMax - The largest value the line reaches (the median level too).
 * @param columnMax - The tallest column.
 * @param steps - About how many steps up the axis: 2 on a phone, 4 wider.
 * @returns Both axes' tops and ticks.
 */
export function dualScale(totalMax: number, columnMax: number, steps = 4): DualScale {
  // A little headroom over the largest mark, for the label above it.
  const totalTicks = zeroTicks(Math.max(totalMax, 0) * 1.08, steps);
  const totalTop = totalTicks[totalTicks.length - 1]!;
  const columnTicks = columnTicksFor(Math.max(columnMax, 0), totalTicks.length - 1);
  return { totalTop, totalTicks, columnTop: columnTicks[columnTicks.length - 1]!, columnTicks };
}

/**
 * An axis's tick labels: plain numbers, the unit said on the top one alone
 * ("0.3 in").
 *
 * @param ticks - The ticks, ascending.
 * @param unit - The unit, e.g. "in".
 * @returns One label per tick.
 */
export function dualTickText(ticks: number[], unit: string): string[] {
  return ticks.map((v, i) => (i === ticks.length - 1 ? `${v} ${unit}` : String(v)));
}
