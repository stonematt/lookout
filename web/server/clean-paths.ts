/**
 * The dev and preview servers' copy of the `vercel.json` rewrites that serve a
 * built page at a clean path (`/privacy` for `privacy.html`). The read
 * functions' rewrites are `dev-fixtures.ts`'s to answer.
 *
 * Offers `pageFor` and `cleanPathPages`.
 */
import { readFileSync } from "node:fs";

import type { Plugin, PreviewServer, ViteDevServer } from "vite";

const config = JSON.parse(readFileSync(new URL("../vercel.json", import.meta.url), "utf8")) as {
  rewrites: { source: string; destination: string }[];
};

/**
 * The page a request is rewritten to.
 *
 * @param url - The request path and query.
 * @returns The `.html` page with the same query, or null when no rewrite to a
 *   page matches.
 */
export function pageFor(url: string): string | null {
  const [path, ...query] = url.split("?");
  const rule = config.rewrites.find((r) => r.source === path && r.destination.endsWith(".html"));
  return rule ? [rule.destination, ...query].join("?") : null;
}

/**
 * A Vite plugin serving those pages at their clean paths.
 *
 * @returns The plugin.
 */
export function cleanPathPages(): Plugin {
  const serve = (server: ViteDevServer | PreviewServer) => {
    server.middlewares.use((req, _res, next) => {
      req.url = pageFor(req.url ?? "/") ?? req.url;
      next();
    });
  };
  return {
    name: "lookout-clean-path-pages",
    configureServer: serve,
    configurePreviewServer: serve,
  };
}
