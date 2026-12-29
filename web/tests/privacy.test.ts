// @vitest-environment node
/**
 * The privacy policy page (#807): built as static HTML, served at `/privacy`
 * by Vercel's rewrite and by the dev server, and linked from the Overview.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { build, createServer } from "vite";
import { describe, expect, it } from "vitest";

const configFile = fileURLToPath(new URL("../vite.config.ts", import.meta.url));
const root = fileURLToPath(new URL("..", import.meta.url));

interface Output {
  output: { fileName: string; source?: string | Uint8Array }[];
}

describe("the privacy page", () => {
  it("is rewritten from /privacy on Vercel", () => {
    const config = JSON.parse(readFileSync(new URL("../vercel.json", import.meta.url), "utf8")) as {
      rewrites: { source: string; destination: string }[];
    };
    expect(config.rewrites).toContainEqual({ source: "/privacy", destination: "/privacy.html" });
  });

  it("is built as an indexable page that needs no script", async () => {
    const built = (await build({
      configFile,
      root,
      logLevel: "silent",
      build: { write: false },
    })) as unknown as Output;
    const page = built.output.find((file) => file.fileName === "privacy.html");
    expect(page, "privacy.html in the build").toBeDefined();
    const html = String(page!.source);
    expect(html).not.toMatch(/<script/i);
    expect(html).not.toMatch(/noindex/i);
    expect(html).toMatch(/<link rel="stylesheet"[^>]+href="\/assets\//);
    expect(html).toContain("Lithos Uplift");
    expect(html).toContain('href="mailto:lookout@stonecover.com"');
  }, 60_000);

  it("is served at /privacy by the dev server", async () => {
    const server = await createServer({
      configFile,
      root,
      logLevel: "silent",
      server: { port: 0, strictPort: false },
    });
    try {
      await server.listen();
      const { port } = server.httpServer!.address() as { port: number };
      const response = await fetch(`http://localhost:${port}/privacy`);
      expect(response.status).toBe(200);
      expect(await response.text()).toContain("<h1>Privacy policy</h1>");
    } finally {
      await server.close();
    }
  }, 60_000);
});
