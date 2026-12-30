import { serveFromEnv } from "../../server/env.js";
import { handleStations } from "../../server/handlers.js";

/**
 * GET /api/v1/stations: the station index, for installed clients (ADR-0012).
 *
 * @param request - The incoming request.
 * @returns The response; see `handleStations`.
 */
export function GET(request: Request): Promise<Response> {
  return serveFromEnv(request, process.env, false, handleStations);
}
