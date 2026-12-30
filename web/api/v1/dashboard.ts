import { serveFromEnv } from "../../server/env.js";
import { handleDashboardV1 } from "../../server/handlers.js";

/**
 * GET /api/v1/dashboard: a station's dashboard document, in the shape v1
 * fixes for installed clients (ADR-0012).
 *
 * @param request - The incoming request.
 * @returns The response; see `handleDashboardV1`.
 */
export function GET(request: Request): Promise<Response> {
  return serveFromEnv(request, process.env, false, handleDashboardV1);
}
