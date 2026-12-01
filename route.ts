// Server-side proxy: browser -> /api/* (same origin) -> Python backend.
// Keeps the backend URL and API token off the client and avoids CORS.
// If your v0 app already has app/api/* routes that call Yahoo directly, delete them.
import type { NextRequest } from "next/server";

export const dynamic = "force-dynamic";
export const maxDuration = 60;

const BACKEND = (process.env.BACKEND_URL ?? "").replace(/\/$/, "");
const TOKEN = process.env.BACKEND_API_TOKEN ?? "";

async function proxy(
  req: NextRequest,
  ctx: { params: Promise<{ path: string[] }> }
): Promise<Response> {
  if (!BACKEND) {
    return Response.json({ error: "BACKEND_URL is not set" }, { status: 500 });
  }
  const { path } = await ctx.params;
  const url = `${BACKEND}/api/${path.join("/")}${req.nextUrl.search}`;
  const hasBody = !["GET", "HEAD"].includes(req.method);

  try {
    const r = await fetch(url, {
      method: req.method,
      headers: {
        "content-type": "application/json",
        ...(TOKEN ? { "x-api-key": TOKEN } : {}),
      },
      body: hasBody ? await req.text() : undefined,
      cache: "no-store",
    });
    return new Response(await r.text(), {
      status: r.status,
      headers: { "content-type": r.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json({ error: "backend_unreachable" }, { status: 502 });
  }
}

export const GET = proxy;
export const POST = proxy;
