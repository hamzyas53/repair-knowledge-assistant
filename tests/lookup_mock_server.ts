// Serve the real handler and OpenRouter adapter on loopback with stubbed fetch replies.
import { createHandler } from "../supabase/functions/repair-lookup/lookup.ts";
import { liveGenerate } from "../supabase/functions/repair-lookup/openrouter.ts";

const [secret, script] = Deno.args;
const env: Record<string, string> = {
  REPAIR_LIVE_ENABLED: "true",
  OPENROUTER_API_KEY: "stub",
  SUPABASE_URL: "https://stub.invalid",
  SUPABASE_SECRET_KEYS: '{"default":"stub"}',
};
const stub = (async (url: string) => {
  if (url.includes("/rpc/")) return Response.json(true);
  const content = await Deno.readTextFile(script);
  if (content === "rate-limit") return new Response(null, { status: 429 });
  if (content === "hang") await new Promise(() => {});
  return Response.json({
    choices: [{ finish_reason: "stop", message: { content } }],
  });
}) as typeof fetch;

Deno.serve(
  {
    hostname: "127.0.0.1",
    port: 0,
    onListen: ({ port }) => console.log(port),
  },
  createHandler({
    secret,
    timeoutMs: 1000,
    generate: liveGenerate((name) => env[name], stub),
  }),
);
