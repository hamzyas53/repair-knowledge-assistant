import { createHandler } from "./lookup.ts";
import { liveGenerate } from "./openrouter.ts";

const env = (name: string) => Deno.env.get(name);

Deno.serve(
  createHandler({
    secret: env("REPAIR_LOOKUP_SECRET") ?? "",
    generate: liveGenerate(env),
  }),
);
