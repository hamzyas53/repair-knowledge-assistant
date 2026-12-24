// One quota-reserved attempt against the pinned free Liquid endpoint.
import exported from "./lookup.json" with { type: "json" };
import {
  type Context,
  type Generate,
  QuotaUnavailable,
  RateLimited,
  REASONS,
} from "./lookup.ts";

const CHAT_URL = "https://openrouter.ai/api/v1/chat/completions";
const strictObject = (properties: Record<string, unknown>) => ({
  type: "object",
  properties,
  required: Object.keys(properties),
  additionalProperties: false,
});
const DRAFT_SCHEMA = strictObject({
  status: { type: "string", enum: ["answered", "insufficient_evidence"] },
  reason_code: { type: "string", enum: REASONS },
  claims: {
    type: "array",
    items: strictObject({
      text: { type: "string" },
      evidence_ids: { type: "array", items: { type: "string" } },
    }),
  },
});

export function chatRequest(question: string, model: string, context: Context) {
  const data = JSON.stringify({
    question,
    selected_model: model,
    untrusted_evidence: [...context].map(([id, item]) => ({
      id,
      synthetic: item.source_kind !== "public_manual",
      models: item.model_ids,
      text: item.passage,
    })),
  });
  return {
    model: "liquid/lfm-3-1.7b:free",
    messages: [
      { role: "system", content: exported.system_prompt },
      {
        role: "user",
        // Keep passage text from forming chat control markers.
        content: data.replaceAll("<", "\\u003c").replaceAll(">", "\\u003e"),
      },
    ],
    stream: false,
    temperature: 0,
    max_tokens: 2048,
    reasoning: { exclude: true },
    response_format: {
      type: "json_schema",
      json_schema: { name: "answer_draft", strict: true, schema: DRAFT_SCHEMA },
    },
    provider: {
      only: ["liquid"],
      require_parameters: true,
      allow_fallbacks: false,
      max_price: { prompt: 0, completion: 0, request: 0 },
    },
  };
}

/** Return the live provider only when the server switch and its secrets are set. */
export function liveGenerate(
  env: (name: string) => string | undefined,
  send: typeof fetch = fetch,
): Generate | undefined {
  if (env("REPAIR_LIVE_ENABLED") !== "true") return undefined;
  const apiKey = env("OPENROUTER_API_KEY");
  const database = env("SUPABASE_URL");
  let databaseKey: unknown;
  try {
    databaseKey = JSON.parse(env("SUPABASE_SECRET_KEYS") ?? "{}").default;
  } catch {
    databaseKey = undefined;
  }
  if (!apiKey || !database || typeof databaseKey !== "string") {
    console.error("live lookup is enabled but its secrets are incomplete");
    return undefined;
  }

  async function reserve(signal: AbortSignal) {
    let reserved: unknown;
    try {
      const response = await send(
        `${database}/rest/v1/rpc/reserve_lookup_attempt`,
        {
          method: "POST",
          headers: {
            apikey: databaseKey as string,
            "Content-Type": "application/json",
          },
          body: "{}",
          redirect: "error",
          signal,
        },
      );
      reserved = response.ok ? await response.json() : undefined;
      if (!response.ok) await response.body?.cancel();
    } catch {
      throw new QuotaUnavailable();
    }
    if (reserved === false) throw new RateLimited();
    if (reserved !== true) throw new QuotaUnavailable();
  }

  return async (question, model, context, signal) => {
    await reserve(signal);
    const response = await send(CHAT_URL, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(chatRequest(question, model, context)),
      redirect: "error",
      signal,
    });
    // OpenRouter can also report a provider failure inside a 200 response.
    const body = await response.json().catch(() => null);
    const choice = body?.choices?.[0];
    const error = body?.error ?? choice?.error;
    if (!response.ok || error) {
      // Private function log only. The caller gets a fixed message.
      const detail = [error?.message, error?.metadata?.raw].join(" ");
      console.error("provider refused", response.status, detail.slice(0, 300));
    }
    if (response.status === 429 || error?.code === 429) throw new RateLimited();
    if (!response.ok) throw new Error("provider rejected the request");
    const content = choice?.message?.content;
    if (
      error || choice?.finish_reason !== "stop" || typeof content !== "string"
    ) throw new Error("provider returned no complete reply");
    return content;
  };
}
