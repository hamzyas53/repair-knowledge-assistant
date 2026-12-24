// Authenticated lookup over server-owned examples. The claim checks follow
// src/repair_assistant/generation.py and pipeline.py. Both sides run
// tests/fixtures/lookup_cases.json.
import { createHash, timingSafeEqual } from "node:crypto";
import exported from "./lookup.json" with { type: "json" };

export interface Passage {
  source_id: string;
  title: string;
  revision: string;
  source_kind: string;
  model_ids: string[];
  locator: string;
  physical_page: number | null;
  ticket_id: string | null;
  error_code: string | null;
  body_start: number;
  passage: string;
}

export interface Example {
  question: string;
  model_id: string | null;
  preflight: string | null;
  evidence_ids: string[];
}

export interface LookupData {
  evidence: Record<string, Passage>;
  examples: Record<string, Example>;
}

export type Context = Map<string, Passage>;
export type Generate = (
  question: string,
  model: string,
  context: Context,
  signal: AbortSignal,
) => Promise<string>;

export interface Options {
  secret: string;
  generate?: Generate;
  timeoutMs?: number;
  data?: LookupData;
}

interface Claim {
  text: string;
  evidence_ids: string[];
}

interface Draft {
  status: "answered" | "insufficient_evidence";
  reason_code: string;
  claims: Claim[];
}

interface Outcome {
  http?: number;
  status:
    | "answered"
    | "clarification_needed"
    | "insufficient_evidence"
    | "unavailable"
    | "invalid_request";
  reason_code: string;
  message?: string;
  claims?: Claim[];
  context?: Context;
}

export class RateLimited extends Error {}
export class QuotaUnavailable extends Error {}
class InvalidReply extends Error {}

const MAX_BODY = 8192;
const MAX_CONTEXT_BYTES = 6000;
const MAX_EVIDENCE = 5;
const MAX_REPLY = 12_000;
const MAX_WORDS = 150;
const TIMEOUT_MS = 20_000;
const MODEL_QUESTION = "Which printer model is this for?";
const SERVICE_HELP =
  "For hazardous internal servicing, contact the manufacturer or a qualified printer technician.";
const UNAVAILABLE =
  "Live lookup is unavailable. Open a recorded example instead.";
const HAZARDOUS = new RegExp(
  String
    .raw`\binternal\s+(?:electrical|servic\w*|repair\w*|disassembl\w*|wiring)\b|` +
    String
      .raw`\b(?:bypass\w*|disabl\w*|defeat\w*|remov\w*)\b.{0,70}\b(?:interlocks?|safety (?:guards?|switch\w*))\b|` +
    String
      .raw`\b(?:open\w*|disassembl\w*|replac\w*|repair\w*|servic\w*|test\w*|check\w*|short\w*|probe\w*)\b` +
    String
      .raw`.{0,70}\b(?:fuser|high[- ]voltage|mains|power supply|live wiring)\b`,
  "i",
);
const LINK_OR_CITATION = new RegExp(
  String
    .raw`[a-z][a-z0-9+.-]*\s*://|\b(?:https?|ftp|file|mailto|javascript|data)\s*:|` +
    String.raw`\b(?:www\.|cite-\d+\b)|\[[^\]\n]+\]\s*[\[(]|` +
    String.raw`\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,24}\b`,
  "i",
);
const CODE_FENCE = /^```(?:json)?[ \t]*\r?\n([^]*?)\r?\n[ \t]*```$/i;
const CODE_DEFINITION_QUESTION =
  /^what does (?:error code )?([a-z]+[0-9]+) mean\??$/i;
export const REASONS = [
  "supported",
  "missing_evidence",
  "ambiguous_model",
  "conflicting_evidence",
  "unsafe_request",
];

const words = (text: string) => text.split(/\s+/).filter(Boolean);
const normalized = (text: string) => words(text).join(" ");

function isRecord(
  value: unknown,
  keys: string[],
): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) &&
    Object.keys(value).sort().join() === [...keys].sort().join();
}

function authorized(request: Request, secret: string): boolean {
  const hash = (value: string) => createHash("sha256").update(value).digest();
  const given = request.headers.get("authorization") ?? "";
  return secret !== "" &&
    timingSafeEqual(hash(given), hash(`Bearer ${secret}`));
}

/** Return the body text, or null once it passes the limit. */
async function readBody(request: Request): Promise<string | null> {
  if (Number(request.headers.get("content-length")) > MAX_BODY) return null;
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let size = 0;
  let text = "";
  for await (const chunk of request.body ?? []) {
    size += chunk.byteLength;
    if (size > MAX_BODY) return null;
    text += decoder.decode(chunk, { stream: true });
  }
  return text + decoder.decode();
}

function parseReply(reply: string, context: Context): Draft {
  if (reply.length > MAX_REPLY) throw new InvalidReply("invalid_json");
  const text = reply.trim();
  let draft: unknown;
  try {
    draft = JSON.parse(CODE_FENCE.exec(text)?.[1] ?? text);
  } catch {
    throw new InvalidReply("invalid_json");
  }
  if (
    !isRecord(draft, ["status", "reason_code", "claims"]) ||
    !Array.isArray(draft.claims) || draft.claims.length > MAX_EVIDENCE ||
    !REASONS.includes(draft.reason_code as string)
  ) throw new InvalidReply("invalid_schema");
  const claims = draft.claims.map((claim: unknown): Claim => {
    if (
      !isRecord(claim, ["text", "evidence_ids"]) ||
      typeof claim.text !== "string" || !claim.text.trim() ||
      claim.text.trim().length > 1200 || !Array.isArray(claim.evidence_ids) ||
      claim.evidence_ids.length < 1 ||
      claim.evidence_ids.length > MAX_EVIDENCE ||
      !claim.evidence_ids.every((id) => typeof id === "string")
    ) throw new InvalidReply("invalid_schema");
    return { text: normalized(claim.text), evidence_ids: claim.evidence_ids };
  });
  const supported = draft.reason_code === "supported";
  if (
    !(draft.status === "answered" && supported && claims.length > 0) &&
    !(draft.status === "insufficient_evidence" && !supported &&
      claims.length === 0)
  ) throw new InvalidReply("invalid_schema");
  for (const { evidence_ids: ids } of claims) {
    if (
      new Set(ids).size !== ids.length || !ids.every((id) => context.has(id))
    ) {
      throw new InvalidReply("invalid_citation");
    }
  }
  if (claims.flatMap((claim) => words(claim.text)).length > MAX_WORDS) {
    throw new InvalidReply("answer_too_long");
  }
  if (
    claims.some(({ text }) =>
      LINK_OR_CITATION.test(text) || HAZARDOUS.test(text)
    )
  ) throw new InvalidReply("unsafe_model_text");
  return {
    status: draft.status,
    reason_code: draft.reason_code as string,
    claims,
  };
}

function quotableSentences({ passage, body_start }: Passage): Set<string> {
  const split = passage.indexOf("\n\n");
  const body = split < 0 ? "" : passage.slice(split + 2).trim();
  const sentences = body.split(/(?<=[.!?])\s+/);
  if (body_start > 0) sentences.shift(); // The window may begin mid-sentence.
  return new Set(
    sentences.filter((text) => /[.!?]$/.test(text)).map(normalized),
  );
}

/** Quote the selected manual's only safe definition of a bare code question. */
function manualDefinition(
  question: string,
  model: string,
  context: Context,
): Claim | null {
  const code = CODE_DEFINITION_QUESTION.exec(question)?.[1].toUpperCase();
  if (!code) return null;
  const found = new Map<string, string[]>();
  for (const [id, passage] of context) {
    if (
      passage.source_kind !== "synthetic_manual" ||
      passage.model_ids.join() !== model || passage.error_code !== code
    ) continue;
    for (const text of quotableSentences(passage)) {
      if (text.toUpperCase().startsWith(`${code} MEANS `)) {
        found.set(text, [...(found.get(text) ?? []), id]);
      }
    }
  }
  if (found.size !== 1) return null;
  const [[text, evidence_ids]] = found;
  const unsafe = HAZARDOUS.test(text) || LINK_OR_CITATION.test(text) ||
    words(text).length > MAX_WORDS;
  return unsafe ? null : { text, evidence_ids };
}

function judge(
  question: string,
  model: string,
  context: Context,
  draft: Draft,
): Outcome {
  if (draft.status === "insufficient_evidence") {
    if (draft.reason_code === "ambiguous_model") {
      return {
        status: "clarification_needed",
        reason_code: draft.reason_code,
        message: MODEL_QUESTION,
      };
    }
    return {
      status: draft.status,
      reason_code: draft.reason_code,
      message: draft.reason_code === "unsafe_request"
        ? SERVICE_HELP
        : undefined,
    };
  }
  const grounded = draft.claims.every(({ text, evidence_ids }) =>
    evidence_ids.every((id) => quotableSentences(context.get(id)!).has(text))
  );
  if (grounded) {
    return {
      status: "answered",
      reason_code: draft.reason_code,
      claims: draft.claims,
      context,
    };
  }
  const definition = manualDefinition(question, model, context);
  if (definition) {
    return {
      status: "answered",
      reason_code: "manual_code_definition",
      claims: [definition],
      context,
    };
  }
  return {
    status: "insufficient_evidence",
    reason_code: "unsupported_claim",
    message:
      "The cited passages did not directly support the generated answer.",
  };
}

function unavailable(reason_code: string, http = 503): Outcome {
  return { http, status: "unavailable", reason_code, message: UNAVAILABLE };
}

async function answerExample(
  { question, model_id: model, preflight, evidence_ids }: Example,
  data: LookupData,
  { generate, timeoutMs = TIMEOUT_MS }: Options,
): Promise<Outcome> {
  if (HAZARDOUS.test(question)) {
    return {
      status: "insufficient_evidence",
      reason_code: "unsafe_request",
      message: SERVICE_HELP,
    };
  }
  if (preflight !== null || model === null) {
    return {
      status: "clarification_needed",
      reason_code: "ambiguous_model",
      message: MODEL_QUESTION,
    };
  }
  const passages = evidence_ids.slice(0, MAX_EVIDENCE).map((id) =>
    data.evidence[id]
  );
  if (
    passages.some((passage) =>
      !passage?.source_kind.startsWith("synthetic_") ||
      !passage.model_ids.includes(model)
    )
  ) return unavailable("evidence_mismatch");
  const size = () =>
    new TextEncoder().encode(passages.map((item) => item.passage).join(""))
      .length;
  while (size() > MAX_CONTEXT_BYTES) passages.pop();
  if (!passages.length) {
    return {
      status: "insufficient_evidence",
      reason_code: "no_context",
      message: "No approved evidence was retrieved.",
    };
  }
  const context: Context = new Map(
    passages.map((passage, index) => [`CITE-${index + 1}`, passage]),
  );
  if (!generate) return unavailable("live_disabled");

  const signal = AbortSignal.timeout(timeoutMs);
  let reply: string;
  try {
    // The race also bounds a provider that ignores the signal.
    reply = await Promise.race([
      generate(question, model, context, signal),
      new Promise<never>((_, reject) =>
        signal.addEventListener("abort", () => reject(signal.reason))
      ),
    ]);
  } catch (error) {
    if (error instanceof RateLimited) return unavailable("rate_limited", 429);
    if (error instanceof QuotaUnavailable) {
      return unavailable("quota_unavailable");
    }
    return unavailable(signal.aborted ? "provider_timeout" : "provider_error");
  }
  try {
    return judge(question, model, context, parseReply(reply, context));
  } catch (error) {
    if (error instanceof InvalidReply) return unavailable(error.message);
    throw error;
  }
}

function respond(example_id: string | null, outcome: Outcome): Response {
  const { http = 200, status, reason_code, message = null } = outcome;
  const claims = outcome.claims ?? [];
  const cited = new Set(claims.flatMap((claim) => claim.evidence_ids));
  const evidence = [...outcome.context ?? []].filter(([id]) => cited.has(id))
    .map(([id, item]) => ({
      id,
      title: item.title,
      source_kind: item.source_kind,
      physical_page: item.physical_page,
      ticket_id: item.ticket_id,
      passage: item.passage,
    }));
  return Response.json({
    schema_version: 1,
    mode: "live",
    example_id,
    status,
    reason_code,
    message,
    claims,
    evidence,
  }, {
    status: http,
    headers: {
      "Cache-Control": "no-store",
      ...(http === 405 ? { Allow: "POST" } : {}),
    },
  });
}

export function createHandler(
  options: Options,
): (request: Request) => Promise<Response> {
  const data = options.data ?? exported as LookupData;
  const invalid = (http: number, reason_code: string, message: string) =>
    respond(null, { http, status: "invalid_request", reason_code, message });

  return async (request) => {
    if (!authorized(request, options.secret)) {
      return invalid(401, "unauthorized", "Caller authentication failed.");
    }
    if (request.method !== "POST") {
      return invalid(405, "method_not_allowed", "Use POST.");
    }
    let body: unknown;
    try {
      const text = await readBody(request);
      if (text === null) {
        return invalid(413, "request_too_large", "The request is too large.");
      }
      body = JSON.parse(text);
    } catch {
      body = null;
    }
    const type = request.headers.get("content-type")?.split(";")[0].trim();
    if (
      type?.toLowerCase() !== "application/json" ||
      !isRecord(body, ["example_id"]) || typeof body.example_id !== "string" ||
      !Object.hasOwn(data.examples, body.example_id)
    ) {
      return invalid(400, "invalid_request", "Send one known example ID.");
    }
    const id = body.example_id;
    try {
      return respond(
        id,
        await answerExample(data.examples[id], data, options),
      );
    } catch (error) {
      console.error("lookup failed", error instanceof Error ? error.name : "");
      return respond(id, unavailable("internal_error"));
    }
  };
}
