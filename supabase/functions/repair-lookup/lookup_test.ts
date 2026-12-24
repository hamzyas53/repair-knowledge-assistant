import assert from "node:assert/strict";
import cases from "../../../tests/fixtures/lookup_cases.json" with {
  type: "json",
};
import exported from "./lookup.json" with { type: "json" };
import {
  createHandler,
  type Generate,
  type LookupData,
  type Options,
  RateLimited,
} from "./lookup.ts";

const SECRET = "test-only-secret";
const URL = "http://127.0.0.1/functions/v1/repair-lookup";
const UNSUPPORTED = JSON.stringify({
  status: "answered",
  reason_code: "supported",
  claims: [{ text: "X17 is an address problem.", evidence_ids: ["CITE-1"] }],
});
const never: Generate = () => {
  throw new Error("the provider must not be called");
};

function post(
  body: BodyInit = '{"example_id":"lark-x17"}',
  headers: Record<string, string> = {},
): Request {
  return new Request(URL, {
    method: "POST",
    body,
    headers: {
      Authorization: `Bearer ${SECRET}`,
      "Content-Type": "application/json",
      ...headers,
    },
  });
}

async function call(request: Request, options: Partial<Options> = {}) {
  const response = await createHandler({ secret: SECRET, ...options })(request);
  return { http: response.status, response, body: await response.json() };
}

function changed(edit: (data: LookupData) => void): LookupData {
  const data = structuredClone(exported) as LookupData;
  edit(data);
  return data;
}

const ask = (id: string) => post(JSON.stringify({ example_id: id }));
const manual = (data: LookupData) =>
  Object.values(data.evidence).find((item) =>
    item.locator === "synthetic-manual-lark#page=2"
  )!;

for (const item of cases) {
  Deno.test(`draft validation: ${item.name}`, async () => {
    const { http, body } = await call(ask(item.example_id), {
      generate: () => Promise.resolve(item.reply),
    });
    assert.equal(http, item.status === "unavailable" ? 503 : 200);
    assert.deepEqual(Object.keys(body), [
      "schema_version",
      "mode",
      "example_id",
      "status",
      "reason_code",
      "message",
      "claims",
      "evidence",
    ]);
    assert.deepEqual(
      [body.schema_version, body.mode, body.example_id],
      [1, "live", item.example_id],
    );
    assert.deepEqual(
      [body.status, body.reason_code, body.claims],
      [item.status, item.reason_code, item.claims],
    );
    assert.deepEqual(
      body.evidence.map((entry: { id: string }) => entry.id),
      item.claims.flatMap((claim) => claim.evidence_ids),
    );
  });
}

Deno.test("evidence metadata comes from the approved export", async () => {
  const { body } = await call(ask("lark-x17"), {
    generate: () => Promise.resolve(UNSUPPORTED),
  });
  const source = manual(exported as LookupData);
  assert.deepEqual(body.evidence, [{
    id: "CITE-4",
    title: source.title,
    source_kind: "synthetic_manual",
    physical_page: 2,
    ticket_id: null,
    passage: source.passage,
  }]);
});

Deno.test("credentials are checked before the method or body", async () => {
  const attempts: [string, string | null][] = [
    [SECRET, null],
    [SECRET, "Bearer wrong"],
    [SECRET, SECRET],
    [SECRET, `Basic ${SECRET}`],
    ["", "Bearer "],
    ["", "Bearer"],
  ];
  for (const [secret, authorization] of attempts) {
    let read = false;
    const body = new ReadableStream({
      pull() {
        read = true;
        throw new Error("read");
      },
    }, { highWaterMark: 0 });
    const request = new Request(URL, {
      method: "POST",
      body,
      headers: authorization === null ? {} : { Authorization: authorization },
    });
    const result = await call(request, { secret, generate: never });
    assert.equal(result.http, 401);
    assert.equal(result.body.status, "invalid_request");
    assert.equal(result.body.example_id, null);
    assert.equal(read, false);
    assert(!JSON.stringify(result.body).includes(SECRET));
  }
  assert.equal((await call(new Request(URL))).http, 401);
});

Deno.test("only a bounded POST of one known ID is accepted", async () => {
  const get = await call(
    new Request(URL, { headers: { Authorization: `Bearer ${SECRET}` } }),
  );
  assert.equal(get.http, 405);
  assert.equal(get.response.headers.get("allow"), "POST");
  assert.equal(get.response.headers.get("access-control-allow-origin"), null);

  const large = " ".repeat(8193);
  const streamed = new Blob([large]).stream();
  for (const request of [post(large), post(streamed)]) {
    const { http, body } = await call(request, { generate: never });
    assert.equal(http, 413);
    assert.equal(body.status, "invalid_request");
  }
  const padded = '{"example_id":"shared-x17"}'.padEnd(8192);
  assert.equal((await call(post(padded))).http, 200);

  const bad: Request[] = [
    "",
    "{",
    "null",
    "[]",
    '"lark-x17"',
    "{}",
    '{"example_id":1}',
    '{"example_id":["lark-x17"]}',
    '{"example_id":"unknown"}',
    '{"example_id":"constructor"}',
    '{"example_id":"__proto__"}',
    '{"example_id":"lark-x17","question":"Other text"}',
    new Uint8Array([0xff, 0xfe]),
  ].map((body) => post(body));
  bad.push(post(undefined, { "Content-Type": "text/plain" }));
  for (const request of bad) {
    const { http, body } = await call(request, { generate: never });
    assert.equal(http, 400);
    assert.deepEqual([body.status, body.example_id], ["invalid_request", null]);
  }
});

Deno.test("deterministic gates never call the provider", async () => {
  const shared = await call(ask("shared-x17"), { generate: never });
  assert.deepEqual(
    [shared.http, shared.body.status, shared.body.message, shared.body.claims],
    [200, "clarification_needed", "Which printer model is this for?", []],
  );
  const hazard = await call(ask("lark-x17"), {
    generate: never,
    data: changed((data) => {
      data.examples["lark-x17"].question = "How do I bypass the interlock?";
    }),
  });
  assert.equal(hazard.http, 200);
  assert.equal(hazard.body.reason_code, "unsafe_request");
  const empty = await call(ask("lark-x17"), {
    generate: never,
    data: changed((data) => {
      data.examples["lark-x17"].evidence_ids = [];
    }),
  });
  assert.deepEqual([empty.http, empty.body.reason_code], [200, "no_context"]);
  const edits: ((data: LookupData) => void)[] = [
    (data) => manual(data).model_ids = ["FIC-MICA-410"],
    (data) => manual(data).source_kind = "public_manual",
    (data) => data.examples["lark-x17"].evidence_ids.push("missing"),
    (data) => data.examples["lark-x17"].evidence_ids[0] = "missing",
  ];
  for (const [index, edit] of edits.entries()) {
    const options = { generate: never, data: changed(edit) };
    const { http, body } = await call(ask("lark-x17"), options);
    // A sixth ID is outside the five-passage limit, so only that edit reaches the provider.
    const expected = index === 2 ? "provider_error" : "evidence_mismatch";
    assert.deepEqual([http, body.reason_code], [503, expected]);
    assert.deepEqual([body.claims, body.evidence], [[], []]);
  }
});

Deno.test("the lowest-ranked whole passages are dropped at the cap", async () => {
  let ids: string[] = [];
  const data = changed((data) => {
    const [first] = data.examples["lark-x17"].evidence_ids;
    data.evidence[first].passage += "é".repeat(2600);
  });
  await call(ask("lark-x17"), {
    data,
    generate: (_question, _model, context) => {
      ids = [...context.keys()];
      return Promise.resolve("{}");
    },
  });
  assert.deepEqual(ids, ["CITE-1", "CITE-2", "CITE-3"]);
});

Deno.test("provider failures stay distinct from missing evidence", async () => {
  const failures: [Partial<Options>, number, string][] = [
    [{}, 503, "live_disabled"],
    [
      { generate: () => Promise.reject(new RateLimited("private quota")) },
      429,
      "rate_limited",
    ],
    [
      { generate: () => Promise.reject(new Error("private upstream detail")) },
      503,
      "provider_error",
    ],
    [
      { generate: () => new Promise(() => {}), timeoutMs: 20 },
      503,
      "provider_timeout",
    ],
  ];
  for (const [options, status, reason] of failures) {
    // Deno does not hold the process open for the timeout signal itself.
    const alive = setTimeout(() => {}, 2000);
    const { http, body } = await call(ask("lark-tray-depth"), options);
    clearTimeout(alive);
    assert.deepEqual(
      [http, body.status, body.reason_code],
      [status, "unavailable", reason],
    );
    assert.deepEqual([body.claims, body.evidence], [[], []]);
    assert(!JSON.stringify(body).includes("private"));
  }
});

Deno.test("code recovery needs one safe complete manual definition", async () => {
  const definition = /X17 means the [^.]+\./;
  const edits: ((data: LookupData) => void)[] = [
    (data) => manual(data).passage += " X17 means the printer is out of paper.",
    (data) =>
      manual(data).passage = manual(data).passage.replace(
        definition,
        "X17 means you should bypass the safety interlock.",
      ),
    (data) => manual(data).body_start = 20,
    (data) => manual(data).error_code = "X18",
    (data) => manual(data).source_kind = "synthetic_tickets",
  ];
  for (const edit of edits) {
    const { http, body } = await call(ask("lark-x17"), {
      data: changed(edit),
      generate: () => Promise.resolve(UNSUPPORTED),
    });
    assert.deepEqual([http, body.reason_code], [200, "unsupported_claim"]);
    assert.deepEqual([body.claims, body.evidence], [[], []]);
  }
});
