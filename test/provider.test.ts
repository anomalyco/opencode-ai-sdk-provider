import { afterAll, describe, expect, test } from "bun:test"
import { embed, experimental_decide, generateImage, generateText, streamText } from "ai"
import { createOpenCode, imageAPI, protocol } from "../src/index.js"
import { outputLimits } from "../src/models.js"

const billing = {
  cost: 0.000079,
  opencode: {
    billing_source: "balance",
    list_cost: 0.000079,
    tokens: { input: 9, output: 14, reasoning: 0, cache_read: 0, cache_write_5m: 0, cache_write_1h: 0 },
  },
}
const usage = {
  cost: 0.000079,
  listCost: 0.000079,
  billingSource: "balance",
  tokens: { input: 9, output: 14, reasoning: 0, cacheRead: 0, cacheWrite5m: 0, cacheWrite1h: 0 },
}

const sse = (events: ReadonlyArray<unknown>) =>
  new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("") + "data: [DONE]\n\n", {
    headers: { "content-type": "text/event-stream" },
  })

const requests: Array<{ path: string; headers: Headers; body: Record<string, unknown> }> = []
const responseUsage = {
  input_tokens: 9,
  output_tokens: 14,
  input_tokens_details: { cached_tokens: 0 },
  output_tokens_details: { reasoning_tokens: 0 },
  ...billing,
}
const geminiUsage = { promptTokenCount: 9, candidatesTokenCount: 14, totalTokenCount: 23, ...billing }
const server = Bun.serve({
  port: 0,
  async fetch(request) {
    const response = await respond(request)
    response.headers.set("x-opencode-log-id", "log_1")
    return response
  },
})
afterAll(() => server.stop(true))

// Go's paths are OpenCode's under /go, so they answer the same.
async function respond(request: Request) {
  const url = new URL(request.url)
  const body = await request.json()
  requests.push({ path: url.pathname, headers: request.headers, body })
  url.pathname = url.pathname.replace(/^\/go\//, "/")
  // A connection's URL takes each API's own paths, which answer the same here.
  url.pathname = url.pathname
    .replace(/^\/custom\/[^/]+\/v1\/messages$/, "/anthropic/v1/messages")
    .replace(/^\/custom\/[^/]+\/v1\//, "/openai/v1/")
    .replace(/^\/custom\/[^/]+\/v1beta\//, "/google/v1beta/")
  if (url.pathname.startsWith("/google/v1beta/models/")) {
    const parts = url.pathname.includes("image")
      ? [{ inlineData: { mimeType: "image/png", data: "aGk=" } }]
      : [{ text: "Hi" }]
    const candidate = { content: { role: "model", parts }, finishReason: "STOP", index: 0 }
    if (url.pathname.endsWith(":streamGenerateContent"))
      return sse([{ candidates: [candidate], usageMetadata: geminiUsage }])
    return Response.json({ candidates: [candidate], usageMetadata: geminiUsage })
  }
  if (url.pathname === "/openai/v1/decisions")
    return Response.json({
      model: body.model,
      usage: { input_tokens: 9, output_tokens: 14, ...billing },
      answers: [{ type: "predicate", name: "is_bug", probability: 0.9 }],
    })
  if (url.pathname === "/openai/v1/embeddings")
    return Response.json({
      object: "list",
      model: body.model,
      data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
      usage: { prompt_tokens: 9, total_tokens: 9, ...billing },
    })
  if (url.pathname === "/xai/v1/images/generations")
    return Response.json({ data: [{ b64_json: "aGk=" }], usage: billing })
  if (url.pathname === "/openai/v1/responses" && body.stream) {
    const response = {
      id: "resp_1",
      object: "response",
      created_at: 1,
      model: body.model,
      status: "in_progress",
      output: [],
    }
    const message = { type: "message", id: "msg_1", role: "assistant", status: "completed", content: [] }
    return sse([
      { type: "response.created", sequence_number: 0, response },
      { type: "response.output_item.added", sequence_number: 1, output_index: 0, item: message },
      {
        type: "response.output_text.delta",
        sequence_number: 2,
        item_id: "msg_1",
        output_index: 0,
        content_index: 0,
        delta: "Hi",
        logprobs: [],
      },
      {
        type: "response.output_item.done",
        sequence_number: 3,
        output_index: 0,
        item: { ...message, content: [{ type: "output_text", text: "Hi", annotations: [] }] },
      },
      {
        type: "response.completed",
        sequence_number: 4,
        response: { ...response, status: "completed", usage: responseUsage },
      },
    ])
  }
  if (url.pathname === "/openai/v1/images/generations")
    return Response.json({
      created: 1,
      data: [{ b64_json: "aGk=" }],
      usage: { input_tokens: 9, output_tokens: 14, ...billing },
    })
  if (url.pathname === "/openai/v1/responses")
    return Response.json({
      id: "resp_1",
      object: "response",
      created_at: 1,
      model: body.model,
      status: "completed",
      output: [
        {
          type: "message",
          id: "msg_1",
          role: "assistant",
          status: "completed",
          content: [{ type: "output_text", text: "Hi", annotations: [] }],
        },
      ],
      usage: responseUsage,
    })
  if (url.pathname === "/anthropic/v1/messages") {
    return Response.json({
      id: "msg_1",
      type: "message",
      role: "assistant",
      model: body.model,
      content: [{ type: "text", text: "Hi" }],
      stop_reason: "end_turn",
      usage: { input_tokens: 9, output_tokens: 14, ...billing },
    })
  }
  const chunk = { id: "c1", object: "chat.completion.chunk", created: 1, model: body.model }
  if (body.stream)
    return sse([
      { ...chunk, choices: [{ index: 0, delta: { role: "assistant", content: "Hi" }, finish_reason: null }] },
      { ...chunk, choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
      { ...chunk, choices: [], usage: { prompt_tokens: 9, completion_tokens: 14, total_tokens: 23, ...billing } },
    ])
  return Response.json({
    ...chunk,
    object: "chat.completion",
    choices: [{ index: 0, message: { role: "assistant", content: "Hi" }, finish_reason: "stop" }],
    usage: { prompt_tokens: 9, completion_tokens: 14, total_tokens: 23, ...billing },
  })
}

const opencode = createOpenCode({ apiKey: "test", baseURL: server.url.href })

describe("protocol", () => {
  test("guesses an unlisted model's protocol from the last part of its name", () => {
    expect(protocol("console-openrouter/anthropic/claude-sonnet-4-6")).toBe("messages")
    expect(protocol("console-azure/gpt-7")).toBe("responses")
    expect(protocol("console-vertex/gemini-9-pro")).toBe("google")
    expect(protocol("console-groq/gpt-oss-120b")).toBe("chat")
    expect(protocol("console-acme/some-model")).toBe("chat")
  })
})

describe("imageAPI", () => {
  test("guesses an unlisted model's API from the last part of its name", () => {
    expect(imageAPI("console-vertex/gemini-9-image")).toBe("google")
    expect(imageAPI("console-acme/grok-imagine-3")).toBe("xai")
    expect(imageAPI("console-acme/some-image-model")).toBe("openai")
  })
})

describe("output limit", () => {
  // @ai-sdk/anthropic sends max_tokens 4096 for a model it doesn't know, such as Qwen over Messages.
  test("a Messages model @ai-sdk/anthropic doesn't know gets its listed limit", async () => {
    const id = Object.keys(outputLimits).find((id) => !id.includes("claude"))
    if (id === undefined) return
    await generateText({ model: opencode.messages(id), prompt: "hi" })
    expect(requests.at(-1)?.body.max_tokens).toBe(outputLimits[id])
    await generateText({ model: opencode.messages(id), prompt: "hi", maxOutputTokens: 100 })
    expect(requests.at(-1)?.body.max_tokens).toBe(100)
  })
})

describe("responses", () => {
  // OpenCode refuses item references, which @ai-sdk/openai sends for earlier turns unless store is off.
  test("a later turn replays earlier output whole, not as item references", async () => {
    const model = opencode.responses("gpt-5.6-sol")
    const first = await generateText({ model, prompt: "hi" })
    await generateText({
      model,
      messages: [{ role: "user", content: "hi" }, ...first.response.messages, { role: "user", content: "again" }],
    })
    const body = requests.at(-1)?.body
    expect(body?.store).toBe(false)
    expect(JSON.stringify(body?.input)).not.toContain("item_reference")
  })
})

describe("session", () => {
  test("a call's sessionId goes out as x-opencode-session, not in the body", async () => {
    await generateText({
      model: opencode.chat("deepseek-v4.1-flash"),
      prompt: "hi",
      providerOptions: { opencode: { sessionId: "ses_call" } },
    })
    expect(requests.at(-1)?.headers.get("x-opencode-session")).toBe("ses_call")
    expect(requests.at(-1)?.body).not.toHaveProperty("sessionId")
  })

  test("the provider's sessionId applies to calls that name none", async () => {
    const provider = createOpenCode({ apiKey: "test", baseURL: server.url.href, sessionId: "ses_default" })
    await generateText({ model: provider("claude-haiku-4-5"), prompt: "hi" })
    expect(requests.at(-1)?.headers.get("x-opencode-session")).toBe("ses_default")
    await generateText({ model: opencode("claude-haiku-4-5"), prompt: "hi" })
    expect(requests.at(-1)?.headers.get("x-opencode-session")).toBeNull()
  })
})

describe("go", () => {
  test("Go's models go to Go's paths, without the opencode-go/ prefix", async () => {
    await generateText({ model: opencode.go("some-model"), prompt: "hi" })
    expect(requests.at(-1)?.path).toBe("/go/openai/v1/chat/completions")
    expect(requests.at(-1)?.body.model).toBe("some-model")
    await generateText({ model: opencode.go("opencode-go/claude-x"), prompt: "hi" })
    expect(requests.at(-1)?.path).toBe("/go/anthropic/v1/messages")
    expect(requests.at(-1)?.body.model).toBe("claude-x")
  })

  test("Go's embedding and decision models carry the session too", async () => {
    const providerOptions = { opencode: { sessionId: "ses_go" } }
    const embedded = await embed({ model: opencode.go.embeddingModel("some-embedding"), value: "hi", providerOptions })
    expect(requests.at(-1)?.path).toBe("/go/openai/v1/embeddings")
    expect(requests.at(-1)?.headers.get("x-opencode-session")).toBe("ses_go")
    expect(embedded.providerMetadata?.opencode?.usage).toEqual(usage)
    await experimental_decide({
      model: opencode.go.decisionModel("some-decision"),
      state: "The checkout page is blank.",
      questions: { is_bug: { type: "boolean", instructions: "Is this a software defect?" } },
      providerOptions,
    })
    expect(requests.at(-1)?.path).toBe("/go/openai/v1/decisions")
    expect(requests.at(-1)?.headers.get("x-opencode-session")).toBe("ses_go")
  })

  test("Go has no image models", () => {
    expect(() => opencode.go.imageModel("gpt-image-2.5-sunburst")).toThrow("OpenCode Go serves no image models.")
  })
})

describe("connection", () => {
  const acme = opencode.connection("conn_acme")

  test("a connection's models go to its URL, in the API their name suggests", async () => {
    await generateText({ model: acme("some-model"), prompt: "hi" })
    expect(requests.at(-1)?.path).toBe("/custom/conn_acme/v1/chat/completions")
    await generateText({ model: acme("anthropic/claude-x"), prompt: "hi" })
    expect(requests.at(-1)?.path).toBe("/custom/conn_acme/v1/messages")
    expect(requests.at(-1)?.body.model).toBe("anthropic/claude-x")
    const generated = await generateText({ model: acme("gemini-x"), prompt: "hi" })
    expect(requests.at(-1)?.path).toBe("/custom/conn_acme/v1beta/models/gemini-x:generateContent")
    expect(generated.providerMetadata?.opencode?.usage).toEqual(usage)
  })

  test("a connection's embedding and image models go to its URL", async () => {
    await embed({ model: acme.embeddingModel("some-embedding"), value: "hi" })
    expect(requests.at(-1)?.path).toBe("/custom/conn_acme/v1/embeddings")
    await generateImage({ model: acme.imageModel("some-image-model"), prompt: "a dot" })
    expect(requests.at(-1)?.path).toBe("/custom/conn_acme/v1/images/generations")
  })

  test("a connection has no decision models", () => {
    expect(() => acme.decisionModel("jev-1.14")).toThrow("Provider connections serve no decision models.")
  })
})

describe("requestId", () => {
  test("each kind of response carries its x-opencode-log-id", async () => {
    const generated = await generateText({ model: opencode.chat("some-model"), prompt: "hi" })
    expect(generated.providerMetadata?.opencode?.requestId).toBe("log_1")
    const streamed = streamText({ model: opencode.responses("gpt-5.6-sol"), prompt: "hi" })
    await streamed.consumeStream()
    expect((await streamed.providerMetadata)?.opencode?.requestId).toBe("log_1")
    const embedded = await embed({ model: opencode.embeddingModel("some-embedding"), value: "hi" })
    expect(embedded.providerMetadata?.opencode?.requestId).toBe("log_1")
    const image = await generateImage({ model: opencode.imageModel("gpt-image-2.5-sunburst"), prompt: "a dot" })
    expect(image.calls[0].providerMetadata?.opencode).toMatchObject({ requestId: "log_1" })
  })
})

describe("usage", () => {
  test("a Responses stream reports it from response.completed", async () => {
    const result = streamText({ model: opencode.responses("gpt-5.6-sol"), prompt: "hi" })
    expect(await result.text).toBe("Hi")
    expect((await result.providerMetadata)?.opencode?.usage).toEqual(usage)
  })

  test("Gemini reports it from usageMetadata, generated and streamed", async () => {
    const generated = await generateText({ model: opencode.google("gemini-3.5-flash"), prompt: "hi" })
    expect(generated.providerMetadata?.opencode?.usage).toEqual(usage)
    const streamed = streamText({ model: opencode.google("gemini-3.5-flash"), prompt: "hi" })
    await streamed.consumeStream()
    expect((await streamed.providerMetadata)?.opencode?.usage).toEqual(usage)
  })

  test("a decision reports it", async () => {
    const result = await experimental_decide({
      model: opencode.decisionModel("jev-1.14"),
      state: "The checkout page is blank after clicking Pay.",
      questions: { is_bug: { type: "boolean", instructions: "Is this a software defect?" } },
    })
    expect(requests.at(-1)?.path).toBe("/openai/v1/decisions")
    expect(result.answers.is_bug).toMatchObject({ probability: 0.9 })
    expect(result.providerMetadata?.opencode?.usage).toEqual(usage)
  })

  test("an embedding reports it", async () => {
    const result = await embed({ model: opencode.embeddingModel("text-embedding-3-small"), value: "hi" })
    expect(result.providerMetadata?.opencode?.usage).toEqual(usage)
  })

  test("Google and xAI image responses report it on their call", async () => {
    for (const [id, path] of [
      ["gemini-9-image", "/google/v1beta/models/gemini-9-image:generateContent"],
      ["grok-imagine-9", "/xai/v1/images/generations"],
    ]) {
      const result = await generateImage({ model: opencode.imageModel(id), prompt: "a dot" })
      expect(requests.at(-1)?.path).toBe(path)
      expect(result.calls[0].providerMetadata?.opencode).toEqual({ images: [{}], requestId: "log_1", usage })
    }
  })

  // generateImage keeps only `images` from a provider's top-level metadata, so the usage is on each call.
  test("an image response reports it on its call", async () => {
    const result = await generateImage({ model: opencode.imageModel("gpt-image-2.5-sunburst"), prompt: "a dot" })
    expect(requests.at(-1)?.path).toBe("/openai/v1/images/generations")
    expect(result.calls[0].providerMetadata?.opencode).toEqual({ images: [{}], requestId: "log_1", usage })
  })

  test("generate reports OpenCode's billing in providerMetadata.opencode.usage", async () => {
    const result = await generateText({ model: opencode.chat("deepseek-v4.1-flash"), prompt: "hi" })
    expect(result.providerMetadata?.opencode?.usage).toEqual(usage)
  })

  test("a stream reports it on finish", async () => {
    const result = streamText({ model: opencode.chat("deepseek-v4.1-flash"), prompt: "hi" })
    await result.consumeStream()
    expect((await result.providerMetadata)?.opencode?.usage).toEqual(usage)
  })

  test("a stream passes raw chunks on only when the caller asks", async () => {
    const parts = (includeRawChunks: boolean) =>
      opencode
        .chat("deepseek-v4.1-flash")
        .doStream({ prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }], includeRawChunks })
        .then((result) => Array.fromAsync(result.stream))
    expect((await parts(false)).some((part) => part.type === "raw")).toBe(false)
    expect((await parts(true)).some((part) => part.type === "raw")).toBe(true)
  })

  test("a model's native protocol carries it too", async () => {
    const result = await generateText({ model: opencode("claude-haiku-4-5"), prompt: "hi" })
    expect(requests.at(-1)?.path).toBe("/anthropic/v1/messages")
    expect(result.providerMetadata?.opencode?.usage).toEqual(usage)
  })
})
