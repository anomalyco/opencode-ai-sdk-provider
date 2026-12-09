# @opencode/ai-sdk-provider

The [OpenCode](https://opencode.ai) inference provider for [AI SDK](https://ai-sdk.dev). One key reaches
every model OpenCode serves, OpenCode Go, and your workspace's own provider connections, and every response says what
it cost.

```sh
npm install @opencode/ai-sdk-provider ai
```

```ts
import { opencode } from "@opencode/ai-sdk-provider"
import { generateText } from "ai"

const { text, providerMetadata } = await generateText({
  model: opencode("kimi-k3"),
  prompt: "Write a haiku about the sea.",
})

providerMetadata?.opencode?.usage
// { cost: 0.00041, listCost: 0.00041, billingSource: "balance", tokens: { input: 12, output: 24, ... } }
```

The key is read from `OPENCODE_API_KEY`: a service account key from your workspace in the
[OpenCode Console](https://opencode.ai/console). `createOpenCode` takes `apiKey`, `baseURL`, `headers`,
`fetch` and `sessionId` to configure another instance:

```ts
import { createOpenCode } from "@opencode/ai-sdk-provider"

const opencode = createOpenCode({ apiKey: process.env.MY_OPENCODE_KEY })
```

On Cloudflare Workers without `nodejs_compat` there's no `process.env`, so pass `apiKey` from the Worker's `env`.

## Models

`opencode(id)` takes any model ID OpenCode lists:

```ts
opencode("glm-5.3")
opencode("deepseek-v4.1-flash")
opencode("claude-sonnet-5-5")
```

`opencode.connection(id)` is one of your workspace's provider connections, by the connection ID on its page in the
Console (`conn_…`), billed to the connection's own key. It has language, embedding and image models, picking each
model's API by its name; OpenCode translates a request in another API to the one the connection's model takes:

```ts
const openrouter = opencode.connection("conn_01JX…")
await generateText({ model: openrouter("moonshotai/kimi-k3"), prompt: "…" })
```

`opencode.go` is OpenCode Go: its language, embedding and decision models, on Go's own paths and billed to the Go
subscription's allowance. It has the same methods as `opencode` except `imageModel`, since Go serves no image models.
Go needs an active subscription and a session ID per conversation. Pass it per call, or once for every call the
provider makes:

```ts
await generateText({
  model: opencode.go("glm-5.3"),
  prompt: "…",
  providerOptions: { opencode: { sessionId: conversationID } },
})

const opencode = createOpenCode({ sessionId: conversationID })
await embed({ model: opencode.go.embeddingModel("qwen3-embedding-8b"), value: "…" })
```

It goes out as the `x-opencode-session` header. Send one for any conversation, not only on Go: OpenCode routes a
session's requests together so its prompt cache stays warm.

Each model is called through its native API, so reasoning, prompt caching and tools work as they do with the model's
own provider: Claude through Anthropic Messages, GPT through OpenAI Responses, Gemini through `generateContent`, and
the rest through Chat Completions. The package lists every model OpenCode served when it was released; any other model,
such as a workspace connection's, is matched by name (`claude-*`, `gpt-*`, `gemini-*`, else Chat Completions).
OpenCode translates a request sent in another API, so every model works whichever API it's sent in. To choose one:

```ts
opencode.messages("qwen3.6-plus")
opencode.responses(id)
opencode.chat(id)
opencode.google(id)
```

Embeddings use OpenAI's embeddings API for every embedding model:

```ts
import { embed } from "ai"

const { embedding, providerMetadata } = await embed({
  model: opencode.embeddingModel("qwen3-embedding-8b"),
  value: "sunny day at the beach",
})
```

Image models use their own images API: OpenAI Images for `gpt-image-*`, Gemini `generateContent` for `gemini-*`,
and xAI Images for `grok-imagine-*`:

```ts
import { generateImage } from "ai"

const { image, calls } = await generateImage({
  model: opencode.imageModel("gemini-nano-banana-2.1"),
  prompt: "A lighthouse at dusk",
})
```

Decision models answer questions about a state with `experimental_decide`, through OpenAI's Decisions API, which
OpenCode translates for every decision model:

```ts
import { experimental_decide as decide } from "ai"

const { answers } = await decide({
  model: opencode.decisionModel("jev-1.14"),
  state: { ticket: "My checkout page is blank after I click Pay." },
  questions: { is_bug: { type: "boolean", instructions: "Is the customer reporting a software defect?" } },
})
answers.is_bug.probability // 0.93
```

## Usage

Every response reports what the request cost at `providerMetadata.opencode.usage`. A stream reports it when it
finishes.

```ts
const { providerMetadata } = await generateText({ model: opencode("kimi-k3"), prompt: "Say hi" })

providerMetadata?.opencode?.usage
// { cost: 0.00041, listCost: 0.00041, billingSource: "balance", tokens: { input: 12, output: 24, ... } }
```

- `cost`: USD charged to your balance, `0` when the model is free or Go covers it. For a connected provider, an
  estimate of what that provider charges.
- `listCost`: USD at the model's list price.
- `billingSource`: `free`, `balance`, `go`, `go-plus` or `byok`.
- `tokens`: the tokens billed.

`generateImage` reports it on each call, at `calls[i].providerMetadata.opencode.usage`.
`providerMetadata.opencode.requestId` is the ID OpenCode logged the request under: include it when you contact
support.

## License

MIT
