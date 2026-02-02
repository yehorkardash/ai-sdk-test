# Architecture: generic-chat-model.ts

This document describes the flow and structure of the generic chat model layer in `generic-chat-model.ts`. The module defines a **provider-agnostic chat interface** (N8n) and a **LangChain adapter** so that different LLM backends can be used through a single abstraction.

---

## 1. Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         LangChain / other frameworks                    │
│  BaseMessage[]  →  LangchainAdapter  →  N8nMessage[]  →  N8nChatModel   │
│  AIMessage/ChatResult  ←  N8nGenerateResult / N8nStreamChunk            │
└─────────────────────────────────────────────────────────────────────────┘
```

- **N8n** = neutral message/config/tool format used inside this layer.
- **N8nChatModel** = interface implemented by concrete providers (e.g. OpenAI via `openai-chat-model.ts`).
- **LangchainAdapter** = wraps any `N8nChatModel` so it can be used as a LangChain `BaseChatModel`.

---

## 2. Type Structure

### 2.1 Configuration

| Type | Purpose |
|------|--------|
| `N8nChatModelConfig` | Generation options: `maxTokens`, `temperature`, `topP`, `topK`, `presencePenalty`, `frequencyPenalty`, `stopSequences`, `seed`, `maxRetries`, `timeout`, `abortSignal`, `headers`, `tools`, `toolChoice`, `providerOptions`. |

### 2.2 Messages

| Type | Purpose |
|------|--------|
| `N8nMessageRole` | `"system" \| "user" \| "assistant" \| "tool"`. |
| `N8nContent` | Union of content block types. |
| `N8nContentText` | `{ type: "text", text, metadata? }`. |
| `N8nContentReasoning` | `{ type: "reasoning", text, metadata? }`. |
| `N8nContentFile` | `{ type: "file", mediaType, data, metadata? }`. |
| `N8nContentToolCall` | `{ type: "tool-call", toolCallId, toolName, input, metadata? }`. |
| `N8nContentToolResult` | `{ type: "tool-result", toolCallId, result, isError?, metadata? }`. |
| `N8nMessage` | `{ role, content, name?, toolCallId?, toolCalls? }`. |

A single LangChain message with multiple content blocks (e.g. text + tool_call) is converted to **multiple** `N8nMessage` values (one per block).

### 2.3 Tools

| Type | Purpose |
|------|--------|
| `N8nTool` | `name`, `description?`, `parameters` (JSON Schema or Zod), `strict?`, `execute?`. |
| `N8nToolChoice` | `"auto" \| "required" \| "none" \| { type: "tool", toolName }`. |
| `N8nToolCall` | `id`, `name`, `arguments`, `argumentsRaw?`. |
| `N8nToolResult` | `toolCallId`, `toolName`, `result`, `isError?`. |
| `JSONSchema` | Recursive schema type for tool parameters. |

### 2.4 Results

| Type | Purpose |
|------|--------|
| `N8nGenerateResult` | `id?`, `text`, `finishReason?`, `usage?`, `toolCalls?`, `rawResponse?`. |
| `N8nStreamChunk` | `type`: `"text-delta" \| "tool-call-delta" \| "finish" \| "error"`, plus optional `textDelta`, `toolCallDelta`, `finishReason`, `usage`, `error`. |

---

## 3. Data Flow

### 3.1 LangChain → N8n (inbound)

1. **Entry:** `LangchainAdapter._generate(messages: BaseMessage[], options)` or `_streamResponseChunks(...)`.
2. **Conversion:** Each `BaseMessage` is converted with `convertToN8nMessage(msg)`:
   - Message type → `convertToN8nRole()` → `N8nMessageRole`.
   - If `msg.content` is a string → one `N8nMessage` with `content: { type: "text", text }`.
   - If `msg.content` is an array of blocks → one `N8nMessage` per block (text, reasoning, file, tool_call, tool-result), all with the same role.
3. **Result:** `N8nMessage[]` (possibly flattened from `(N8nMessage | N8nMessage[])[]`).
4. **Call:** `genericModel.generate(genericMessages, options)` or `genericModel.stream(...)`.

### 3.2 N8n → LangChain (outbound)

1. **From model:** `N8nGenerateResult` (or stream of `N8nStreamChunk`).
2. **Adapter:**
   - **Non-stream:** Build one `AIMessage` from `result.text`, `result.usage`, `result.id`; return `ChatResult` with `generations: [{ text, message }]` and `llmOutput`.
   - **Stream:** For each chunk, if `type === "text-delta"` and `textDelta` is set, yield `ChatGenerationChunk` with `AIMessageChunk` and call `runManager?.handleLLMNewToken`.
3. **Tool calls:** If the backend returns `toolCalls` in `N8nGenerateResult`, the adapter can be extended to attach them to `AIMessage.tool_calls`; current code focuses on `result.text` and usage.

### 3.3 Tool binding (LangChain)

1. **Entry:** `LangchainAdapter.bindTools(tools: BindToolsInput[])`.
2. **Conversion:** Each tool is converted with `toN8nTool(tool)` (supports LangChain `StructuredToolInterface`, `DynamicStructuredTool`, or `FunctionDefinition`).
3. **New model:** `genericModel.withTools(genericTools)` returns a new N8n model instance with tools attached.
4. **New adapter:** A new `LangchainAdapter` wraps that model and is returned as the bound LangChain chat model.

---

## 4. Component Roles

### 4.1 Message conversion (internal)

- **`convertToN8nRole(role: MessageType): N8nMessageRole`**  
  Maps LangChain message type to N8n role.
- **`convertToN8nMessage(msg: BaseMessage): N8nMessage | N8nMessage[]`**  
  Maps one `BaseMessage` to one or more `N8nMessage` (one per content block when content is structured).

### 4.2 Tool conversion (exported)

- **`toN8nTool(tool: BindToolsInput): N8nTool`**  
  Converts LangChain/OpenAI-style tool to `N8nTool` (including `execute` when available).
- **`toLangChainTool(tool: N8nTool)`**  
  Converts N8n tool to LangChain function-tool shape.
- **`toAnthropicTool(tool: N8nTool)`**  
  Converts N8n tool to Anthropic tool shape.
- **`toProviderToolChoice(choice, provider)`**  
  Maps `N8nToolChoice` to provider-specific value (`"openai"` | `"anthropic"` | `"google"`).

### 4.3 Schema / arguments (exported)

- **`zodToJsonSchema(schema)`**  
  Converts Zod schema to JSON Schema (used by providers that need JSON Schema for tools).
- **`parseToolArguments(argumentsString)`**  
  Safe parse of tool arguments string to `Record<string, unknown>`.
- **`validateToolArguments(args, schema)`**  
  Validates args against a `JSONSchema`; returns `{ valid, errors }`.

### 4.4 N8n chat model contract

- **`N8nChatModel<TConfig>`**  
  Interface: `provider`, `modelId`, `defaultConfig?`, `generate(messages, config?)`, `stream(messages, config?)`, `withTools(tools)`.
- **`BaseN8nChatModel<TConfig>`**  
  Abstract base: holds `provider`, `modelId`, `defaultConfig`, `tools`; implements `withTools` (shallow copy + append tools), `getTools()`, `mergeConfig(config?)`. Subclasses implement `generate` and `stream`.

### 4.5 LangChain adapter

- **`LangchainAdapter<CallOptions>`**  
  Extends LangChain `BaseChatModel<CallOptions, AIMessageChunk>`:
  - **`_generate`:** `BaseMessage[]` → `convertToN8nMessage` → `genericModel.generate` → build `AIMessage` and `ChatResult`.
  - **`_streamResponseChunks`:** Same message conversion, then consume `genericModel.stream` and yield `ChatGenerationChunk` for each `text-delta`.
  - **`bindTools`:** `toN8nTool` → `genericModel.withTools` → new `LangchainAdapter` around new model.
  - **`_llmType()`:** returns `"generic-chat-model"`.

### 4.6 Factory and example

- **`createChatModel(genericModel: N8nChatModel)`**  
  Returns `{ generic: genericModel, toLangChain() }` so callers can keep the N8n model and/or get a LangChain adapter.
- **`ExampleN8nChatModel`**  
  Concrete `BaseN8nChatModel` with stub `generate`/`stream` for testing or as a template.

---

## 5. File and dependency layout

```
generic-chat-model.ts     ← N8n types, conversions, BaseN8nChatModel, LangchainAdapter
openai-chat-model.ts      ← OpenAIChatModel (extends BaseN8nChatModel), uses Responses API
```

- **generic-chat-model.ts** depends on: `@langchain/core` (messages, tools, chat model base, outputs, runnables), `zod/v3`.
- **openai-chat-model.ts** depends on: `openai`, `zod/v3`, and types/functions from `generic-chat-model.ts` (e.g. `BaseN8nChatModel`, N8n message/tool/result types, `zodToJsonSchema`, `parseToolArguments`).

---

## 6. Summary diagram

```
                    ┌──────────────────┐
                    │  LangChain       │
                    │  BaseMessage[]   │
                    └────────┬─────────┘
                             │ convertToN8nMessage
                             ▼
                    ┌──────────────────┐
                    │  N8nMessage[]    │
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
     ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
     │ Example     │ │ OpenAI      │ │ Other        │
     │ N8nChatModel│ │ ChatModel   │ │ N8nChatModel │
     └──────┬──────┘ └──────┬──────┘ └──────┬──────┘
            │               │               │
            └───────────────┼───────────────┘
                            │ generate() / stream()
                            ▼
                    ┌──────────────────┐
                    │ N8nGenerateResult │
                    │ / N8nStreamChunk  │
                    └────────┬─────────┘
                             │ LangchainAdapter
                             ▼
                    ┌──────────────────┐
                    │ ChatResult       │
                    │ / AIMessageChunk │
                    └──────────────────┘
```

This architecture keeps provider-specific logic (e.g. OpenAI Responses API, tool-call handling) in separate modules while sharing a single message/tool/result contract and a single LangChain integration path in `generic-chat-model.ts`.
