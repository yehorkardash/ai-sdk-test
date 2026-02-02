import OpenAI from "openai";
import {
  BaseN8nChatModel,
  N8nChatModelConfig,
  N8nContentFile,
  N8nContentReasoning,
  N8nContentText,
  N8nContentToolCall,
  N8nContentToolResult,
  N8nGenerateResult,
  N8nMessage,
  N8nStreamChunk,
  N8nTool,
  N8nToolCall,
  N8nToolChoice,
  parseToolArguments,
} from "./generic-chat-model";

// =============================================================================
// OpenAI Responses API – input/output conversion
// =============================================================================

type ResponsesInputItem =
  | { role: "user"; content: string }
  | { role: "user"; content: Array<{ type: "input_text"; text: string }> }
  | {
      type: "message";
      role: "assistant";
      content: Array<{ type: "output_text"; text: string }>;
    }
  | {
      type: "function_call";
      call_id: string;
      name: string;
      arguments: string;
    }
  | { type: "function_call_output"; call_id: string; output: string };

/**
 * Convert N8nMessage[] to OpenAI Responses API input and instructions.
 * @see https://platform.openai.com/docs/api-reference/responses/create
 */
function genericMessagesToResponsesInput(messages: N8nMessage[]): {
  instructions?: string;
  input: string | ResponsesInputItem[];
} {
  const instructionsParts: string[] = [];
  const inputItems: ResponsesInputItem[] = [];

  for (const msg of messages) {
    if (msg.role === "system") {
      if (msg.content.type === "text") {
        instructionsParts.push((msg.content as N8nContentText).text);
      }
      continue;
    }

    if (msg.role === "user") {
      if (msg.content.type === "text") {
        inputItems.push({
          role: "user",
          content: (msg.content as N8nContentText).text,
        });
      } else if (msg.content.type === "file") {
        const file = msg.content as N8nContentFile;
        inputItems.push({
          role: "user",
          content: [
            {
              type: "input_text",
              text: `[Image: ${file.mediaType}]`,
            },
          ],
        });
      }
      continue;
    }

    if (msg.role === "assistant") {
      if (msg.content.type === "text") {
        inputItems.push({
          type: "message",
          role: "assistant",
          content: [
            {
              type: "output_text",
              text: (msg.content as N8nContentText).text,
            },
          ],
        });
      } else if (msg.content.type === "tool-call") {
        const tc = msg.content as N8nContentToolCall;
        inputItems.push({
          type: "function_call",
          call_id: tc.toolCallId,
          name: tc.toolName,
          arguments: tc.input,
        });
      } else if (msg.content.type === "reasoning") {
        inputItems.push({
          type: "message",
          role: "assistant",
          content: [
            {
              type: "output_text",
              text: (msg.content as N8nContentReasoning).text,
            },
          ],
        });
      }
      continue;
    }

    if (msg.role === "tool") {
      if (msg.content.type === "tool-result") {
        const tr = msg.content as N8nContentToolResult;
        const output =
          typeof tr.result === "string" ? tr.result : JSON.stringify(tr.result);
        inputItems.push({
          type: "function_call_output",
          call_id: tr.toolCallId,
          output,
        });
      }
    }
  }

  const instructions =
    instructionsParts.length > 0 ? instructionsParts.join("\n\n") : undefined;

  const single = inputItems[0];
  if (
    inputItems.length === 1 &&
    single &&
    "role" in single &&
    single.role === "user" &&
    typeof single.content === "string"
  ) {
    return { instructions, input: single.content };
  }
  return { instructions, input: inputItems };
}

/**
 * Convert N8nTool to OpenAI Responses API function tool format.
 */
function genericToolToResponsesTool(tool: N8nTool): {
  type: "function";
  name: string;
  description?: string;
  parameters: Record<string, unknown>;
  strict?: boolean;
} {
  const rawParameters = tool.parameters;
  const parameters =
    "toJSONSchema" in rawParameters
      ? rawParameters.toJSONSchema()
      : rawParameters;
  return {
    type: "function",
    name: tool.name,
    description: tool.description,
    parameters: parameters as Record<string, unknown>,
    strict: tool.strict,
  };
}

/**
 * Convert N8nToolChoice to OpenAI Responses API tool_choice.
 */
function genericToolChoiceToResponses(
  choice: N8nToolChoice | undefined
):
  | "auto"
  | "required"
  | "none"
  | { type: "function"; name: string }
  | undefined {
  if (!choice) return undefined;
  if (choice === "auto") return "auto";
  if (choice === "required") return "required";
  if (choice === "none") return "none";
  if (typeof choice === "object" && choice.type === "tool") {
    return { type: "function", name: choice.toolName };
  }
  return undefined;
}

/**
 * Parse Responses API output array into text and tool calls.
 */
function parseResponsesOutput(output: unknown[]): {
  text: string;
  toolCalls: N8nToolCall[];
} {
  let text = "";
  const toolCalls: N8nToolCall[] = [];

  for (const item of output) {
    const o = item as Record<string, unknown>;
    if (o.type === "message" && o.role === "assistant") {
      const content = (o.content as Array<Record<string, unknown>>) ?? [];
      for (const block of content) {
        if (block.type === "output_text" && typeof block.text === "string") {
          text += block.text;
        }
      }
    }
    if (o.type === "function_call") {
      toolCalls.push({
        id: (o.call_id as string) ?? (o.id as string),
        name: (o.name as string) ?? "",
        arguments: parseToolArguments((o.arguments as string) ?? "{}"),
        argumentsRaw: (o.arguments as string) ?? undefined,
      });
    }
  }

  return { text, toolCalls };
}

/**
 * Convert Responses API output array to N8nMessage[] (assistant turn).
 * Extracts message with output_text and each function_call as separate content.
 */
function outputToAssistantMessages(output: unknown[]): N8nMessage[] {
  const messages: N8nMessage[] = [];
  for (const item of output) {
    const o = item as Record<string, unknown>;
    if (o.type === "message" && o.role === "assistant") {
      const content = (o.content as Array<Record<string, unknown>>) ?? [];
      for (const block of content) {
        if (block.type === "output_text" && typeof block.text === "string") {
          messages.push({
            role: "assistant",
            content: { type: "text", text: block.text },
          });
        }
      }
    }
    if (o.type === "function_call") {
      messages.push({
        role: "assistant",
        content: {
          type: "tool-call",
          toolCallId: (o.call_id as string) ?? (o.id as string),
          toolName: (o.name as string) ?? "",
          input: (o.arguments as string) ?? "{}",
        },
      });
    }
  }
  return messages;
}

/**
 * Execute tool calls using bound tools and return tool-result messages.
 */
async function executeToolCalls(
  toolCalls: N8nToolCall[],
  tools: N8nTool[]
): Promise<N8nMessage[]> {
  const results: N8nMessage[] = [];
  const toolMap = new Map(tools.map((t) => [t.name, t]));

  for (const call of toolCalls) {
    const tool = toolMap.get(call.name);
    let result: string | Record<string, unknown>;
    let isError = false;

    if (!tool) {
      result = { error: `Unknown tool: ${call.name}` };
      isError = true;
    } else if (!tool.execute) {
      result = { error: `Tool ${call.name} has no execute function` };
      isError = true;
    } else {
      try {
        const out = await tool.execute(call.arguments);
        result =
          typeof out === "string" ? out : (out as Record<string, unknown>);
      } catch (err) {
        result = {
          error: err instanceof Error ? err.message : String(err),
        };
        isError = true;
      }
    }

    console.log("result of tool call", result);
    results.push({
      role: "tool",
      content: {
        type: "tool-result",
        toolCallId: call.id,
        result,
        isError,
      },
    });
  }

  return results;
}

// =============================================================================
// OpenAI Chat Model (Responses API)
// =============================================================================

export interface OpenAIChatModelConfig extends N8nChatModelConfig {
  /**
   * OpenAI API key (defaults to process.env.OPENAI_API_KEY)
   */
  apiKey?: string;

  /**
   * Base URL for the API (optional, for proxies)
   */
  baseURL?: string;

  /**
   * Maximum number of tool-call roundtrips before stopping.
   * When the model returns tool calls, they are executed and sent back until
   * the model returns a final text response or this limit is reached.
   * @default 10
   */
  maxToolRoundtrips?: number;
}

/**
 * N8n chat model implementation using the OpenAI Responses API.
 * Supports text, tools (function calling), and streaming.
 * @see https://platform.openai.com/docs/api-reference/responses/create
 */
export class OpenAIChatModel extends BaseN8nChatModel<OpenAIChatModelConfig> {
  private client: OpenAI;

  constructor(modelId: string = "gpt-4o", config?: OpenAIChatModelConfig) {
    super("openai", modelId, config);
    const apiKey = config?.apiKey ?? process.env.OPENAI_API_KEY;
    if (!apiKey) {
      throw new Error(
        "OpenAI API key is required. Set OPENAI_API_KEY or pass apiKey in config."
      );
    }
    this.client = new OpenAI({
      apiKey,
      baseURL: config?.baseURL,
    });
  }

  async generate(
    messages: N8nMessage[],
    config?: OpenAIChatModelConfig
  ): Promise<N8nGenerateResult> {
    const merged = this.mergeConfig(config) as OpenAIChatModelConfig;
    const boundTools = merged.tools ?? this.tools;
    const toolsForApi =
      boundTools.length > 0
        ? boundTools.map(genericToolToResponsesTool)
        : undefined;
    const tool_choice = genericToolChoiceToResponses(
      merged.toolChoice ?? (toolsForApi?.length ? "auto" : undefined)
    );
    const maxRoundtrips = merged.maxToolRoundtrips ?? 10;

    let currentMessages: N8nMessage[] = [...messages];
    let totalUsage = {
      promptTokens: 0,
      completionTokens: 0,
      totalTokens: 0,
    };
    let lastResponse: {
      id?: string;
      status?: string;
      output?: unknown[];
    } = {};
    let lastText = "";
    let lastToolCalls: N8nToolCall[] = [];
    let lastFinishReason: N8nGenerateResult["finishReason"] = "stop";

    for (let round = 0; round < maxRoundtrips; round++) {
      const { instructions, input } =
        genericMessagesToResponsesInput(currentMessages);

      const response = (await this.client.responses.create({
        model: this.modelId,
        input,
        instructions: instructions ?? undefined,
        max_output_tokens: merged.maxTokens,
        temperature: merged.temperature,
        top_p: merged.topP,
        tools: toolsForApi,
        tool_choice,
        parallel_tool_calls: true,
        store: false,
      } as Parameters<OpenAI["responses"]["create"]>[0])) as {
        id?: string;
        status?: string;
        usage?: {
          input_tokens?: number;
          output_tokens?: number;
          total_tokens?: number;
        };
        output?: unknown[];
      };

      lastResponse = response;
      const usage = response.usage;
      if (usage) {
        totalUsage.promptTokens += usage.input_tokens ?? 0;
        totalUsage.completionTokens += usage.output_tokens ?? 0;
        totalUsage.totalTokens += usage.total_tokens ?? 0;
      }

      const output = (response.output ?? []) as unknown[];
      const { text, toolCalls } = parseResponsesOutput(output);
      lastText = text;
      lastToolCalls = toolCalls;
      lastFinishReason = "stop";
      if (response.status === "incomplete") {
        lastFinishReason = "length";
      }

      if (toolCalls.length === 0) {
        return {
          id: lastResponse.id,
          text: lastText || "",
          finishReason: lastFinishReason,
          usage: totalUsage,
          rawResponse: lastResponse,
        };
      }

      const assistantMessages = outputToAssistantMessages(output);
      const toolResultMessages = await executeToolCalls(toolCalls, boundTools);
      currentMessages = [
        ...currentMessages,
        ...assistantMessages,
        ...toolResultMessages,
      ];
    }

    return {
      id: lastResponse.id,
      text: lastText || "",
      finishReason: "length",
      usage: totalUsage,
      rawResponse: lastResponse,
    };
  }

  async *stream(
    messages: N8nMessage[],
    config?: OpenAIChatModelConfig
  ): AsyncIterable<N8nStreamChunk> {
    const merged = this.mergeConfig(config) as OpenAIChatModelConfig;
    const { instructions, input } = genericMessagesToResponsesInput(messages);

    const tools =
      (merged.tools ?? this.tools).length > 0
        ? (merged.tools ?? this.tools).map(genericToolToResponsesTool)
        : undefined;
    const tool_choice = genericToolChoiceToResponses(
      merged.toolChoice ?? (tools?.length ? "auto" : undefined)
    );

    const stream = await this.client.responses.create({
      model: this.modelId,
      input,
      instructions: instructions ?? undefined,
      max_output_tokens: merged.maxTokens,
      temperature: merged.temperature,
      top_p: merged.topP,
      tools,
      tool_choice,
      parallel_tool_calls: true,
      store: false,
      stream: true,
    } as Parameters<OpenAI["responses"]["create"]>[0]);

    const toolCallBuffers: Record<number, { name: string; arguments: string }> =
      {};

    for await (const event of stream as AsyncIterable<
      Record<string, unknown>
    >) {
      const type = event.type as string | undefined;

      if (type === "response.output_text.delta") {
        const delta = event.delta as string | undefined;
        if (delta) {
          yield { type: "text-delta", textDelta: delta };
        }
      }

      if (type === "response.output_item.added") {
        const item = event.item as Record<string, unknown> | undefined;
        if (item?.type === "function_call") {
          const idx = (event.output_index as number) ?? 0;
          toolCallBuffers[idx] = {
            name: (item.name as string) ?? "",
            arguments: (item.arguments as string) ?? "",
          };
        }
      }

      if (type === "response.function_call_arguments.delta") {
        const idx = (event.output_index as number) ?? 0;
        const delta = event.delta as string | undefined;
        if (toolCallBuffers[idx] && delta) {
          toolCallBuffers[idx].arguments += delta;
        }
      }

      if (type === "response.output_item.done") {
        const item = event.item as Record<string, unknown> | undefined;
        if (item?.type === "function_call") {
          const idx = (event.output_index as number) ?? 0;
          const buf = toolCallBuffers[idx];
          if (buf) {
            yield {
              type: "tool-call-delta",
              toolCallDelta: {
                id: (item.call_id as string) ?? (item.id as string),
                name: buf.name,
                argumentsDelta: buf.arguments,
              },
            };
          }
        }
      }

      if (type === "response.done") {
        const usage = (event.response as Record<string, unknown>)?.usage as
          | {
              input_tokens?: number;
              output_tokens?: number;
              total_tokens?: number;
            }
          | undefined;
        yield {
          type: "finish",
          finishReason: "stop",
          usage: usage
            ? {
                promptTokens: usage.input_tokens ?? 0,
                completionTokens: usage.output_tokens ?? 0,
                totalTokens: usage.total_tokens ?? 0,
              }
            : undefined,
        };
      }
    }
  }
}
