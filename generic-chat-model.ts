import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import {
  BaseLanguageModelInput,
  FunctionDefinition,
} from "@langchain/core/language_models/base";
import {
  BaseChatModel,
  BindToolsInput,
} from "@langchain/core/language_models/chat_models";
import {
  AIMessage,
  AIMessageChunk,
  BaseMessage,
  ContentBlock,
  MessageType,
} from "@langchain/core/messages";
import { ChatGenerationChunk, ChatResult } from "@langchain/core/outputs";
import { Runnable } from "@langchain/core/runnables";
import {
  DynamicStructuredTool,
  StructuredToolInterface,
} from "@langchain/core/tools";
import { ZodEffects, ZodTypeAny } from "zod/v3";

// Placeholder types for when packages are not installed
// Replace these with actual imports above when you install the packages

/**
 * N8n configuration options for chat model generation
 */
export interface N8nChatModelConfig {
  /**
   * Maximum number of tokens to generate
   */
  maxTokens?: number;

  /**
   * Temperature setting for randomness (typically 0-2)
   */
  temperature?: number;

  /**
   * Nucleus sampling - probability mass to consider (0-1)
   */
  topP?: number;

  /**
   * Top-K sampling - number of top tokens to consider
   */
  topK?: number;

  /**
   * Presence penalty to reduce repetition of information (-1 to 1)
   */
  presencePenalty?: number;

  /**
   * Frequency penalty to reduce repetition of words/phrases (-1 to 1)
   */
  frequencyPenalty?: number;

  /**
   * Stop sequences to halt generation
   */
  stopSequences?: string[];

  /**
   * Seed for deterministic generation
   */
  seed?: number;

  /**
   * Maximum number of retries on failure
   */
  maxRetries?: number;

  /**
   * Request timeout in milliseconds
   */
  timeout?: number;

  /**
   * Abort signal for cancellation
   */
  abortSignal?: AbortSignal;

  /**
   * Additional HTTP headers
   */
  headers?: Record<string, string | undefined>;

  /**
   * Tools available for the model to call
   */
  tools?: N8nTool[];

  /**
   * How the model should use tools
   */
  toolChoice?: N8nToolChoice;

  /**
   * Provider-specific options
   */
  providerOptions?: Record<string, unknown>;
}

/**
 * N8n message format that can be converted to framework-specific formats
 */

type N8nMessageRole = "system" | "user" | "assistant" | "tool";

type N8nContent =
  | N8nContentText
  | N8nContentToolCall
  | N8nContentToolResult
  | N8nContentReasoning
  | N8nContentFile;

export type N8nContentText = {
  type: "text";

  /**
   * The text content.
   */
  text: string;

  metadata?: Record<string, unknown>;
};
export type N8nContentReasoning = {
  type: "reasoning";
  text: string;
  metadata?: Record<string, unknown>;
};

export type N8nContentFile = {
  type: "file";

  /**
   * The IANA media type of the file, e.g. `image/png` or `audio/mp3`.
   *
   * @see https://www.iana.org/assignments/media-types/media-types.xhtml
   */
  mediaType: string;

  /**
   * Generated file data as base64 encoded strings or binary data.
   *
   * The file data should be returned without any unnecessary conversion.
   * If the API returns base64 encoded strings, the file data should be returned
   * as base64 encoded strings. If the API returns binary data, the file data should
   * be returned as binary data.
   */
  data: string | Uint8Array;

  /**
   * Optional provider-specific metadata for the file part.
   */
  metadata?: Record<string, unknown>;
};

export type N8nContentToolCall = {
  type: "tool-call";

  /**
   * The identifier of the tool call. It must be unique across all tool calls.
   */
  toolCallId: string;

  /**
   * The name of the tool that should be called.
   */
  toolName: string;

  /**
   * Stringified JSON object with the tool call arguments. Must match the
   * parameters schema of the tool.
   */
  input: string;

  /**
   * Additional provider-specific metadata for the tool call.
   */
  metadata?: Record<string, unknown>;
};

export type N8nContentToolResult = {
  type: "tool-result";

  /**
   * The ID of the tool call that this result is associated with.
   */
  toolCallId: string;

  /**
   * Result of the tool call. This is a JSON-serializable object.
   */
  result: any;

  /**
   * Optional flag if the result is an error or an error message.
   */
  isError?: boolean;

  /**
   * Additional provider-specific metadata for the tool result.
   */
  metadata?: Record<string, unknown>;
};

export interface N8nMessage {
  role: N8nMessageRole;
  content: N8nContent;
  name?: string;

  /**
   * Message ID from the provider
   */
  id?: string;

  /**
   * For tool result messages - ID of the tool call this is responding to
   */
  toolCallId?: string;

  /**
   * Additional provider-specific data
   */
  additional_kwargs?: Record<string, unknown>;

  /**
   * Metadata about the response from the provider
   */
  response_metadata?: Record<string, unknown>;

  toolCalls?: any[];
}

function convertToN8nRole(role: MessageType): N8nMessageRole {
  switch (role) {
    case "system":
      return "system";
    case "user":
      return "user";
    case "assistant":
      return "assistant";
    case "tool":
      return "tool";
    default:
      return "user";
  }
}

function convertToN8nMessage(
  msg: BaseMessage
): N8nMessage | N8nMessage[] {
  // Handle ToolMessage specially
  if (msg._getType() === "tool") {
    const toolCallId = (msg as any).tool_call_id;
    return {
      role: "tool",
      content: {
        type: "tool-result",
        toolCallId: toolCallId,
        result: typeof msg.content === "string" ? msg.content : msg.content,
        isError: false,
      },
      toolCallId,
    };
  }

  // Handle AIMessage with tool_calls property
  if (msg._getType() === "ai" && "tool_calls" in msg && Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
    const messages: N8nMessage[] = [];
    
    // Preserve response_metadata and additional_kwargs on the first message
    const response_metadata = msg.response_metadata;
    const additional_kwargs = msg.additional_kwargs;
    const messageId = msg.id;
    
    // First add text content if present
    if (typeof msg.content === "string" && msg.content.length > 0) {
      messages.push({
        role: "assistant",
        content: {
          type: "text",
          text: msg.content,
        },
        id: messageId,
        response_metadata,
        additional_kwargs,
      });
    } else {
      // If no text content, create a message with response_metadata for reconstruction
      messages.push({
        role: "assistant",
        content: {
          type: "text",
          text: "",
        },
        id: messageId,
        response_metadata,
        additional_kwargs,
      });
    }
    
    // Don't add tool calls as separate messages - they're already in response_metadata.output
    // This prevents duplication and ensures proper reconstruction
    
    return messages;
  }

  if (typeof msg.content === "string") {
    const genericMsg: N8nMessage = {
      role: convertToN8nRole(msg._getType()),
      content: {
        type: "text",
        text: msg.content,
        metadata: msg.additional_kwargs,
      },
    };

    return genericMsg;
  } else {
    const blocks = Array.isArray(msg.content) ? msg.content : [msg.content];
    const genericMessages: N8nMessage[] = blocks
      .map((block) => {
        let content: N8nContent | null = null;
        if (block.type === "text") {
          const textBlock = block as ContentBlock.Text;
          content = {
            type: "text",
            text: textBlock.text,
            metadata: textBlock.additional_kwargs as
              | Record<string, unknown>
              | undefined,
          };
        }
        if (block.type === "reasoning") {
          const reasoningBlock = block as ContentBlock.Reasoning;
          content = {
            type: "reasoning",
            text: reasoningBlock.reasoning,
            metadata: reasoningBlock.additional_kwargs as
              | Record<string, unknown>
              | undefined,
          };
        }
        if (block.type === "file") {
          const fileBlock = block as ContentBlock.Multimodal.File;
          content = {
            type: "file",
            mediaType: fileBlock.mimeType!,
            data: fileBlock.data!,
            metadata: fileBlock.additional_kwargs as
              | Record<string, unknown>
              | undefined,
          };
        }
        if (block.type === "tool_call") {
          const toolCallBlock = block as ContentBlock.Tools.ToolCall;
          content = {
            type: "tool-call",
            toolCallId: toolCallBlock.id!,
            toolName: toolCallBlock.name!,
            input: JSON.stringify(toolCallBlock.args),
          };
        }
        if (block.type === "tool-result") {
          const toolResultBlock =
            block as ContentBlock.Tools.ServerToolCallResult;
          content = {
            type: "tool-result",
            toolCallId: toolResultBlock.toolCallId,
            result: toolResultBlock.output,
            isError: toolResultBlock.status === "error",
            metadata: toolResultBlock.additional_kwargs as
              | Record<string, unknown>
              | undefined,
          };
        }
        if (!content) {
          return null;
        }
        return {
          role: convertToN8nRole(msg._getType()),
          content: content,
        };
      })
      .filter((msg): msg is N8nMessage => msg !== null);
    return genericMessages;
  }
}
// =============================================================================
// Tool Conversion Functions
// =============================================================================

/**
 * Convert various tool formats to N8nTool
 * Supports LangChain BindToolsInput, OpenAI-style tools, and custom formats
 */
export function toN8nTool(tool: BindToolsInput): N8nTool {
  if ("schema" in tool && "invoke" in tool) {
    const structuredTool = tool as StructuredToolInterface;
    return {
      name: structuredTool.name,
      description: structuredTool.description,
      parameters: structuredTool.schema as ZodTypeAny | JSONSchema,
      execute: async (args: any) => {
        return await structuredTool.invoke(args);
      },
    };
  }
  if ("schema" in tool && "func" in tool) {
    const structuredTool = tool as DynamicStructuredTool;
    return {
      name: structuredTool.name,
      description: structuredTool.description,
      parameters: structuredTool.schema as ZodTypeAny | JSONSchema,
      execute: async (args: any) => {
        return await structuredTool.func(args);
      },
    };
  }
  if ("name" in tool && "schema" in tool) {
    const structuredTool = tool as StructuredToolInterface;
    return {
      name: structuredTool.name,
      description: structuredTool.description,
      parameters: structuredTool.schema as ZodTypeAny | JSONSchema,
    };
  }
  if ("function" in tool && "type" in tool && tool.type === "function") {
    const functionTool = tool as FunctionDefinition;
    return {
      name: functionTool.name,
      description: functionTool.description,
      parameters: functionTool.parameters as JSONSchema,
    };
  }

  throw new Error(
    `Unable to convert tool to N8nTool: ${JSON.stringify(tool)}`
  );
}

/**
 * Convert N8nTool to LangChain tool format
 */
export function toLangChainTool(tool: N8nTool): any {
  return {
    type: "function" as const,
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.parameters,
      strict: tool.strict,
    },
  };
}

/**
 * Convert N8nTool to Anthropic tool format
 */
export function toAnthropicTool(tool: N8nTool): any {
  return {
    name: tool.name,
    description: tool.description,
    input_schema: tool.parameters,
  };
}

/**
 * Convert N8nToolChoice to provider-specific format
 */
export function toProviderToolChoice(
  choice: N8nToolChoice | undefined,
  provider: "openai" | "anthropic" | "google"
): any {
  if (!choice) return undefined;

  if (choice === "auto") {
    return provider === "anthropic" ? { type: "auto" } : "auto";
  }

  if (choice === "required") {
    if (provider === "openai") return "required";
    if (provider === "anthropic") return { type: "any" };
    if (provider === "google") return "any";
  }

  if (choice === "none") {
    if (provider === "openai") return "none";
    if (provider === "anthropic")
      return { type: "auto", disable_parallel_tool_use: true };
    return "none";
  }

  // Specific tool choice
  if (typeof choice === "object" && choice.type === "tool") {
    if (provider === "openai") {
      return {
        type: "function",
        function: { name: choice.toolName },
      };
    }
    if (provider === "anthropic") {
      return {
        type: "tool",
        name: choice.toolName,
      };
    }
  }

  return choice;
}

/**
 * Helper function to convert Zod schema to JSON Schema
 * This is a simplified version - for production use a proper library like zod-to-json-schema
 */
export function zodToJsonSchema(schema: any): JSONSchema {
  // Simplified conversion - in production, use zod-to-json-schema package
  if (schema._def) {
    const def = schema._def;

    if (def.typeName === "ZodObject") {
      const properties: Record<string, JSONSchema> = {};
      const required: string[] = [];

      for (const [key, value] of Object.entries(def.shape || {})) {
        properties[key] = zodToJsonSchema(value);
        if (!(value as any)._def?.isOptional) {
          required.push(key);
        }
      }

      return {
        type: "object",
        properties,
        required: required.length > 0 ? required : undefined,
        description: def.description,
      };
    }

    if (def.typeName === "ZodString") {
      return { type: "string", description: def.description };
    }

    if (def.typeName === "ZodNumber") {
      return { type: "number", description: def.description };
    }

    if (def.typeName === "ZodBoolean") {
      return { type: "boolean", description: def.description };
    }

    if (def.typeName === "ZodArray") {
      return {
        type: "array",
        items: zodToJsonSchema(def.type),
        description: def.description,
      };
    }
  }

  return { type: "object", properties: {} };
}

/**
 * Parse tool arguments from string (with error handling)
 */
export function parseToolArguments(
  argumentsString: string
): Record<string, unknown> {
  try {
    return JSON.parse(argumentsString);
  } catch (error) {
    console.error("Failed to parse tool arguments:", argumentsString);
    return {};
  }
}

// =============================================================================
// Type Definitions
// =============================================================================

/**
 * JSON Schema type for tool parameters
 */
export type JSONSchema = {
  type?: string;
  properties?: Record<string, JSONSchema>;
  items?: JSONSchema;
  required?: string[];
  description?: string;
  enum?: any[];
  default?: any;
  [key: string]: any;
};

/**
 * N8n tool definition
 */
export interface N8nTool {
  /**
   * The name of the tool/function
   */
  name: string;

  /**
   * Description of what the tool does
   */
  description?: string;

  /**
   * JSON or Zod schema describing the tool's parameters
   */
  parameters: JSONSchema | ZodTypeAny | ZodEffects<ZodTypeAny>;

  /**
   * Whether this tool should be called strictly according to schema
   */
  strict?: boolean;

  execute?: (args: any) => Promise<string | Record<string, unknown>>;
}

/**
 * Tool choice configuration
 */
export type N8nToolChoice =
  | "auto" // Model decides whether to call tools
  | "required" // Model must call at least one tool
  | "none" // Model must not call any tools
  | {
      type: "tool";
      toolName: string; // Force call of specific tool
    };

/**
 * Tool call from the model
 */
export interface N8nToolCall {
  /**
   * Unique identifier for this tool call
   */
  id: string;

  /**
   * Name of the tool being called
   */
  name: string;

  /**
   * Arguments passed to the tool (parsed JSON)
   */
  arguments: Record<string, unknown>;

  /**
   * Raw arguments string (before parsing)
   */
  argumentsRaw?: string;
}

/**
 * Result from executing a tool
 */
export interface N8nToolResult {
  /**
   * ID of the tool call this result corresponds to
   */
  toolCallId: string;

  /**
   * Name of the tool that was called
   */
  toolName: string;

  /**
   * Result from the tool execution
   */
  result: string | Record<string, unknown>;

  /**
   * Whether the tool execution was successful
   */
  isError?: boolean;
}

/**
 * N8n generation result
 */
export interface N8nGenerateResult {
  id?: string;
  text: string;
  finishReason?:
    | "stop"
    | "length"
    | "content-filter"
    | "tool-calls"
    | "error"
    | "other"
    | string;
  usage?: {
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
    input_token_details?: {
      cache_read?: number;
    };
    output_token_details?: {
      reasoning?: number;
    };
  };
  /**
   * Tool calls made by the model
   */
  toolCalls?: N8nToolCall[];
  /**
   * The generated message (for compatibility with LangChain)
   */
  message?: N8nMessage;
  /**
   * Additional provider-specific data
   */
  additional_kwargs?: Record<string, unknown>;
  /**
   * Metadata about the response from the provider
   */
  response_metadata?: Record<string, unknown>;
  rawResponse?: unknown;
}

/**
 * N8n stream chunk
 */
export interface N8nStreamChunk {
  type: "text-delta" | "tool-call-delta" | "finish" | "error";
  textDelta?: string;
  toolCallDelta?: {
    id?: string;
    name?: string;
    argumentsDelta?: string;
  };
  finishReason?: string;
  usage?: {
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
  };
  error?: unknown;
}

/**
 * N8n chat model interface
 */
export interface N8nChatModel<
  TConfig extends N8nChatModelConfig = N8nChatModelConfig
> {
  /**
   * Provider identifier (e.g., 'openai', 'anthropic', 'google')
   */
  provider: string;

  /**
   * Model identifier (e.g., 'gpt-4', 'claude-3-sonnet')
   */
  modelId: string;

  /**
   * Default configuration for the model
   */
  defaultConfig?: TConfig;

  /**
   * Generate a completion (non-streaming)
   */
  generate(
    messages: (N8nMessage | N8nMessage[])[],
    config?: TConfig
  ): Promise<N8nGenerateResult>;

  /**
   * Generate a completion (streaming)
   */
  stream(
    messages: (N8nMessage | N8nMessage[])[],
    config?: TConfig
  ): AsyncIterable<N8nStreamChunk>;

  /**
   * Bind tools to the model for tool calling
   */
  withTools(tools: N8nTool[]): N8nChatModel<TConfig>;

  /**
   * Bind structured output schema
   */
  withStructuredOutput?(
    schema: Record<string, unknown>
  ): N8nChatModel<TConfig>;
}

/**
 * Abstract base class for generic chat models
 */
export abstract class BaseN8nChatModel<
  TConfig extends N8nChatModelConfig = N8nChatModelConfig
> implements N8nChatModel<TConfig>
{
  constructor(
    public provider: string,
    public modelId: string,
    public defaultConfig?: TConfig,
    protected tools: N8nTool[] = []
  ) {}

  abstract generate(
    messages: N8nMessage[],
    config?: TConfig
  ): Promise<N8nGenerateResult>;

  abstract stream(
    messages: N8nMessage[],
    config?: TConfig
  ): AsyncIterable<N8nStreamChunk>;

  /**
   * Bind tools to the model. Returns a new instance with tools attached.
   * Subclasses should override this to return their own type if needed.
   */
  withTools(tools: N8nTool[]): N8nChatModel<TConfig> {
    // Create a shallow copy with new tools
    const newInstance = Object.create(Object.getPrototypeOf(this));
    Object.assign(newInstance, this);
    newInstance.tools = [...this.tools, ...tools];
    return newInstance;
  }

  /**
   * Get all bound tools
   */
  getTools(): N8nTool[] {
    return [...this.tools];
  }
  /**
   * Merge configuration with defaults
   */
  protected mergeConfig(config?: TConfig): N8nChatModelConfig {
    return {
      ...this.defaultConfig,
      ...config,
    };
  }
}

export class LangchainAdapter<
  CallOptions extends N8nChatModelConfig
> extends BaseChatModel<CallOptions, AIMessageChunk> {
  constructor(private genericModel: N8nChatModel) {
    super({});
  }

  _llmType(): string {
    return "generic-chat-model";
  }

  async _generate(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"]
  ): Promise<ChatResult> {
    // Convert LangChain messages to generic messages
    const genericMessages = messages.flatMap(convertToN8nMessage);
    // Call generic model
    const result = await this.genericModel.generate(genericMessages, options);

    // Build content blocks for the message
    const content: ContentBlock[] = [];
    if (result.text) {
      content.push({
        type: "text",
        text: result.text,
      });
    }

    // Build usage metadata
    const usage_metadata = result.usage
      ? {
          input_tokens: result.usage.promptTokens ?? 0,
          output_tokens: result.usage.completionTokens ?? 0,
          total_tokens: result.usage.totalTokens ?? 0,
          input_token_details: result.usage.input_token_details,
          output_token_details: result.usage.output_token_details,
        }
      : undefined;

    // Convert tool calls to LangChain format
    const tool_calls =
      result.toolCalls?.map((tc) => ({
        id: tc.id,
        name: tc.name,
        args: tc.arguments,
        type: "tool_call" as const,
      })) ?? [];

    // Convert back to LangChain format
    const aiMessage = new AIMessage({
      content: content.length > 0 ? content : result.text,
      usage_metadata,
      response_metadata: {
        ...result.response_metadata,
        model: this.genericModel.modelId,
        provider: this.genericModel.provider,
      },
      additional_kwargs: result.additional_kwargs ?? {},
      id: result.id,
      tool_calls,
    });

    return {
      generations: [
        {
          text: result.text,
          message: aiMessage,
        },
      ],
      llmOutput: {
        id: result.id,
        estimatedTokenUsage: usage_metadata,
      },
    };
  }

  async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun
  ): AsyncGenerator<ChatGenerationChunk> {
    const genericMessages = messages.flatMap(convertToN8nMessage);
    const stream = this.genericModel.stream(genericMessages, options);

    for await (const chunk of stream) {
      if (chunk.type === "text-delta" && chunk.textDelta) {
        const content: any[] = [
          {
            type: "text",
            text: chunk.textDelta,
          },
        ];

        const chunkResult = new ChatGenerationChunk({
          message: new AIMessageChunk({
            content,
            usage_metadata: chunk.usage
              ? {
                  input_tokens: chunk.usage.promptTokens ?? 0,
                  output_tokens: chunk.usage.completionTokens ?? 0,
                  total_tokens: chunk.usage.totalTokens ?? 0,
                }
              : undefined,
          }),
          text: chunk.textDelta,
        });
        yield chunkResult;
        await runManager?.handleLLMNewToken(
          chunkResult.text ?? "",
          {
            prompt: 0,
            completion: 0,
          },
          undefined,
          undefined,
          undefined,
          { chunk: chunkResult }
        );
      } else if (chunk.type === "tool-call-delta" && chunk.toolCallDelta) {
        const tool_call_chunks = [
          {
            type: "tool_call_chunk" as const,
            id: chunk.toolCallDelta.id,
            name: chunk.toolCallDelta.name,
            args: chunk.toolCallDelta.argumentsDelta,
            index: 0,
          },
        ];

        const chunkResult = new ChatGenerationChunk({
          message: new AIMessageChunk({
            content: "",
            tool_call_chunks,
          }),
          text: "",
        });
        yield chunkResult;
      } else if (chunk.type === "finish") {
        const usage_metadata = chunk.usage
          ? {
              input_tokens: chunk.usage.promptTokens ?? 0,
              output_tokens: chunk.usage.completionTokens ?? 0,
              total_tokens: chunk.usage.totalTokens ?? 0,
            }
          : undefined;

        const chunkResult = new ChatGenerationChunk({
          message: new AIMessageChunk({
            content: "",
            usage_metadata,
            response_metadata: {
              finish_reason: chunk.finishReason,
            },
          }),
          text: "",
          generationInfo: {
            finish_reason: chunk.finishReason,
          },
        });
        yield chunkResult;
      }
    }
  }

  bindTools(
    tools: BindToolsInput[]
  ): Runnable<BaseLanguageModelInput, AIMessageChunk, CallOptions> {
    // Convert tools to generic format
    const genericTools = tools.map(toN8nTool);

    // Create a new adapter with bound tools
    const newN8nModel = this.genericModel.withTools(genericTools);
    const newAdapter = new LangchainAdapter(newN8nModel);

    return newAdapter as any;
  }
}

/**
 * Factory function to create a generic chat model and get adapters
 */
export function createChatModel(genericModel: N8nChatModel) {
  return {
    /**
     * The original generic model
     */
    generic: genericModel,

    /**
     * Get LangChain adapter
     */
    toLangChain() {
      return new LangchainAdapter(genericModel);
    },
  };
}

/**
 * Example implementation of a generic chat model
 */
export class ExampleN8nChatModel extends BaseN8nChatModel {
  constructor(modelId: string, config?: N8nChatModelConfig) {
    super("example-provider", modelId, config);
  }

  async generate(
    messages: N8nMessage[],
    config?: N8nChatModelConfig
  ): Promise<N8nGenerateResult> {
    const mergedConfig = this.mergeConfig(config);

    // Your actual implementation here
    // This is just a placeholder
    return {
      text: "Example response",
      finishReason: "stop",
      usage: {
        promptTokens: 10,
        completionTokens: 5,
        totalTokens: 15,
      },
    };
  }

  async *stream(
    messages: N8nMessage[],
    config?: N8nChatModelConfig
  ): AsyncIterable<N8nStreamChunk> {
    const mergedConfig = this.mergeConfig(config);

    // Your actual streaming implementation here
    // This is just a placeholder
    yield {
      type: "text-delta",
      textDelta: "Example ",
    };
    yield {
      type: "text-delta",
      textDelta: "streaming ",
    };
    yield {
      type: "text-delta",
      textDelta: "response",
    };
    yield {
      type: "finish",
      finishReason: "stop",
      usage: {
        promptTokens: 10,
        completionTokens: 5,
        totalTokens: 15,
      },
    };
  }
}
