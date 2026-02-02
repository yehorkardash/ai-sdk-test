import { createAgent, HumanMessage, tool, ToolRuntime } from "langchain";
import { createChatModel, ExampleN8nChatModel } from "./generic-chat-model";
import { OpenAIChatModel } from "./openai-chat-model";
import z from "zod";

import dotenv from "dotenv";
dotenv.config();

async function main() {
  const chatModel = new ExampleN8nChatModel("model-v1");

  const getWeather = tool(
    ({ city }, config: ToolRuntime) => {
      return `It's always sunny in ${city}!`;
    },
    {
      name: "get_weather",
      description: "Get weather for a given city.",
      schema: z.object({
        city: z.string(),
      }),
    }
  );

  const openaiChatModel = new OpenAIChatModel("gpt-4o", {
    apiKey:
      process.env.OPENAI_API_KEY,
  });
  const agent = createAgent({
    model: createChatModel(openaiChatModel).toLangChain(),
    tools: [getWeather],
  });

  console.log(
    await agent.invoke({
      messages: [new HumanMessage("What is the weather in Tokyo?")],
    })
  );

  for await (const chunk of await agent.stream(
    { messages: [{ role: "user", content: "what is the weather in sf" }] },
    { streamMode: "updates" }
)) {
    const [step, content] = Object.entries(chunk)[0];
    console.log(`step: ${step}`);
    console.log(`content: ${JSON.stringify(content, null, 2)}`);
}
}

main();