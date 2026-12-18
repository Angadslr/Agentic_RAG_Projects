from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from dotenv import load_dotenv
import os
import asyncio

from openai import AsyncOpenAI

#Optional: disable OpenAI dashboard tracing so no OpenAI key/account is needed
set_tracing_disabled(True)
#load_dotenv()

local_client = AsyncOpenAI(base_url = "http://localhost:11434/v1",
                           api_key="ollama")
local_model = OpenAIChatCompletionsModel(
    model="gemma3:4b",
    openai_client = local_client,)

instructions = """
You are a research planning assistant.

**TASK INSTRUCTIONS**
- You will be given a research topic.
- Your task is to provide a plan on how to research this topic.
- Output 5 concise tasks (5 workds per line) to your plan.
"""

agent = Agent(
    name="Research Planner",
    instructions= instructions,
    model= local_model,
    )
input = "learn about AI agents"

async def main():
    result = await Runner.run(agent,input= input,)
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())
