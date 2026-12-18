from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled, ModelSettings, function_tool, trace
from dotenv import load_dotenv
import os
import asyncio
from pydantic import BaseModel, ConfigDict
from typing import TypedDict
from pathlib import Path
from openai import AsyncOpenAI
from openai.types.shared import Reasoning
import sys
from agents.mcp import MCPServerStdio, MCPServerStdioParams
from agents import Agent, Runner

set_tracing_disabled(True)
load_dotenv()


local_client = AsyncOpenAI(base_url = "http://localhost:11434/v1",
                        api_key="ollama")

# SYSTEM PROMPT
instructions = """
You are a research planning assistant.

**TASK INSTRUCTIONS**
- You will be given a research topic.
- Begin by using the tool get_research_sources() to get a list of available research sources.
- Constrain your research plan only to use the available research sources.
- Your task is to provide a plan for researching this topic.
- Output 5 concise tasks and specify which of the available research sources will be used for each task.
"""



# REASONING NECCESSARY FOR THIS TASK
# CONSUMES TOO MUCH EFFORT TO COMPLETE TASK

reasoning = Reasoning(effort="none")


local_model = OpenAIChatCompletionsModel(
    model="qwen3:4b",
    openai_client = local_client,)



model_settings = ModelSettings(
    temperature=0.7,
    max_tokens=4096,
    top_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    reasoning=reasoning,
)





SCRIPT = Path(__file__).with_name(
    "MCP_server_sources.py").resolve()


async def main():
    async with MCPServerStdio(
        name="Research Tools",
        params=MCPServerStdioParams(
            command="mcp",
            args=["run", str(SCRIPT)],
        )

    ) as research_server:
        agent = Agent(
            name="Assistant",
            instructions="Use the research tools to perform research.",
            model= local_model,
            model_settings= model_settings,
            mcp_servers=[research_server],
        )

        print("Running: Get the available research sources")
        result = await Runner.run(
            agent,
            "Get the available research sources")
        print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())

