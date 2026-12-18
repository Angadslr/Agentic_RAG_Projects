from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled, ModelSettings
from dotenv import load_dotenv
import os
import asyncio
from pydantic import BaseModel, ConfigDict
from typing import TypedDict

from openai import AsyncOpenAI

#Optional: disable OpenAI dashboard tracing so no OpenAI key/account is needed
set_tracing_disabled(True)
load_dotenv()



class Task(TypedDict):
    id: int
    description: str



class ResearchPlanModel(BaseModel):
    tasks: list[Task]
    """Numbered Tasks for research."""
    model_config = ConfigDict(extra='forbid')
    
        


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
- Output 5 concise tasks (5 words per line) to your plan.
"""

agent = Agent(
    name="Research Planner",
    instructions= instructions,
    model= local_model,
    model_settings= ModelSettings(
        temperature = 0.0,
        max_tokens= 150,
        top_p=1.0,
        frequency_penalty=0.5,
        presence_penalty=0.5,
    ),
    output_type=ResearchPlanModel,
)
input = "learn about AI agents"

async def main():
    result = await Runner.run(agent,input= input,)
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())
