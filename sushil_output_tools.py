from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
    ModelSettings,
    trace,
)
from dotenv import load_dotenv
import os
import asyncio
from openai.types.shared import Reasoning
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict
from typing_extensions import TypedDict

# Optional: disable OpenAI dashboard tracing so no OpenAI key/account is needed
set_tracing_disabled(True)
# load_dotenv()


class Task(TypedDict):
    step: int
    """Task Step."""
    research_source: str
    """The source to search."""
    description: str
    """Task Description."""


@function_tool
def get_research_sources() -> list[str]:
    """Provides a list of research sources."""
    search_sources = ["Wikipedia", "Google", "YouTube"]
    return search_sources


model_config = ConfigDict(extra="forbid")


class ResearchPlanModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tasks: list[Task]
    """Numbered tasks for research."""


local_client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

reasoning = Reasoning(effort="none")
#Use the max token other you will get an error!!!!!!
model_settings = ModelSettings(
    temperature=0.7,
    max_tokens=4096,
    top_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    reasoning=reasoning,
)

local_model = OpenAIChatCompletionsModel(
    model="qwen3:4b",
    openai_client=local_client,
    model_settings=model_settings,
)

instructions = """
You are a research planning assistant.

**TASK INSTRUCTIONS**
- You will be given a research topic.
- Begin by using the tool get_research_sources() to get
a list of available research sources.
- Constrain your research plan only to use the available research sources.
- Your task is to provide a plan for researching this topic.
- Output 5 concise tasks and specify which of the
 available research sources will be used for each task.
"""
agent = Agent(
    name="Research Planner",
    instructions=instructions,
    output_type=ResearchPlanModel,
    model=local_model,
    model_settings=model_settings,
    tools=[get_research_sources],
)
input = "learn about AI agents"


async def main():
    with trace("Deep Research Workflow"):
        result = await Runner.run(
            agent,
            input=input,
        )
        print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
