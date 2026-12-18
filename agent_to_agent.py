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
- Your task is to provide a plan on how to research this topic.
- Use the sequential thinking tool to plan the research.
- Output 5 concise tasks (5 workds per line) to your plan.
- Finally, use the filesystem tool to write the research plan as a text file in the given directory in filesystem.

"""



# REASONING NECCESSARY FOR THIS TASK
# CONSUMES TOO MUCH EFFORT TO COMPLETE TASK

reasoning = Reasoning(effort="none")


local_model = OpenAIChatCompletionsModel(
    model="qwen3:4b",
    openai_client = local_client,)



model_settings = ModelSettings(
    temperature=0.0,
    max_tokens=4096,
    top_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    reasoning=reasoning,
)


SCRIPT = Path(__file__).with_name(
    "MCP_server_sources.py").resolve()



servers = [
    MCPServerStdio(
        name = "Get Research Sources",
       params = MCPServerStdioParams(
            command="mcp",
            args=["run", str(SCRIPT)],
        ),
    ),

    
    MCPServerStdio(
        name="sequential-thinking",
            params={
                "command": "npx",
                "args": [
                        "-y",
                        "@modelcontextprotocol/server-sequential-thinking",
                ],
            }
    ),


    MCPServerStdio(
        name="filesystem",
            params={
                "command": "npx",
                "args": [
                        "-y",
                        "@modelcontextprotocol/server-filesystem",
                        "C:/junk"],
            },
    ),
]







async def main():
    async with(
        servers[0] as research_srv,
        servers[1] as thinking_srv,
        servers[2] as fs_srv,
    ):
        research_agent = Agent(
            name="Research Agent",
            instructions="""
        You are a research assistant.
        Your role is to find reserach sources.
        """,
        model= local_model,
        model_settings= model_settings,
        mcp_servers=[research_srv],
        )



        thinking_agent = Agent(
            name="Thinking Agent",
            instructions="""
        You are a research assistant.
        Your role is to plan the research.
        """,
        model= local_model,
        model_settings= model_settings,
        mcp_servers=[thinking_srv],
        )



        filesystem_agent = Agent(
            name="Filesystem Agent",
            instructions = """
        You are a research assistant.
        Your role is to write the research plan as a text file in the given argument in C:/junk
        """,
        model= local_model,
        model_settings= model_settings,
        mcp_servers=[fs_srv],
        )
        
        goal2 = """
        Produce a research plan to find the book:
        'The Hitchhiker's Guide to the Galaxy'
        """

        goal = """
            learn about AI agents"""

        # print("Running...", goal)
        # result = await Runner.run(agent, goal, max_turns=25)

        research_agent.mcp_servers = [research_srv]
        print("1. Research Result")
        research_result = await Runner.run(research_agent, goal, max_turns=5)
        print(research_result.final_output, "\n")

    

        print("2. Thinking Result")
        thinking_prompt = (
            f"Topic: {goal}"
            f"Sources:{research_result.final_output}"
            "Create a 5-task research plan."
        )
            
        thinking_agent.mcp_servers = [thinking_srv]
        thinking_result = await Runner.run(thinking_agent, thinking_prompt, max_turns=5)
        print(thinking_result.final_output, "\n")

        print("2. FS Result")

        fs_prompt = (
            "Write the following research plan to C:/junk/research_plan.txt:"
        )

        filesystem_agent.mcp_servers = [fs_srv]
        filesystem_result = await Runner.run(filesystem_agent, fs_prompt, max_turns=5)
        print(filesystem_result, "\n")



if __name__ == "__main__":
    asyncio.run(main())

