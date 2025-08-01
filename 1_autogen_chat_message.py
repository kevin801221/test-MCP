import asyncio
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_agentchat.agents import AssistantAgent

from autogen_agentchat.messages import TextMessage
from autogen_core import CancellationToken
from termcolor import colored

from autogen_agentchat.ui import Console

from pydantic import BaseModel
from typing import Literal

model_client = OllamaChatCompletionClient(
    model="qwen2.5:32b-instruct-q4_K_M"
)

def web_search(query: str) -> str:
    """Find information on the web"""
    return "AutoGen is a programming framework for building multi-agent applications."

agent = AssistantAgent(
    name="assistant",
    model_client=model_client,
    tools=[web_search],
    system_message="Use tools to solve tasks."
)

async def assistant_run():
    # async for message in agent.on_messages_stream([
    #     TextMessage(content="Find information on AutoGen", source="user")
    # ],
    #     cancellation_token=CancellationToken(),
    # ):
    #     print(colored(message, "green"))
    # print(colored(response.inner_messages, "green"))
    # print(colored(response.chat_message, "black", "on_green"))
    
    await Console(
        agent.on_messages_stream([TextMessage(content="Find information on AutoGen", source="user")], cancellation_token=CancellationToken()),
        output_stats=True
    )
    
asyncio.run(assistant_run())

class AgentResponse(BaseModel):
    thoughts: str
    emotion: Literal["happy", "sad", "neutral"]
    
model_client = OllamaChatCompletionClient(
    model="qwen2.5:32b-instruct-q4_K_M",
    response_format=AgentResponse,
)

agent = AssistantAgent(
    name="assistant",
    model_client=model_client,
    system_message="Categorize the input as happy, sad, or neutral following the JSON format.",
)

async def category_assistant():
    await Console(agent.run_stream(task="I am happy."))

asyncio.run(category_assistant())