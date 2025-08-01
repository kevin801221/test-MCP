import asyncio
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination, ExternalTermination

from autogen_agentchat.teams import RoundRobinGroupChat
from termcolor import colored

from autogen_agentchat.base import TaskResult
from autogen_agentchat.ui import Console

model_client = OllamaChatCompletionClient(
    model="qwen2.5:32b-instruct-q4_K_M"
)

async def writer_team():
    
    Story_writer = AssistantAgent(
        name="Story_writer",
        model_client=model_client,
        system_message="You are a helpful AI assistant which write the story for kids. Keep the story short."
    )
    
    Story_reviewer = AssistantAgent(
        name="Story_reviewer",
        model_client=model_client,
        system_message="You are a helpful AI assistant which Provides constructive feedback on Kids stories to add a postive impactful ending. Respond with 'APPROVE' to when your feedbacks are addressed."
    )
    
    text_termination = TextMentionTermination("APPROVE")
    # team = RoundRobinGroupChat(
    #     [Story_writer, Story_reviewer],
    #     termination_condition=text_termination
    # )
    
    # result = await team.run(task="寫一個關於獅子的故事")
    # print(colored(result, "green"))
    # async for message in team.run_stream(task="寫一個關於獅子的故事"):
    #     if isinstance(message, TaskResult):
    #         print(colored(f"\nStop Reason: {message.stop_reason}", "magenta"))
    #     else:
    #         print(colored(f"\n{message}", "green"))
    
    # await Console(team.run_stream(task="寫一個關於獅子的故事"))
    
    # await team.reset()
    
    external_termination = ExternalTermination()
    team = RoundRobinGroupChat(
        [Story_writer, Story_reviewer],
        termination_condition=external_termination | text_termination
    )
    
    run = asyncio.create_task(Console(team.run_stream(task="寫一個關於斑馬的故事")))
    
    await asyncio.sleep(0.1)
    
    external_termination.set()
    
    await run
    
    await Console(team.run_stream(task="將這個故事用中文唐詩風格寫一遍"))

asyncio.run(writer_team())
