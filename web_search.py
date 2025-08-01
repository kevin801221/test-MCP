import asyncio
from autogen_ext.models.ollama import OllamaChatCompletionClient

from autogen_agentchat.teams import SelectorGroupChat
from autogen_ext.agents.web_surfer import MultimodalWebSurfer
from autogen_agentchat.agents import UserProxyAgent, AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.ui import Console

import os
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelFamily

from termcolor import colored

model_client = OpenAIChatCompletionClient(
    model="gpt-3.5-turbo",
    base_url=os.getenv("OPENAI_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": False,
        "family": ModelFamily.O1
    },
)

async def main():

    websurfer_agent = MultimodalWebSurfer(
        name="websurfer_agent",
        description="一個通過瀏覽網頁來完成任務的Agent",
        model_client=model_client,
        headless=False,
    )
    
    assistant_agent = AssistantAgent(
        name="assistant_agent",
        description="一個驗證並總結信息的Agent",
        system_message="""你是一個任務驗證助手，正與 websurfer_agent 協作完成任務。
        在每個階段，請檢查任務是否已按照用戶要求完成。
        如果 websurfer_agent 回應，但任務尚未完成，請回覆剩餘待辦事項並說「keep going」。
        只有當任務完全完成後，請總結並提供一個詳細的最終答案，直接回應用戶的任務要求，然後回覆 TERMINATE.""",
        model_client=model_client
    )
    
    user_proxy = UserProxyAgent(
        name="user_proxy",
        description="僅在 assistant_agent 無法驗證 websurfer_agent 提供的信息時，才需要諮詢的人工用戶",
    )
    
    selector_prompt = """你是角色扮演遊戲的協調者。以下角色可用：{roles}。
對於給定的任務，websurfer_agent 將負責通過瀏覽網頁來獲取信息，而 assistant_agent 將負責驗證 websurfer_agent 提供的信息，並總結出最終答案以呈現給用戶。
如果任務需要人類用戶的協助（例如提供反饋、偏好或任務陷入停滯），請選擇 user_proxy 角色來提供必要的信息。

閱讀以下對話，然後從 {participants} 中選擇下一個角色進行扮演。只返回角色名稱。

{history}

閱讀以上對話，然後從 {participants} 中選擇下一個角色進行扮演。只返回角色名稱。
    """

    termination = MaxMessageTermination(max_messages=20) | TextMentionTermination("TERMINATE")

    team = SelectorGroupChat(
        [websurfer_agent, assistant_agent, user_proxy],
        selector_prompt=selector_prompt,
        model_client=model_client,
        termination_condition=termination
    )
    
    task="Who is Francois Cholley? Is he a researcher? Provide a detailed list of his recent research papers"
    team.run_stream(task=task)
    await Console(team.run_stream(task=task))
    
asyncio.run(main())