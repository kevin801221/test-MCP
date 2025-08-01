import asyncio
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_agentchat.ui import Console

from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.agents import AssistantAgent

from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination

model_client = OllamaChatCompletionClient(
    model="qwen2.5:32b-instruct-q4_K_M",
    # model="gemma3:27b-it-q4_K_M",
    model_capabilities={
        "json_output": False,
        "vision": False,
        "function_calling": True,
    }
)

def search_web_tool(query: str) -> str:
    if "2006-2007" in query:
        return """以下是邁阿密熱火隊球員在2006-2007賽季的總得分：
        烏杜尼斯·哈斯勒姆:844分
        德懷恩·韋德:1397分
        詹姆斯·波西:550分
        ..."""
    elif "2007-2008" in query:
        return "德懷恩·韋德在邁阿密熱火隊2007-2008賽季的總籃板數是214個。"
    elif "2008-2009" in query:
        return "德懷恩·韋德在邁阿密熱火隊2008-2009賽季的總籃板數是398個。"
    return "未找到相關數據"

def percentage_change_tool(start: float, end: float) -> float:
    return ((end - start) / start) * 100

async def websearch_analysis_team():
    
    planning_agent = AssistantAgent(
        name="PlanningAgent",
        description="用於規劃任務的代理,應該在接到新任務時首先介入",
        model_client=model_client,
        system_message="""
        你是一個planning agent。
        你的工作任務是將複雜任務分解成較小，可管理的子任務。
        你的團隊成員包括:
        Web search agent: 負責網絡信息的搜索
        Data analyst: 執行數據計算及分析
        
        你只是負責規劃和委派任務，並不會親自執行任何的操作。
        
        分配任務的時候請使用如下格式:
        1. <agent> : <task>
        
        所有任務完成之後，你需要總結所有的發現，並且迴應"TERMINATE"。
        """
    )
    
    web_search_agent = AssistantAgent(
        name="WebSearchAgent",
        description="負責執行網絡搜索的代理",
        tools=[search_web_tool],
        model_client=model_client,
        reflect_on_tool_use=True,
        system_message="""
        你是一個Web Search Agent。
        你唯一的工具是search_web_tool, 使用它來查找信息。
        每次只是執行一次搜索操作。
        獲得結果後，不要自行進行任何計算。
        """
    )
    
    data_analyst_agent = AssistantAgent(
        name="DataAnalystAgent",
        description="負責執行數據分析的代理",
        model_client=model_client,
        tools=[percentage_change_tool],
        system_message="""
        你是一個DataAnalystAgent,
        你根據分配的任務，你應該使用提供的工具是percentage_change_tool，用於分析數據並且提供結果.
        """
    )
    
    text_mention_termination = TextMentionTermination("TERMINATE")
    max_messages_termination = MaxMessageTermination(max_messages=25)
    termination = text_mention_termination | max_messages_termination
    
    team = SelectorGroupChat(
        [planning_agent, web_search_agent, data_analyst_agent],
        model_client=model_client,
        termination_condition=termination
    )
    
    task = "找到邁阿密熱火隊在 2006-2007 賽季得分最高的球員, 並計算該球員在 2007-2008賽季和2008-2009賽季總籃板數的百分比變化率"
    await Console(team.run_stream(task=task))

asyncio.run(websearch_analysis_team())