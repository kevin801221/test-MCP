import asyncio
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination

from autogen_ext.tools.mcp import StdioServerParams, mcp_server_tools
from termcolor import colored

model_client = OllamaChatCompletionClient(model="qwen2.5:32b-instruct-q4_K_M")

async def main():
    
    fetch_mcp_server_params = StdioServerParams(
        command="node",
        args=["/Users/kencen/Documents/Cline/MCP/fetch-mcp/dist/index.js"]
    )
    
    tools = await mcp_server_tools(fetch_mcp_server_params)
    
    fetch_agent = AssistantAgent(
        name="fetcher",
        model_client=model_client,
        tools=tools,
        system_message="你是一個網頁內容抓取的專家。會使用 fetch 工具獲取網頁的內容"
    )
    
    summary_agent = AssistantAgent(
        name="content_summary",
        model_client=model_client,
        system_message="""你是一個網頁內容的總結專家。能將提供給你的網頁內容做出有條例的總結。
        總結內容要求如下:
        - 標題要見解吸引人
        - 用列表說明網頁內容的主頁特點
        - 針對每個特點，做出詳細的描述，吸引讀者查看。
        
        但你完成總結後，必須回復 TERMINATE
        """
    )
    
    text_termination = TextMentionTermination("TERMINATE")

    team = RoundRobinGroupChat(
        [fetch_agent, summary_agent],
        termination_condition=text_termination
    )
     
    task = "總結 https://masteringllm.medium.com/llm-training-a-simple-3-step-guide-you-wont-find-anywhere-else-98ee218809e5 的內容"
    
    result = await team.run(task=task)
    
    print(colored(f"\n最終的總結:", "magenta"))
    print(colored(f"\n{result.messages[-1].content}", "green"))
    return result
    
asyncio.run(main())