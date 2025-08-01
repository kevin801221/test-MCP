import asyncio
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination, HandoffTermination
from autogen_agentchat.teams import Swarm
from autogen_agentchat.ui import Console
from autogen_agentchat.messages import HandoffMessage

model_client = OllamaChatCompletionClient(
    model = "qwen2.5:32b-instruct-q4_K_M",
)

def refund_flight(flight_id: str):
    """Refund a flight"""
    return f"Flight {flight_id} refunded."

travel_agent = AssistantAgent(
    name="travel_agent",
    model_client=model_client,
    handoffs=["flights_refunder", "user"],
    system_message="""你是一名Travel Agent。
    flights_refunder 負責處理機票退款事宜。
    如果需要向用戶索取資訊，必須先發送你的訊息，然後才能移交給用戶。
    當旅行規劃完成時，需要迴應"TERMINATE"。
    """
)

flights_refunder = AssistantAgent(
    name="flights_refunder",
    model_client=model_client,
    tools=[refund_flight],
    handoffs=["travel_agent", "user"],
    system_message="""你是一名負責處理機票退款的Agent。
    你只是需要航班參考編碼（flight_id），就可以執行退款。
    你可以使用refund_flight工具執行機票退款。
    如果需要向用戶索取資訊，必須先發送你的訊息，然後才能移交給用戶。
    當退款完成時，請移交給Travel Agent進行最終確認。
    """
)

termination = HandoffTermination(target="user") | TextMentionTermination("TERMINATE")
team = Swarm(
    [travel_agent, flights_refunder],
    termination_condition=termination
)

async def run_team_stream():
    task = "我需要退款我的機票"
    task_result = await Console(team.run_stream(task=task))
    
    last_message = task_result.messages[-1]
    
    while isinstance(last_message, HandoffMessage) and last_message.target == "user":
        user_message = input("用戶航班 ID: ")
        
        task_result = await Console(
            team.run_stream(task=HandoffMessage(
                source="user",
                target=last_message.source,
                content=user_message
            ))
        )
        
        last_message = task_result.messages[-1]

asyncio.run(run_team_stream())