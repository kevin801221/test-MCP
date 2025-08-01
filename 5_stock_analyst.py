import os
import asyncio
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import HandoffTermination, TextMentionTermination
from autogen_agentchat.teams import Swarm
from autogen_agentchat.ui import Console

from datetime import datetime
import yfinance as yf

from termcolor import colored
from dotenv import load_dotenv

from serpapi import GoogleSearch

load_dotenv()

model_client = OllamaChatCompletionClient(model="qwen2.5:32b-instruct-q4_K_M")

async def get_stock_data(symbol: str) -> dict[str, any]:
    """
    Get real stock market data for a given symbol with improve error handling.
    Args:
        symbol: 股票的代碼, 例如是'TSLA'
    Return:
        Dict contraining price, volumn, PE ratio, and market cap
    """
    try:
        stock = yf.Ticker(symbol)
        
        price_info = stock.history(period="1d")
        if not price_info.empty:
            current_price = price_info['Close'].iloc[-1]
        else:
            current_price = None
        info = stock.info
        return {
            "price": current_price,
            "volum": info.get("regularMarketVolumn"),
            "pe_ratio": info.get("forwardPE"),
            "market_cap": info.get("marketCap"),
            "last_updated": datetime.now().strftime("%Y-%m-%d %H-%m-%s")
        }
        
    except Exception as error:
        print(colored(f"Error fetching stock data for {symbol}: str(error)", "red"))
        return {
            "price": None,
            "volumn": None,
            "pe_ratio": None,
            "market_cap": None,
            "error": str(error)
        }

# async def use_stock_tool():
#     symbol = "TSLA"
#     result = await get_stock_data(symbol=symbol)
#     for key, value in result.items():
#         print(colored(f"Key: {key} \nValue: {value}", "green"))

# asyncio.run(use_stock_tool())

async def get_news(query: str) -> list[dict[str, str]]:
    """Get recent news articles about a company"""
    params = {
        "q": "Apple",
        "engine": "google_news",
        "gl": "us",
        "hl": "en",
        "api_key": os.getenv("SERPAPI"),
        "num": 3
    }

    try:
        search = GoogleSearch(params)
        results = search.get_dict()
        # print(colored(f"{results}", "green")) 
        
        new_items = []
        for article in results.get("news_results", []):
            
            title = article.get("title", "").strip()
            
            date_str = article.get("date", "")
            try:
                if data_str:
                    date_obj = datetime.strptime(date_str.split(",")[0], "%m%d%Y")
                    formatted_date = date_obj.strftime("%Y-%m-%d")
                else:
                    formatted_date = datetime.now().strftime("%Y-%m-%d")
            except:
                formatted_date = date_str
            
            snippet = article.get("snippet", "")
            description = article.get("description", "")
            link_text = article.get("link_text", "")
            
            summary_candidates = [s for s in [snippet, description, link_text] if s]
            summary = max(summary_candidates, key=len) if summary_candidates else title
            
            source = article.get("source", {})
            authors = source.get("authors", [])
            author_text = f"By {', '.join(authors)}" if authors else ""
            
            source_name = article.get("name", "")
            
            new_items.append({
                "title": title,
                "date": formatted_date,
                "summary": f"{summary} {author_text}".strip(),
                "source": source_name,
            })
            
        return new_items
        
    except Exception as error:
        print(colored(f"Error fetching news: str(error)",  "red"))
        return []
    
# async def use_news_tool():
#     query = "Tesla"
#     result = await get_news(query=query)
#     for news in result:
#         print(colored(f"\n{news}", "green"))

# asyncio.run(use_news_tool())
    
async def main():
    
    planner = AssistantAgent(
        name="planner",
        model_client=model_client,
        handoffs=["financial_analyst", "news_analyst", "writer"],
        system_message="""你是一個research planning coordinator.
        通過委派任務給Agent來協調市場調研:
        - Financial Analyst: 負責股票數據分析
        - News Analyst: 負責新聞收集和分析
        - Writer: 負責編寫最終報告
        始終先發送你的計劃信息, 然後再移交給合適的Agent。
        每次只能移交任務給一個Agent。
        當最終報告完成時,需要迴應 "TERMINATE"。
        """
    )
    
    financial_analyst = AssistantAgent(
        name="financial_analyst",
        model_client=model_client,
        handoffs=["planner"],
        tools=[get_stock_data],
        system_message="""你是Financial Analyst。
        使用 get_stock_data 工具去收集和分析相關的財經新聞，
        然後，總結新聞中的關鍵市場信息，
        並提出金融指標的深入見解。
        分析完成後, 必須移交給Planner。
        """
    )
    
    news_analyst = AssistantAgent(
        name="news_analyst",
        model_client=model_client,
        handoffs=["planner"],
        tools=[get_news],
        system_message="""你是News Analyst。
        使用 get_news 工具收集和分析相關的新聞。
        總結新聞中，相關的關鍵信息，並提出深入的公司分析見解。
        分析完成後, 必須移交給Planner。
        """
    )
    
    writer = AssistantAgent(
        name="writer",
        model_client=model_client,
        handoffs=["planner"],
        system_message="""你是 Financial Report Writer。
        將研究發現的內容編寫成清晰簡潔的報告。
        而報告中，需要分解成多個見解進行詳細論述，
        論述的過程需要有邏輯和因果關係，層層推進。
        編寫完成後, 必須移交給Planner。
        """
    )
    termination = HandoffTermination(target="user") | TextMentionTermination("TERMINATE")
    
    team = Swarm(
        participants=[planner, financial_analyst, news_analyst, writer],
        termination_condition=termination
    )
    
    task = "為特斯拉(股票代碼: TSLA)股票進行市場調研"
    await Console(team.run_stream(task=task))
        
asyncio.run(main())