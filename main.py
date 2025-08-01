import asyncio
from autogen_core.models import UserMessage
from autogen_ext.models.ollama import OllamaChatCompletionClient

model_client = OllamaChatCompletionClient(
    model="qwen2.5:32b-instruct-q4_K_M"
)

async def main():
    response = await model_client.create([UserMessage(
        content="What is the capital of China?", source="user")])
    print(response)

asyncio.run(main())