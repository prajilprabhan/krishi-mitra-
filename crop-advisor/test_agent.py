import asyncio

from dotenv import load_dotenv

load_dotenv()

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import root_agent


async def main():
    print("Initializing session...")
    session_service = InMemorySessionService()
    await session_service.create_session(app_name="app", user_id="farmer_1", session_id="s1")

    print("Initializing runner...")
    runner = Runner(agent=root_agent, app_name="app", session_service=session_service)

    query = "My tomato plants in Bangalore are showing dark spots on the leaves. What should I do?"
    print(f"Running agent with query: {query}\n")

    async for event in runner.run_async(
        user_id="farmer_1",
        session_id="s1",
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=query)]),
    ):
        if event.content and event.content.parts:
            text = event.content.parts[0].text
            if text:
                print(f"[{event.author}]: {text}")
        elif event.output:
            print(f"[{event.author} Output]: {event.output}")

if __name__ == "__main__":
    asyncio.run(main())
