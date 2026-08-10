import os
import sys
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

from config import TAVILY_API_KEY, AVIATIONSTACK_API_KEY, WEATHER_API_KEY

PROJECT_ROOT = Path(__file__).resolve().parent
AVIATIONSTACK_MCP_DIR = PROJECT_ROOT / "aviationstack-mcp" / "src" / "aviationstack_mcp"
WEATHER_SERVER_PATH = PROJECT_ROOT / "custom_weather_mcp_server.py"

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}",
        },
        "Aviationstack MCP": {
            "transport": "stdio",
            "command": "uv",
            "args": [
                "--directory",
                str(AVIATIONSTACK_MCP_DIR),
                "run",
                "-m",
                "aviationstack_mcp",
                "mcp",
                "run",
            ],
            "env": {"AVIATIONSTACK_API_KEY": AVIATIONSTACK_API_KEY},
        },
        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(WEATHER_SERVER_PATH)],
            "env": {"WEATHER_API_KEY": WEATHER_API_KEY},
        },
    }
)

_tools_cache = None

async def get_tools():
    global _tools_cache

    if _tools_cache is None:
        try:
            _tools_cache = await client.get_tools()

        except Exception as e:
            print("\n========== FULL ERROR ==========")
            print(type(e))
            print(repr(e))

            if hasattr(e, "exceptions"):
                print("\nSUB EXCEPTIONS:")
                for i, sub in enumerate(e.exceptions):
                    print(f"\n--- Exception {i+1} ---")
                    print(type(sub))
                    print(repr(sub))

            raise

    return _tools_cache

async def call_tool(tool_name: str, args: dict = None):
    tools = await get_tools()

    tool = next(
        (tool for tool in tools if tool.name == tool_name),
        None,
    )

    if tool is None:
        raise ValueError(f"Tool '{tool_name}' not found")

    return await tool.ainvoke(args or {})


async def tavily_mcp_search(query: str):
    return await call_tool("tavily_search", {"query": query})


async def aviation_mcp_call(tool_name: str, params: dict = None):
    return  await call_tool(tool_name, params)


async def get_airport(search: str = "", limit: int = 10):
    return await call_tool("list_airports", {"search": search, "limit": limit, "offset": 0})


async def get_airline(search: str = "", limit: int = 10):
    return await call_tool("list_airlines", {"search": search, "limit": limit, "offset": 0})


async def weather_mcp_search(city: str):
    return await call_tool("get_current_weather", {"city": city})


async def weather_forcast_mcp(city: str):
    return await call_tool("get_weather_forecast", {"city": city})
