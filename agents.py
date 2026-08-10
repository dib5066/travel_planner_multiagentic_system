import os
import json
import asyncio
from typing import Any

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

from langgraph.types import interrupt

from config import get_llm
from mcp_client import (
    weather_mcp_search,
    weather_forcast_mcp,
    get_airline,
    get_airport,
    aviation_mcp_call,
    tavily_mcp_search,
)
from state import TravelState

llm = get_llm()

def _llm_text(system: str, prompt: str) -> str:
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
    return response.content

def _json_from_llm(text:str)->dict:
    print("\n" + "=" * 20 + " RAW LLM RESPONSE " + "="*20 + "\n")
    print(text)
    print("\n" + "=" * 50 + "\n")

    start = text.index('{')
    end = text.rindex('}')+1

    json_text = text[start:end]

    print("\n" + "=" * 20 + " EXTRACTED JSON RESPONSE " + "="*20 + "\n")
    print(json_text)
    print("\n" + "=" * 50 + "\n")

    return json.loads(json_text)

def supervisor_agent(state:TravelState):
    query = state["user_query"]

    guardrail_prompt = f"""
    Determine whether the following request is a valid travel planning request.

    Return only JSON in this format:

    {{
        "allowed": true,
        "reason": ""
    }}

    User request:
    {query}
    """

    guardrail_raw = _llm_text(
        "You are an input validation guardrail. Return strict JSON only.",
        guardrail_prompt,
    )

    print("\n" + "=" * 10 + " GUARDRAIL RAW RESPONSE " + "="*10 + "\n")
    print(guardrail_raw)
    print("\n" + "=" * 25 +"\n")

    guardrail_result = _json_from_llm(guardrail_raw)

    print("\n" + "=" * 10 + " GUARDRAIL PARSED RESPONSE " + "="*10 + "\n")
    print(json.dumps(guardrail_result, indent=2))
    print("\n" + "=" * 25 +"\n")

    if not guardrail_result.get("allowed", False):
        reason = guardrail_result.get(
            "reason",
            "Request rejected by input guardrail."
        )

        return {
            "selected_agents": [],
            "trip_constraints": {},
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [
                AIMessage(content=f"Guardrail blocked request: {reason}")
            ],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }


    prompt = f"""
You are the supervisor of a real-world multi-agent travel planning system.

Decide which specialist agents are needed for this user request.

Available agents:
- flight_agent: use when flights, airports, airlines, routes, or airfare guidance are needed
- hotel_agent: use when hotels, stays, neighborhoods, or accommodation are needed
- weather_agent: use when weather, climate, season, packing, or forecast is useful
- budget_agent: use when budget, affordability, cost, or price constraints are mentioned
- itinerary_agent: almost always needed to produce the travel plan

Return only JSON with this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User request:
{query}
"""
    
    row = _llm_text(
        "You route work to specialist agents. Return strict JSON only.",
        prompt
    )

    parsed = _json_from_llm(row)

    selected = parsed["selected_agents"]    

    print("\n" + "=" * 10 + " SELECTED AGENTS " + "="*10 + "\n")
    print(selected)
    print("\n" + "=" * 25 +"\n")

    return{
        "selected_agents": selected,
        "trip_constraints": parsed["trip_constraints"],
        "supervisor_reasoning": parsed["reasoning"],
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def flight_agent(state: TravelState):
    query = state["user_query"]
    constraints = state["trip_constraints"]
    destination = constraints["destination"]

    print("\n" + "=" * 10 + " FLIGHT AGENT INPUT " + "="*10 + "\n")
    print("Query:", query)
    print("Constraints:", constraints)
    print("\n" + "=" * 25 +"\n")

    airports = asyncio.run(get_airport(destination, limit=10))
    airlines = asyncio.run(get_airline("", limit=10))

    print("\n" + "=" * 10 + " AIRPORT MCP DATA " + "="*10 + "\n")
    print(airports)
    print("\n" + "=" * 25 +"\n")

    print("\n" + "=" * 10 + " AIRLINE MCP DATA " + "="*10 + "\n")
    print(airlines)
    print("\n" + "=" * 25 +"\n")

    prompt = f"""
Create flight guidance for this trip.

User request:
{query}

Trip constraints:
{constraints}

Airport MCP data:
{str(airports)[:3000]}

Airline MCP data:
{str(airlines)[:3000]}

Include likely departure/arrival airports, relevant airlines,
estimated duration, fare range, peak season warning,
and booking advice.
"""

    result = _llm_text(
        "You are a flight planning specialist.",
        prompt,
    )

    print("\n" + "=" * 10 + " FLIGHT AGENT OUTPUT " + "="*10 + "\n")
    print(result)
    print("\n" + "=" * 25 +"\n")

    return {
        "flight_results": result,
        "messages": [AIMessage(content="Flight agent completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }

def hotel_agent(state: TravelState):
    query = f"Best hotels and areas to stay for: {state['user_query']}"

    print("\n" + "=" * 10 + " HOTEL AGENT INPUT " + "="*10 + "\n")
    print(query)
    print("\n" + "=" * 25 +"\n")

    result = asyncio.run(tavily_mcp_search(query))

    print("\n" + "=" * 10 + " HOTEL SEARCH RESULT " + "="*10 + "\n")
    print(result)
    print("\n" + "=" * 25 +"\n")

    return {
        "hotel_results": str(result),
        "messages": [AIMessage(content="Hotel agent completed.")],
    }

def weather_agent(state: TravelState):
    constraints = state["trip_constraints"]
    city = constraints["destination"]

    print("\n" + "=" * 10 + " WEATHER AGENT INPUT " + "="*10 + "\n")
    print("City:", city)
    print("\n" + "=" * 25 +"\n")

    weather_data = asyncio.run(weather_mcp_search(city))
    forecast_data = asyncio.run(weather_forcast_mcp(city))

    print("\n" + "=" * 10 + " CURRENT WEATHER " + "="*10 + "\n")
    print(weather_data)
    print("\n" + "=" * 25 +"\n")

    print("\n" + "=" * 10 + " WEATHER FORECAST " + "="*10 + "\n")
    print(forecast_data)
    print("\n" + "=" * 25 +"\n")

    result = f"""
Current weather:
{weather_data}

Forecast:
{forecast_data}
"""

    print("\n" + "=" * 10 + " WEATHER AGENT OUTPUT " + "="*10 + "\n")
    print(result)
    print("\n" + "=" * 25 +"\n")


    return {
        "weather_results": result,
        "messages": [AIMessage(content="Weather agent completed.")],
    }

def budget_agent(state: TravelState):

    print("\n" + "=" * 10 + " BUDGET AGENT INPUT " + "="*10 + "\n")
    print("Trip Constraints:")
    print(state.get("trip_constraints"))
    print("\nFlight Results:")
    print(state.get("flight_results"))
    print("\nHotel Results:")
    print(state.get("hotel_results"))
    print("\nWeather Results:")
    print(state.get("weather_results"))
    print("\n" + "=" * 25 +"\n")

    prompt = f"""
Analyze whether this trip plan is realistic for the user's budget.

User request:
{state['user_query']}

Constraints:
{state.get('trip_constraints', {})}

Flight results:
{state.get('flight_results', '')}

Hotel results:
{state.get('hotel_results', '')}

Weather results:
{state.get('weather_results', '')}

Return a concise budget assessment with:
1. estimated cost categories
2. risk areas
3. money-saving suggestions
4. whether the plan seems feasible
"""

    result = _llm_text(
        "You are a practical travel budget analyst.",
        prompt,
    )
    print("\n" + "=" * 10 + " BUDGET AGENT OUTPUT " + "="*10 + "\n")
    print(result)
    print("\n" + "=" * 25 +"\n")

    return {
        "budget_results": result,
        "messages": [AIMessage(content="Budget agent completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }

def itinerary_agent(state: TravelState):

    print("\n" + "=" * 10 + " ITINERARY AGENT INPUT " + "="*10 + "\n")
    print("Trip Constraints:")
    print(state.get("trip_constraints"))

    print("\nFlight Results:")
    print(state.get("flight_results"))

    print("\nHotel Results:")
    print(state.get("hotel_results"))

    print("\nWeather Results:")
    print(state.get("weather_results"))

    print("\nBudget Results:")
    print(state.get("budget_results"))
    print("\n" + "=" * 25 +"\n")

    prompt = f"""
Create a clear draft travel itinerary.

User request:
{state['user_query']}

Trip constraints:
{state.get('trip_constraints', {})}

Flight results:
{state.get('flight_results', '')}

Hotel results:
{state.get('hotel_results', '')}

Weather results:
{state.get('weather_results', '')}

Budget results:
{state.get('budget_results', '')}

Make the output structured, practical, and ready for human review.
"""

    result = _llm_text(
        "You are an expert itinerary planner.",
        prompt,
    )
    print("\n" + "=" * 10 + " ITINERARY OUTPUT " + "="*10 + "\n")
    print(result)
    print("\n" + "=" * 25 +"\n")

    approval_request = f"""
Please review this draft travel plan.

{result}

Reply with approval or feedback.
"""

    return {
        "itinerary": result,
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }

def human_approval_agent(state: TravelState):
    feedback = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional feedback for revision",
            },
        }
    )

    approved = feedback["approved"]
    human_feedback = feedback["feedback"]

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }

def final_response_agent(state: TravelState):

    print("\n" + "=" * 10 + " FINAL AGENT INPUT " + "="*10 + "\n")
    print("Approved:", state.get("approved"))
    print("Feedback:", state.get("human_feedback"))
    print("\n" + "=" * 25 +"\n")

    if state["approved"]:
        prompt = f"""
The human approved this draft itinerary.

Produce the final polished travel plan.

Draft itinerary:
{state['itinerary']}

Budget notes:
{state['budget_results']}
"""
    else:
        prompt = f"""
The human did not approve the draft.

Original user request:
{state['user_query']}

Draft itinerary:
{state['itinerary']}

Human feedback:
{state['human_feedback']}

Budget notes:
{state['budget_results']}
"""

    result = _llm_text(
        "You produce final user-ready travel plans.",
        prompt,
    )

    print("\n" + "=" * 10 + " FINAL RESPONSE " + "="*10 + "\n")
    print(result)
    print("\n" + "=" * 25 +"\n")

    return {
        "final_response": result,
        "messages": [AIMessage(content=result)],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }