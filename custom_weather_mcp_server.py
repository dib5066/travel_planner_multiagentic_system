import os
import requests

from mcp.server.fastmcp import FastMCP

from dotenv import load_dotenv
load_dotenv()

mcp = FastMCP("Weather MCP")

WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")

@mcp.tool()
def get_current_weather(city:str):
    """
    Get the current weather for a given city using the OpenWeatherMap API.
    """
    try:
        response = requests.get(
            f"http://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": WEATHER_API_KEY, "units": "metric"},
        )

        data = response.json()

        if response.status_code != 200:
            return f"Error fetching weather data: {data.get('message', 'Unknown error')}"

        return {
            "city": data["name"],
            "temperature_c": data["main"]["temp"],
            "feels_like_c": data["main"]["feels_like"],
            "humidity": data["main"]["humidity"],
            "condition": data["weather"][0]["description"],
            "wind_speed": data["wind"]["speed"],
        }
            
    except requests.exceptions.RequestException as e:
        return f"Error fetching weather data: {e}"

@mcp.tool()
def get_weather_forecast(city:str):
    """
    Get the weather forecast for a given city for the next 'days' days using the OpenWeatherMap API.
    """
    try:
        response = requests.get(
            f"http://api.openweathermap.org/data/2.5/forecast",
            params={"q": city, "appid": WEATHER_API_KEY, "units": "metric"},
        )

        data = response.json()

        if response.status_code != 200:
            return f"Error fetching weather forecast: {data.get('message', 'Unknown error')}"

        forecast = []
        for day in data["list"]:
            forecast.append({
                "datetime": day["dt_txt"],
                "temperature": day["main"]["temp"],
                "weather": day["weather"][0]["description"],
            })

        return {
            "city": city,
            "forecast": forecast,
        }

    except requests.exceptions.RequestException as e:
        return f"Error fetching weather forecast: {e}"


if __name__ == "__main__":
    mcp.run()