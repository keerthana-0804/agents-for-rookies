
import json
import requests
from openai import OpenAI
import os
from openai import OpenAI
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv()  
api_key = os.getenv("OPENAI_API_KEY")


def get_live_weather(city: str) -> str:
    """
    Fetch live weather data using Open-Meteo API.
    """
    # Step 1: get coordinates for the city
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
    geo_response = requests.get(geo_url).json()
    if not geo_response.get("results"):
        return f"Could not find weather info for {city}."

    lat = geo_response["results"][0]["latitude"]
    lon = geo_response["results"][0]["longitude"]

    # Step 2: get current weather
    weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
    weather_response = requests.get(weather_url).json()

    weather = weather_response.get("current_weather", {})
    if not weather:
        return f"No live data available for {city}."

    temp = weather["temperature"]
    wind = weather["windspeed"]
    return f"The temperature in {city} is {temp}°C with wind speed {wind} km/h."


class WeatherParams(BaseModel):
    city: str

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_live_weather",
            "description": "Fetch live weather data for a city using Open-Meteo API.",
            "parameters": WeatherParams.model_json_schema()
        }
    }
]

if __name__ == "__main__":

    client = OpenAI(api_key=api_key)

    messages = [
        {"role": "system", "content": "You are a helpful weather assistant."},
        {"role": "user", "content": "What's the weather like in Chennai right now?"}
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools
    )

    # Extract tool call
    tool_call = response.choices[0].message.tool_calls[0]  
    args = response.choices[0].message.tool_calls[0].function.arguments
    args_dict = json.loads(args)
    city = args_dict["city"] 
    result = get_live_weather(city)

    # Assistant's message
    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call]
    })

    # Tool response
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": result
    })

    final = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    print(final.choices[0].message.content)
