from datetime import datetime
import json
import os
import urllib.error
import urllib.parse
import urllib.request


def log(*args):
    if os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}:
        print("\033[90m[log]", *args, "\033[0m")

WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


def getcurrtime(**_):
    return datetime.now().strftime("%H:%M:%S")


def getcurrlocation(**_):
    return "Delhi"


def getweathercity(city):
    city = city.strip()
    if not city:
        return "Please provide a city name."

    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode({"name": city, "count": 1})
        )
        with urllib.request.urlopen(geo_url, timeout=10) as res:
            geo_data = json.loads(res.read().decode("utf-8"))

        results = geo_data.get("results")
        if not results:
            return f"City '{city}' not found."

        place = results[0]
        weather_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                }
            )
        )
        with urllib.request.urlopen(weather_url, timeout=10) as res:
            weather_data = json.loads(res.read().decode("utf-8"))

        current = weather_data["current"]
        condition = WEATHER_CODES.get(current.get("weather_code"), "Unknown")
        return {
            "city": place.get("name", city),
            "country": place.get("country", ""),
            "temperature_c": current.get("temperature_2m"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "condition": condition,
        }
    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
        return f"Failed to fetch weather for '{city}': {e}"


Tools = [
    {
        "type": "function",
        "function": {
            "name": "getcurrtime",
            "description": "Returns the user's current local clock time (HH:MM:SS). No location lookup needed — call directly.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "getcurrlocation",
            "description": "Returns the user's current city name.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "getweathercity",
            "description": "Returns the current weather for a given city name. If the user doesn't provide a city, call getcurrlocation first to get the city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Exact city name provided by the user or returned by getcurrlocation.",
                    }
                },
                "required": ["city"],
            },
        },
    },
]

Function_Name_to_map = {
    "getcurrtime": getcurrtime,
    "getcurrlocation": getcurrlocation,
    "getweathercity": getweathercity,
}

def runtool(tool_call):
    function_name = tool_call.function.name
    function_arguments = json.loads(tool_call.function.arguments or "{}")
    log(f"[tool] calling {function_name}({function_arguments})")
    fn = Function_Name_to_map[function_name]
    result = fn(**function_arguments)
    log(f"[tool] {function_name} -> {result}")
    return str(result)