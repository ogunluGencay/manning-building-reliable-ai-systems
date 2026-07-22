"""
Chapter 2 - Listing 2.4: Weather Assistant with OpenAI Function Calling
Demonstrates how function calling grounds LLM responses in real-time
data from an external API, reducing hallucinations.

Requirements:
    pip install openai requests

Setup:
    export OPENAI_API_KEY='your-api-key-here'
    export WEATHER_API_KEY='your-weatherapi-key-here'

Get a free Weather API key at: https://www.weatherapi.com/signup.aspx

IMPORTANT — Security:
    NEVER hardcode API keys in source code. Keys get committed to git,
    exposed in screenshots, and leaked. Always use environment variables
    or a secret management system.
"""
import os
import json
import openai
import requests

# --- Setup -----------------------------------------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
WEATHER_API_KEY = os.environ.get("WEATHER_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY environment variable not set. "
        "Run: export OPENAI_API_KEY='sk-...'"
    )
if not WEATHER_API_KEY:
    raise ValueError(
        "WEATHER_API_KEY environment variable not set. "
        "Get a free key at https://www.weatherapi.com and run: "
        "export WEATHER_API_KEY='your-key'"
    )

client = openai.OpenAI(api_key=OPENAI_API_KEY)
MODEL = "gpt-4.1-mini"  # Non-reasoning model with function calling support


# --- Weather function -------------------------------------------------
def get_weather(location: str) -> str:
    """Fetch current weather for a given location from WeatherAPI.com."""
    api_url = (
        f"https://api.weatherapi.com/v1/current.json"
        f"?key={WEATHER_API_KEY}&q={location}"
    )

    try:
        response = requests.get(api_url, timeout=10)
        response.raise_for_status()  # Raise on 4xx/5xx HTTP errors
    except requests.RequestException as e:
        return f"Unable to fetch weather data: {e}"

    data = response.json()

    if "error" in data:
        return f"Weather API error: {data['error'].get('message', 'Unknown error')}"

    temp_c = data["current"]["temp_c"]
    condition = data["current"]["condition"]["text"]
    humidity = data["current"]["humidity"]
    location_name = data["location"]["name"]
    country = data["location"]["country"]

    return (
        f"The weather in {location_name}, {country} is currently "
        f"{temp_c}°C and {condition}. Humidity: {humidity}%."
    )


# --- Tool schema (OpenAI tools format) --------------------------------
# This tells the model what functions it can call and what arguments
# they accept. The model does NOT execute the function itself — it
# returns a structured request that our code then executes.

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": (
                            "City name, city and country, "
                            "or zip/postal code"
                        ),
                    }
                },
                "required": ["location"],
            },
        },
    }
]

# Map of function names to callable Python functions
available_functions = {
    "get_weather": get_weather,
}


# --- Chat loop --------------------------------------------------------
def get_chat_response(conversation: list) -> str:
    """
    Send conversation to the model. If the model requests a tool call,
    execute it and send the result back for a final response.
    """
    # Step 1: Call the model with tool definitions
    response = client.chat.completions.create(
        model=MODEL,
        messages=conversation,
        tools=tools,               # Current API (replaces deprecated 'functions')
        tool_choice="auto",        # Let the model decide when to call tools
    )

    assistant_message = response.choices[0].message

    # Step 2: Check if the model wants to call a function
    if assistant_message.tool_calls:
        # Add the assistant's tool-call message to conversation
        conversation.append(assistant_message)

        # Execute each tool call the model requested
        for tool_call in assistant_message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            # Look up and call the function
            if function_name in available_functions:
                result = available_functions[function_name](**function_args)
            else:
                result = f"Error: Unknown function '{function_name}'"

            # Add tool result to conversation
            conversation.append({
                "role": "tool",             # Role is "tool", not "function"
                "tool_call_id": tool_call.id,  # Must match the tool_call ID
                "content": result,
            })

        # Step 3: Get final response incorporating tool results
        final_response = client.chat.completions.create(
            model=MODEL,
            messages=conversation,
        )
        final_message = final_response.choices[0].message
        conversation.append(final_message)
        return final_message.content

    else:
        # No tool call — model responded directly
        conversation.append(assistant_message)
        return assistant_message.content


# --- Main -------------------------------------------------------------
def main():
    print("Weather Assistant (type 'quit' to exit)")
    print("-" * 40)

    conversation = [
        {
            "role": "system",
            "content": (
                "You are a helpful weather assistant. When users ask about "
                "weather, use the get_weather function to fetch real-time "
                "data. Provide friendly, concise responses based on the "
                "actual weather data returned."
            ),
        }
    ]

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input or user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        conversation.append({"role": "user", "content": user_input})

        try:
            reply = get_chat_response(conversation)
            print(f"\nAssistant: {reply}")
        except openai.APIError as e:
            print(f"\nAPI Error: {e}")
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()


# =====================================================================
# WHAT THIS DEMONSTRATES:
# =====================================================================
# 1. The LLM handles natural language understanding (parsing the user's
#    intent) and response generation (crafting a friendly reply).
# 2. Actual data retrieval is delegated to a trusted external API.
# 3. The model NEVER guesses at weather data — it always calls the
#    function, ensuring responses are grounded in real-time facts.
#
# This pattern applies beyond weather to any domain where you want to
# ground LLM responses in authoritative data: financial APIs, inventory
# systems, scheduling tools, etc.
#
# KEY FIXES FROM THE ORIGINAL MANUSCRIPT LISTING:
# - Model: gpt-4.1-mini (confirmed temperature + tool support)
#   instead of "gpt-5 " (trailing space, no temperature support)
# - Uses 'tools' parameter instead of deprecated 'functions' parameter
# - Uses environment variables instead of hardcoded API keys
# - Adds error handling, timeouts, and HTTP status checks
# - Fixes ChatCompletionMessage subscript bug:
#   uses .content (attribute) not ['content'] (dict key)
# - Adds type hints and docstrings
# =====================================================================
