"""
Chapter 6: Creating Effective AI Agents - Python Code
============================================================
All code examples from Chapter 6.
"""

import os
import requests
from typing import List, Dict


# ============================================================
# Section 6.2.1 - Short-Term Memory: Context for Conversations
# ============================================================

class ShortTermMemory:
    """Simple short-term memory for session-based context."""
    def __init__(self):
        self.memory = []
    
    def add_message(self, message: dict):
        self.memory.append(message)
    
    def get_memory(self) -> list:
        return self.memory


# ============================================================
# Section 6.2.2 - Buffer Memory (Modern Approach)
# ============================================================
# The modern equivalent of ConversationBufferMemory is a plain
# list of HumanMessage and AIMessage objects. No special class
# needed — LangChain models accept this directly.

from langchain_core.messages import HumanMessage, AIMessage  # A
from langchain_openai import ChatOpenAI

chat_history = []  # This list IS the memory buffer

chat_history.append(HumanMessage(content="What's the weather in Paris?"))  # B
chat_history.append(AIMessage(content="It's sunny and 25°C."))

# Inspect the history
for msg in chat_history:
    role = "Human" if isinstance(msg, HumanMessage) else "AI"
    print(f"{role}: {msg.content}")
# Output:
# Human: What's the weather in Paris?
# AI: It's sunny and 25°C.


# ============================================================
# Section 6.2.2 - Summary Memory (Modern Approach)
# ============================================================
# The modern equivalent of ConversationSummaryMemory is a manual
# LLM call that compresses the chat history into a running summary.
# This gives you full control over when and how summarization happens.

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)  # A

def summarize_history(messages: list, existing_summary: str = "") -> str:  # B
    """Compress conversation history into a concise running summary."""
    history_text = "\n".join(
        f"{'Human' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
        for m in messages
    )
    prompt = [
        SystemMessage(content="Summarize the following conversation concisely."),
        HumanMessage(content=f"Existing summary: {existing_summary}\n\nNew messages:\n{history_text}")
    ]
    return llm.invoke(prompt).content

# Build up some conversation history
chat_history = [
    HumanMessage(content="I love hiking in the mountains."),
    AIMessage(content="That's great! Mountain hiking offers beautiful views and great exercise.")
]

summary = summarize_history(chat_history)  # C
print(summary)
# Output: The human expresses a love for mountain hiking.
# The AI responds positively, highlighting the views and exercise benefits.


# ============================================================
# Section 6.2.4 - Always Anchor Responses to Tools
# ============================================================

def get_weather(location: str) -> str:
    """Fetch current weather data from OpenWeatherMap API."""
    try:
        api_key = os.environ.get("OPENWEATHER_API_KEY", "YOUR_API_KEY")
        api_url = f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid={api_key}&units=metric"
        response = requests.get(api_url, timeout=10)
        data = response.json()
        
        if response.status_code == 200:
            temperature = data["main"]["temp"]
            condition = data["weather"][0]["description"]
            return f"The current weather in {location} is {temperature}°C with {condition}."
        else:
            return f"Could not fetch weather data for {location}."
    except Exception as e:
        return f"Error retrieving weather data: {str(e)}"


# ============================================================
# Section 6.2.4 - Implement Fallback Logic
# ============================================================

def get_weather_with_fallback(location: str) -> str:
    """Fetch weather with graceful fallback on failure."""
    try:
        response = get_weather(location)
        if "Error" in response or "Could not fetch" in response:
            raise Exception("API failure")
        return response
    except Exception:
        return f"I couldn't retrieve the weather for {location}. Please check again later or try another location."     #A


# ============================================================
# Section 6.2.4 - Validate Tool Outputs
# ============================================================

def validate_weather_response(data: dict) -> bool:
    """Validate that weather API response contains reasonable data."""
    try:
        if "main" in data and "temp" in data["main"]:     #A
            temperature = data["main"]["temp"]     #B
            return -90 <= temperature <= 60     #B
        return False
    except Exception:
        return False

def get_weather_with_validation(location: str) -> str:
    """Fetch weather with response validation."""
    try:
        api_key = os.environ.get("OPENWEATHER_API_KEY", "YOUR_API_KEY")
        api_url = f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid={api_key}&units=metric"
        response = requests.get(api_url, timeout=10)
        data = response.json()

        if validate_weather_response(data):     #C
            temperature = data["main"]["temp"]
            condition = data["weather"][0]["description"]
            return f"The current weather in {location} is {temperature}°C with {condition}."
        else:
            return f"Received invalid weather data for {location}."
    except Exception as e:
        return f"Error retrieving weather data: {str(e)}"


# ============================================================
# Section 6.4.1 - Cross-Referencing
# ============================================================

def cross_reference_stock_prices(api1_data: str, api2_data: str) -> str:
    """Cross-reference data from multiple sources to verify accuracy."""
    try:
        if api1_data == api2_data:
            return f"Verified stock price: {api1_data}"
        return f"Discrepancy detected: API1 - {api1_data}, API2 - {api2_data}"
    except Exception as e:
        return f"Error cross-referencing stock prices: {str(e)}"

# Example usage
api1 = "Tesla: $800"
api2 = "Tesla: $800"
cross_checked = cross_reference_stock_prices(api1, api2)
print(cross_checked)  # Output: Verified stock price: Tesla: $800


# ============================================================
# Section 6.4.2 - Guardrails for Security
# ============================================================

from langchain_core.prompts import PromptTemplate

def content_filter(text: str, blocked_categories: dict) -> bool:    #A
    """Filter content for safety and relevance."""
    for category, terms in blocked_categories.items():
        if any(term.lower() in text.lower() for term in terms):
            return False
    return True

blocked_categories = {                                              #B
    "off_topic": ["crypto", "gambling", "medical", "legal"],
    "sensitive": ["personal data", "financial", "private"],
    "inappropriate": ["adult content", "offensive", "harmful"]
}

template = """
You are a travel assistant. Keep responses:
- Focused on travel planning
- Free of sensitive/personal information
- Safe and appropriate

Input: {user_input}
Reasoning:
"""

prompt = PromptTemplate(template=template, input_variables=["user_input"])

query = "Help me invest in crypto while traveling"                  #C
agent_output = "Let me show you some crypto investment tips..."     #D

if not content_filter(agent_output, blocked_categories):
    print("Content violation. Please keep requests travel-related.")


# ============================================================
# Section 6.3.8 - Production Error Handling
# ============================================================

from langchain.tools import tool

@tool
def get_weather_production(location: str) -> str:
    """Get current weather for a given location."""
    try:        #A
        response = requests.get(
            f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid=YOUR_API_KEY&units=metric",
            timeout=10
        )
        data = response.json()
        if response.status_code == 200:
            return f"Currently {data['main']['temp']}°C and {data['weather'][0]['description']}"
        return f"Could not fetch weather data for {location}."
    except ConnectionError:
        return "Weather service is temporarily unavailable"
    except Exception as e:
        return f"Unable to get weather information: {str(e)}"
