"""
Chapter 6: Agentic RAG System - Python
============================================================
Sections 6.3.2 through 6.3.8: building an agentic RAG travel assistant
that combines document retrieval with real-time tool usage.

This is the Python equivalent of the TypeScript/React implementation
shown in the book. The book uses TypeScript for the chat UI to
demonstrate transparent decision-making in a browser interface;
this file covers the same agent logic in pure Python.

Requirements:
    pip install langchain langchain-openai langchain-community faiss-cpu requests

Setup:
    export OPENAI_API_KEY='your-api-key-here'
"""

import os
import requests
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool


# =============================================================================
# Section 6.3.2 - Initialize model and embeddings
# =============================================================================

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# =============================================================================
# Section 6.3.3 - Building the Knowledge Base
# =============================================================================
# In production, load thousands of documents from files or a database.
# Here we use a small set of travel facts for demonstration.

travel_docs = [
    Document(page_content="The Eiffel Tower is 324 meters tall and was built in 1889."),
    Document(page_content="The Louvre Museum houses the Mona Lisa and over 380,000 objects."),
    Document(page_content="Notre-Dame Cathedral is being restored after the 2019 fire."),
    Document(page_content="The Seine River runs through Paris for about 13 kilometers."),
]

vector_store = FAISS.from_documents(travel_docs, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})


# =============================================================================
# Section 6.3.4 - Creating Interactive Tools
# =============================================================================
# Each tool does one thing well. The agent decides which tool to call
# based on the user's query.

@tool
def travel_knowledge(query: str) -> str:
    """Search the travel knowledge base for information about destinations,
    landmarks, and tourist attractions."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant travel information found."
    return "\n".join(doc.page_content for doc in docs)


@tool
def weather_service(location: str) -> str:
    """Get the current weather conditions for a specific location or city."""
    api_key = os.environ.get("OPENWEATHER_API_KEY")
    if not api_key:
        # Fallback for demo purposes
        return f"Weather service unavailable (no API key). In production, this returns live weather for {location}."
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid={api_key}&units=metric"
        response = requests.get(url, timeout=10)
        data = response.json()
        if response.status_code == 200:
            temp = data["main"]["temp"]
            desc = data["weather"][0]["description"]
            return f"The current weather in {location} is {temp}°C with {desc}."
        return f"Could not fetch weather data for {location}."
    except requests.exceptions.ConnectionError:
        return "Weather service is temporarily unavailable."
    except Exception as e:
        return f"Error retrieving weather data: {str(e)}"


tools = [travel_knowledge, weather_service]


# =============================================================================
# Section 6.3.5 - Configuring the Agent's Behavior
# =============================================================================

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful travel assistant. Provide direct and concise answers. "
     "Use the available tools to get accurate information about travel "
     "destinations and weather conditions. Never make up facts—if you don't "
     "know something, say so."),
    MessagesPlaceholder("chat_history"),          # Conversation memory
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),      # Agent's internal reasoning
])

agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)

executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,      # Shows reasoning steps in the console (transparency)
    max_iterations=5,  # Prevent infinite loops in production
)


# =============================================================================
# Section 6.3.6 - Transparent Decision Making
# =============================================================================
# With verbose=True, the agent prints its reasoning to the console:
#   > Entering new AgentExecutor chain...
#   Invoking: `travel_knowledge` with `Eiffel Tower`
#   ...
#   > Finished chain.
#
# In the TypeScript/React version shown in the book, these reasoning steps
# are rendered in the chat UI so users can see *why* the agent chose each
# tool. The same transparency is available here via the verbose output or
# by inspecting `return_intermediate_steps=True` in the executor config.


# =============================================================================
# Section 6.3.7 - Managing Conversation Context
# =============================================================================

def chat(user_input: str, chat_history: list) -> tuple[str, list]:
    """Send a message to the agent and return the response + updated history.

    Args:
        user_input: The user's question or request.
        chat_history: List of HumanMessage/AIMessage objects from prior turns.

    Returns:
        Tuple of (agent_response_text, updated_chat_history).
    """
    result = executor.invoke({
        "input": user_input,
        "chat_history": chat_history,
    })
    response = result["output"]

    # Append this turn to the conversation history (mutates the list in-place;
    # callers can also rely on the returned reference for convenience).
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response))

    return response, chat_history


# =============================================================================
# Section 6.3.8 - Demo: Multi-turn conversation
# =============================================================================

if __name__ == "__main__":
    history = []

    queries = [
        "Tell me about the Eiffel Tower and the current weather in Paris.",
        "What about the Louvre? Is it worth visiting?",
        "How long is the Seine River within Paris?",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"User: {query}")
        answer, history = chat(query, history)
        print(f"\nAssistant: {answer}")
