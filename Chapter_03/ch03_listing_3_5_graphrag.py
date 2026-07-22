"""
Chapter 3 - Listing 3.5: GraphRAG — Knowledge Graph-Enhanced Retrieval
Demonstrates extracting entities/relationships from text, storing
them in Neo4j, and querying the graph for RAG context.

Requirements:
    pip install langchain-community langchain-openai neo4j

Setup:
    export OPENAI_API_KEY='your-api-key-here'

    You also need a running Neo4j instance:
    docker run -d --name neo4j -p 7687:7687 -p 7474:7474 \
        -e NEO4J_AUTH=neo4j/your_password neo4j:latest
"""
import os
import json
from langchain_community.graphs import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# --- Setup -----------------------------------------------------------
graph = Neo4jGraph(
    url="bolt://localhost:7687",
    username="neo4j",
    password="your_password"  # Change to match your Neo4j setup
)

llm = ChatOpenAI(model="gpt-5.4-mini")

# --- Entity/relationship extraction prompt ---------------------------
extraction_prompt = ChatPromptTemplate.from_messages([
    ("system", """Extract entities and relationships from this text as JSON:
{
  "entities": [{"name": "...", "type": "..."}],
  "relationships": [{"source": "...", "target": "...", "relation": "..."}]
}"""),
    ("human", "{text}")
])


def extract_and_store(text: str):
    """Extract entities/relationships from text and store in Neo4j."""
    result = (extraction_prompt | llm).invoke({"text": text})
    data = json.loads(result.content)

    # Create entity nodes
    for entity in data["entities"]:
        graph.query(
            "MERGE (e:Entity {name: $name, type: $type})",
            {"name": entity["name"], "type": entity["type"]}
        )

    # Create relationship edges
    for rel in data["relationships"]:
        graph.query("""
            MATCH (a:Entity {name: $source})
            MATCH (b:Entity {name: $target})
            MERGE (a)-[r:RELATES {type: $relation}]->(b)
        """, rel)

    print(f"Stored {len(data['entities'])} entities, "
          f"{len(data['relationships'])} relationships")


def query_graph(question: str) -> str:
    """Convert a question to Cypher, query Neo4j, return results."""
    cypher_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Convert this question to a Cypher query for a Neo4j graph "
         "with Entity nodes (name, type) and RELATES edges (type). "
         "Return only the Cypher query, no explanation."),
        ("human", "{question}")
    ])

    cypher_query = (cypher_prompt | llm).invoke(
        {"question": question}
    ).content

    print(f"Generated Cypher: {cypher_query}")
    results = graph.query(cypher_query)
    return str(results)


# --- Example usage ---------------------------------------------------
if __name__ == "__main__":
    # Index some documents
    sample_texts = [
        "The Mobile Plus plan includes international roaming and 5G access. "
        "It is offered by TelecomCo and costs $79/month.",

        "TelecomCo's customer support team handles billing disputes and "
        "technical issues. They can be reached at 1-800-TELECOM.",
    ]

    for text in sample_texts:
        extract_and_store(text)

    # Query the graph
    answer = query_graph(
        "What features does the Mobile Plus plan include?"
    )
    print(f"\nGraph results: {answer}")
