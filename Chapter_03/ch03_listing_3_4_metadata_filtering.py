"""
Chapter 3 - Listing 3.4: Metadata-Based Filtering with Haystack
Demonstrates using an LLM to extract metadata from user queries
and filter retrieval results for more precise RAG responses.

Requirements:
    pip install haystack-ai

Setup:
    export OPENAI_API_KEY='your-api-key-here'
"""
import os
import json
from typing import Dict, List
from haystack import Document, Pipeline, component
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.builders import PromptBuilder
from haystack.components.generators import OpenAIGenerator
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever

# --- Sample knowledge base with metadata ----------------------------
documents = [
    Document(
        content=(
            "To enable international roaming on your Mobile Plus plan, "
            "log in to your account portal and navigate to the "
            "'International Services' tab. Select 'Enable' under the "
            "International Roaming section and confirm the changes. "
            "Roaming will be activated within 2 hours."
        ),
        meta={
            "topic": "international_roaming",
            "plan_name": "Mobile Plus",
            "year": 2023
        }
    ),
    Document(
        content=(
            "Subscribers on our Legacy Unlimited Data plan can upgrade "
            "to 5G service by visiting a retail store or contacting "
            "customer support. A compatible 5G device is required, "
            "and an upgrade fee may apply."
        ),
        meta={
            "topic": "plan_upgrade",
            "plan_name": "Legacy Unlimited Data",
            "year": 2022
        }
    ),
    Document(
        content=(
            "If your iPhone 14 Pro is not receiving cellular service, "
            "first check that Airplane Mode is turned off. If the issue "
            "persists, remove and reinsert the SIM card. If the problem "
            "continues, contact customer support for further assistance."
        ),
        meta={
            "topic": "troubleshooting",
            "device_type": "iPhone 14 Pro",
            "year": 2023
        }
    ),
]

# --- Store documents -------------------------------------------------
document_store = InMemoryDocumentStore()
document_store.write_documents(documents)


# --- Query metadata extractor component ------------------------------
@component()
class QueryMetadataExtractor:
    """Uses an LLM to extract structured metadata from a natural
    language query, then builds filters for the retriever."""

    def __init__(self):
        prompt = """
        You are part of an information system that processes user queries.
        Given a user query, extract information that matches the given
        metadata fields. Return ONLY a valid JSON object.

        IMPORTANT RULES:
        - Use underscores for multi-word topic values (e.g. "international_roaming", "plan_upgrade", "troubleshooting")
        - If a field cannot be determined from the query, set its value to null
        - Only include fields you are confident about

        Example:
        Query: "How do I set up international roaming on my iPhone 14 Pro? I'm on the Mobile Plus plan."
        Metadata fields: {"topic", "plan_name", "device_type", "year"}
        Extracted: {"topic": "international_roaming", "plan_name": "Mobile Plus", "device_type": "iPhone 14 Pro", "year": null}

        Query: "{{query}}"
        Metadata fields: "{{metadata_fields}}"
        Extracted:
        """
        self.pipeline = Pipeline()
        self.pipeline.add_component(
            name="builder",
            instance=PromptBuilder(prompt)
        )
        self.pipeline.add_component(
            name="llm",
            instance=OpenAIGenerator(model="gpt-5.4-mini")
        )
        self.pipeline.connect("builder", "llm")

    @component.output_types(filters=Dict[str, str])
    def run(self, query: str, metadata_fields: List[str]):
        result = self.pipeline.run({
            'builder': {
                'query': query,
                'metadata_fields': metadata_fields
            }
        })
        metadata = json.loads(result['llm']['replies'][0])

        conditions = []
        for key, value in metadata.items():
            # Skip null/None — don't filter on fields the query didn't mention
            if value is None:
                continue
            conditions.append({
                "field": f"meta.{key}",
                "operator": "==",
                "value": value
            })

        # Use OR so a document missing one metadata field (e.g. no 'device_type')
        # still matches if it satisfies the other conditions (e.g. topic + plan_name).
        # AND would return zero results whenever any extracted field is absent from a doc.
        operator = "OR" if len(conditions) > 1 else "AND"
        return {"filters": {"operator": operator, "conditions": conditions}}


# --- Build retrieval pipeline ----------------------------------------
retrieval_pipeline = Pipeline()
metadata_extractor = QueryMetadataExtractor()
retriever = InMemoryBM25Retriever(document_store=document_store)

retrieval_pipeline.add_component(
    instance=metadata_extractor,
    name="metadata_extractor"
)
retrieval_pipeline.add_component(
    instance=retriever,
    name="retriever"
)
retrieval_pipeline.connect(
    "metadata_extractor.filters",
    "retriever.filters"
)

# --- Run a query -----------------------------------------------------
query = ("How do I set up international roaming on my iPhone 14 Pro? "
         "I'm on the Mobile Plus plan.")
metadata_fields = ["topic", "plan_name", "device_type", "year"]

result = retrieval_pipeline.run(
    data={
        "metadata_extractor": {
            "query": query,
            "metadata_fields": metadata_fields
        },
        "retriever": {"query": query}
    }
)

print("Retrieved documents:")
for doc in result["retriever"]["documents"]:
    print(f"  [{doc.meta}]")
    print(f"  {doc.content[:100]}...")
    print()
