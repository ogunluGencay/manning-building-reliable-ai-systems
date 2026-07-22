"""
Business Knowledge RAG System for QAAgent.
Provides context retrieval from a simple knowledge base.
"""
from typing import List
import os


class BusinessKnowledgeRAG:
    """Simple RAG system for business policy knowledge retrieval"""
    
    def __init__(self):
        self.knowledge_base = self._load_knowledge_base()
    
    def _load_knowledge_base(self) -> List[dict]:
        """Load business policies and product knowledge"""
        return [
            {
                "topic": "return_policy",
                "content": "Our return policy allows returns within 30 days of purchase. "
                           "Items must be in original condition with tags attached. "
                           "Worn or damaged items may be eligible for exchange only. "
                           "Refunds are processed within 5-7 business days."
            },
            {
                "topic": "shipping_policy",
                "content": "Standard shipping is free on orders over $75. "
                           "Express shipping (2-3 days) is $12.99. "
                           "Overnight shipping is $24.99. "
                           "Orders placed before 2 PM EST ship same day."
            },
            {
                "topic": "warranty",
                "content": "All products include a 1-year manufacturer warranty. "
                           "Premium outerwear includes a lifetime warranty against defects. "
                           "Warranty does not cover normal wear and tear."
            },
            {
                "topic": "care_instructions",
                "content": "Waterproof jackets: Machine wash cold, tumble dry low. "
                           "Reapply DWR treatment every 20 washes. "
                           "Down jackets: Use a front-loading washer with down-specific soap. "
                           "Wool items: Hand wash or use wool cycle. Lay flat to dry."
            },
            {
                "topic": "sizing",
                "content": "We recommend ordering your usual size. "
                           "For layering, consider sizing up. "
                           "Refer to our size chart: S (34-36), M (38-40), L (42-44), XL (46-48). "
                           "Pants are measured in waist and inseam inches."
            },
            {
                "topic": "exchange_policy",
                "content": "Exchanges are free for the first 60 days. "
                           "You can exchange for a different size, color, or product of equal value. "
                           "For items of higher value, you pay the difference."
            }
        ]
    
    async def get_relevant_context(self, query: str) -> str:
        """Retrieve relevant context for a query using keyword matching"""
        query_lower = query.lower()
        
        # Score each knowledge entry by relevance
        scored = []
        for entry in self.knowledge_base:
            score = 0
            topic_words = entry["topic"].replace("_", " ").split()
            content_words = entry["content"].lower().split()
            
            for word in query_lower.split():
                if word in topic_words:
                    score += 10
                if word in content_words:
                    score += 1
            
            if score > 0:
                scored.append((score, entry["content"]))
        
        # Sort by relevance and return top matches
        scored.sort(reverse=True)
        
        if scored:
            return "\n\n".join(content for _, content in scored[:3])
        
        return "No specific policy information found for this query."
