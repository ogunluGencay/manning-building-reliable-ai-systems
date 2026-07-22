from typing import Dict, List, Optional
from dataclasses import dataclass
import pandas as pd
import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import os

# Load products once at module level
PRODUCTS_DF = pd.read_csv("products.csv")

@dataclass
class AgentResponse:
    """Standard response from any agent"""
    agent_name: str
    content: str
    products_mentioned: List[Dict] = None
    confidence: float = 1.0
    
    def __post_init__(self):
        if self.products_mentioned is None:
            self.products_mentioned = []

class SearchAgent:
    """Find products from text or visual descriptions"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-5.4-mini")
        self.name = "SearchAgent"
    
    def search_products(self, 
                       query: str, 
                       max_price: Optional[float] = None,
                       limit: int = 5) -> List[Dict]:
        """
        Core search logic - simple and reusable.
        Works with any text query, including image descriptions.
        """
        df = PRODUCTS_DF.copy()
        
        # Simple relevance scoring
        query_lower = query.lower()
        query_words = query_lower.split()
        
        df["score"] = df["title"].str.lower().apply(
            lambda title: sum([
                20 if query_lower in title else 0,  # Exact phrase match
                *[10 for word in query_words if word in title and len(word) > 2],  # Individual word matches
                5 if any(word in title for word in ["waterproof", "breathable", "insulated"] if word in query_lower) else 0  # Feature matching
            ])
        )
        
        # Filter pipeline
        df = df[df["score"] > 0]
        if max_price:
            df = df[df["price"] <= max_price]
        # Convert string "True"/"False" to boolean
        df = df[df["available"].astype(str).str.lower() == "true"]
        df = df.sort_values(["score", "price"], ascending=[False, True])
        
        return df.drop(columns=["score"]).head(limit).to_dict("records")
    
    async def process_query(self, query: str) -> AgentResponse:
        """Process any text query - natural language or descriptions"""
        try:
            # Extract search parameters using AI
            params = await self._extract_params(query)
            
            # Perform search
            products = self.search_products(**params)
            
            # Create response
            content = await self._create_response(query, products)
            
            return AgentResponse(
                agent_name=self.name,
                content=content,
                products_mentioned=products,
                confidence=0.9 if products else 0.3
            )
        except Exception as e:
            # Fallback to simple search
            products = self.search_products(query)
            return AgentResponse(
                agent_name=self.name,
                content=f"Found {len(products)} products matching '{query}'.",
                products_mentioned=products,
                confidence=0.5
            )
    
    async def _extract_params(self, query: str) -> Dict:
        """Extract search parameters using AI function calling"""
        
        tools = [{
            "type": "function", 
            "function": {
                "name": "search",
                "description": "Search for products based on user query",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string", 
                            "description": "What to search for (clothing type, features, etc.)"
                        },
                        "max_price": {
                            "type": "number", 
                            "description": "Maximum price in USD"
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of results",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                }
            }
        }]
        
        messages = [
            SystemMessage(content="""Extract search parameters from user queries about outdoor gear and clothing.
            
Examples:
- "waterproof jacket under $100" → query: "waterproof jacket", max_price: 100
- "hiking boots" → query: "hiking boots"
- "warm layers for cold weather" → query: "warm layers insulated"
- "trail running shoes under $90" → query: "trail running shoes", max_price: 90"""),
            HumanMessage(content=query)
        ]
        
        response = await self.llm.ainvoke(messages, tools=tools, tool_choice="auto")
        
        if hasattr(response, 'tool_calls') and response.tool_calls:
            args = response.tool_calls[0]["args"]
            return args
        
        # Fallback parameter extraction
        return {"query": query}
    
    async def _create_response(self, query: str, products: List[Dict]) -> str:
        """Create a friendly response about search results"""
        
        if not products:
            return "I couldn't find any matching products in stock. Try different search terms or check back later for new arrivals."
        
        # Format top products
        product_lines = []
        for p in products[:3]:  # Show top 3
            product_lines.append(f"• {p['title']} - ${p['price']}")
        
        product_list = "\n".join(product_lines)
        
        if len(products) > 3:
            additional = len(products) - 3
            product_list += f"\n... and {additional} more options"
        
        return f"Here's what I found for '{query}':\n\n{product_list}"
    
    def get_product_by_id(self, product_id: int) -> Optional[Dict]:
        """Get specific product by ID"""
        try:
            product = PRODUCTS_DF[PRODUCTS_DF["id"] == product_id].iloc[0]
            return product.to_dict()
        except IndexError:
            return None 