from search_agent import SearchAgent, AgentResponse
from typing import Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import base64
import os

class VisionAgent:
    """Handles image + text search using vision models and product search"""

    def __init__(self):
        self.search_agent = SearchAgent()
        self.vision_llm = ChatOpenAI(model="gpt-4o", temperature=0.1)
        self.name = "VisionAgent"

    async def process_image_query(self, 
                                 image_path: str = None,
                                 image_base64: str = None, 
                                 user_text: str = "") -> AgentResponse:
        """Process image + text query for product search"""
        
        try:
            # Generate image description
            image_description = await self._describe_image(image_path, image_base64)
            
            # Combine image description with user text
            combined_query = f"{image_description} {user_text}".strip()
            
            # Use existing search agent
            search_response = await self.search_agent.process_query(combined_query)
            
            # Enhance response with vision context
            enhanced_content = await self._enhance_response(
                image_description, user_text, search_response.content
            )
            
            return AgentResponse(
                agent_name=self.name,
                content=enhanced_content,
                products_mentioned=search_response.products_mentioned,
                confidence=search_response.confidence * 0.9  # Slightly lower confidence for vision
            )
            
        except Exception as e:
            return AgentResponse(
                agent_name=self.name,
                content=f"I had trouble analyzing the image. Can you describe what you're looking for?",
                confidence=0.1
            )

    async def _describe_image(self, image_path: str = None, image_base64: str = None) -> str:
        """Generate description of uploaded image"""
        
        if image_path and os.path.exists(image_path):
            # Convert local image to base64
            with open(image_path, "rb") as image_file:
                image_base64 = base64.b64encode(image_file.read()).decode('utf-8')
        
        if not image_base64:
            return "outdoor gear item"
        
        # For demonstration, return a simulated description
        # In production, you'd use GPT-4V or similar vision model
        return await self._simulate_image_description(image_base64)
    
    async def _simulate_image_description(self, image_base64: str) -> str:
        """Simulate image description for demo purposes"""
        
        # In a real implementation, this would call GPT-4V:
        # messages = [
        #     SystemMessage(content="Describe this outdoor gear item for product search"),
        #     HumanMessage(content=[
        #         {"type": "text", "text": "What type of outdoor gear is this?"},
        #         {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        #     ])
        # ]
        # response = await self.vision_llm.ainvoke(messages)
        # return response.content
        
        # For demo, return common outdoor gear descriptions
        demo_descriptions = [
            "waterproof hiking boots",
            "insulated down jacket",
            "trail running shoes",
            "waterproof rain jacket",
            "thermal base layer",
            "hiking backpack",
            "wool beanie"
        ]
        
        # Simple hash-based selection for consistent demo
        hash_val = hash(image_base64) % len(demo_descriptions)
        return demo_descriptions[hash_val]
    
    async def _enhance_response(self, 
                              image_description: str, 
                              user_text: str, 
                              search_response: str) -> str:
        """Enhance search response with vision context"""
        
        messages = [
            SystemMessage(content="""You are helping a customer who showed you an image of outdoor gear.
            
Enhance the search response by:
- Acknowledging what you see in the image
- Connecting it to the search results
- Being helpful about alternatives if needed
- Keeping the response natural and conversational"""),
            HumanMessage(content=f"""Image shows: {image_description}
User also said: {user_text}
Search results: {search_response}

Create an enhanced response that acknowledges the image and provides helpful product information.""")
        ]
        
        response = await self.vision_llm.ainvoke(messages)
        return response.content
    
    def simulate_image_upload(self, item_type: str = "jacket") -> str:
        """Create simulated image data for testing"""
        
        # Map item types to descriptions
        type_mapping = {
            "jacket": "waterproof hiking jacket",
            "boots": "leather hiking boots",
            "vest": "lightweight down vest",
            "pants": "hiking pants",
            "shoes": "trail running shoes"
        }
        
        return type_mapping.get(item_type, "outdoor gear item")
    
    async def process_simulated_image(self, item_type: str, user_text: str = "") -> AgentResponse:
        """Process a simulated image for demo purposes"""
        
        simulated_description = self.simulate_image_upload(item_type)
        combined_query = f"{simulated_description} {user_text}".strip()
        
        search_response = await self.search_agent.process_query(combined_query)
        
        enhanced_content = f"I can see you're looking at {simulated_description}. {search_response.content}"
        
        return AgentResponse(
            agent_name=self.name,
            content=enhanced_content,
            products_mentioned=search_response.products_mentioned,
            confidence=0.85
        ) 