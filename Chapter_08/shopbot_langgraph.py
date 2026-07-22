from typing import Dict, Any, List, Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from search_agent import SearchAgent, AgentResponse
from qa_agent import QAAgent
from vision_agent import VisionAgent
import json
import asyncio
import os

class ShopBotState(TypedDict):
    """Shared state across all agents"""
    messages: Annotated[List[BaseMessage], add_messages]
    user_query: str
    search_results: List[Dict[str, Any]]
    qa_response: str
    vision_response: str
    needs_search: bool
    needs_qa: bool
    needs_vision: bool
    final_response: str
    intent_analysis: Dict[str, Any]
    image_caption: str
    confidence_scores: Dict[str, float]

class ShopBotLangGraph:
    """Complete multi-agent shopping assistant with LangGraph orchestration"""
    
    def __init__(self):
        self.search_agent = SearchAgent()
        self.qa_agent = QAAgent()
        self.vision_agent = VisionAgent()
        self.intent_llm = ChatOpenAI(model="gpt-5.4-mini")
        self.synthesis_llm = ChatOpenAI(model="gpt-5.4-mini")
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the complete LangGraph workflow"""
        
        workflow = StateGraph(ShopBotState)
        
        # Add processing nodes
        workflow.add_node("analyze_intent", self._analyze_intent)
        workflow.add_node("search_products", self._search_products)
        workflow.add_node("answer_questions", self._answer_questions)
        workflow.add_node("process_vision", self._process_vision)
        workflow.add_node("synthesize_response", self._synthesize_response)
        workflow.add_node("handle_error", self._handle_error)
        
        # Define workflow routing
        workflow.set_entry_point("analyze_intent")
        
        # Route after intent analysis
        workflow.add_conditional_edges(
            "analyze_intent",
            self._route_after_analysis,
            {
                "search_only": "search_products",
                "qa_only": "answer_questions",
                "vision_only": "process_vision",
                "search_then_qa": "search_products",
                "vision_then_search": "process_vision",
                "complex": "search_products",
                "error": "handle_error"
            }
        )
        
        # Route after search
        workflow.add_conditional_edges(
            "search_products",
            self._check_after_search,
            {
                "needs_qa": "answer_questions",
                "needs_vision": "process_vision",
                "synthesis": "synthesize_response"
            }
        )
        
        # Route after QA
        workflow.add_conditional_edges(
            "answer_questions",
            self._check_after_qa,
            {
                "needs_search": "search_products",
                "needs_vision": "process_vision",
                "synthesis": "synthesize_response"
            }
        )
        
        # Route after vision
        workflow.add_conditional_edges(
            "process_vision",
            self._check_after_vision,
            {
                "needs_search": "search_products",
                "needs_qa": "answer_questions",
                "synthesis": "synthesize_response"
            }
        )
        
        # All paths lead to synthesis or end
        workflow.add_edge("synthesize_response", END)
        workflow.add_edge("handle_error", END)
        
        return workflow.compile()
    
    async def _analyze_intent(self, state: ShopBotState) -> ShopBotState:
        """AI-powered intent analysis with guaranteed JSON structure"""
        
        query = state["user_query"]
        
        # Use function calling instead of structured output to avoid warnings
        tools = [{
            "type": "function",
            "function": {
                "name": "analyze_intent",
                "description": "Analyze customer intent for routing",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "search_needed": {"type": "boolean", "description": "Whether product search is needed"},
                        "qa_needed": {"type": "boolean", "description": "Whether Q&A/policy info is needed"},
                        "vision_needed": {"type": "boolean", "description": "Whether vision processing is needed"},
                        "confidence": {"type": "number", "description": "Confidence score 0-1"},
                        "reasoning": {"type": "string", "description": "Brief explanation of the analysis"},
                        "query_type": {"type": "string", "enum": ["product_search", "policy_question", "multimodal", "complex"], "description": "Type of query"}
                    },
                    "required": ["search_needed", "qa_needed", "vision_needed", "confidence", "reasoning", "query_type"]
                }
            }
        }]
        
        intent_prompt = ChatPromptTemplate.from_messages([
            ("system", """Analyze customer queries for an outdoor gear ecommerce site.

INTENT TYPES:
- SEARCH: Customer wants to find products ("waterproof jacket", "hiking boots under $100")
- QA: Customer wants policies/info ("return policy", "care instructions", "shipping")
- VISION: Customer references an image ("like this but waterproof", "similar to the photo")
- COMPLEX: Multiple needs ("boots and return policy", "jacket like this plus shipping info")

CLASSIFICATION RULES:
- If query mentions "like this", "similar", "this one", "shown", "photo", "image" → vision_needed=True
- If query asks about returns, shipping, care, warranty, sizing → qa_needed=True  
- If query mentions product names, features, prices → search_needed=True
- Complex queries may need multiple agents

Be precise about what the customer actually needs."""),
            ("human", f"Query: {query}")
        ])
        
        try:
            messages = intent_prompt.format_messages()
            response = await self.intent_llm.ainvoke(messages, tools=tools, tool_choice="required")
            
            if hasattr(response, 'tool_calls') and response.tool_calls:
                tool_call = response.tool_calls[0]
                args = tool_call["args"]
                
                state["needs_search"] = args.get("search_needed", False)
                state["needs_qa"] = args.get("qa_needed", False)
                state["needs_vision"] = args.get("vision_needed", False)
                state["intent_analysis"] = {
                    "reasoning": args.get("reasoning", ""),
                    "confidence": args.get("confidence", 0.5),
                    "query_type": args.get("query_type", "product_search")
                }
            else:
                # Fallback if no tool calls
                raise Exception("No tool calls received")
            
        except Exception as e:
            # Fallback to simple heuristics
            query_lower = query.lower()
            
            # Simple keyword detection
            search_keywords = ["need", "want", "looking for", "show me", "find", "under $", "jacket", "boots", "pants"]
            qa_keywords = ["return", "policy", "how to", "care", "shipping", "warranty", "size"]
            vision_keywords = ["like this", "similar", "this one", "shown", "photo", "image"]
            
            has_search = any(keyword in query_lower for keyword in search_keywords)
            has_qa = any(keyword in query_lower for keyword in qa_keywords)
            has_vision = any(keyword in query_lower for keyword in vision_keywords)
            
            # Default to search if nothing else matches
            if not has_search and not has_qa and not has_vision:
                has_search = True
            
            state["needs_search"] = has_search
            state["needs_qa"] = has_qa
            state["needs_vision"] = has_vision
            state["intent_analysis"] = {
                "reasoning": f"Fallback analysis due to: {str(e)}",
                "confidence": 0.5,
                "query_type": "product_search"
            }
        
        return state
    
    def _route_after_analysis(self, state: ShopBotState) -> str:
        """Route based on intent analysis results"""
        
        search_needed = state["needs_search"]
        qa_needed = state["needs_qa"]
        vision_needed = state["needs_vision"]
        
        try:
            # Complex routing logic
            if vision_needed and (search_needed or qa_needed):
                return "vision_then_search"
            elif search_needed and qa_needed:
                return "search_then_qa"
            elif vision_needed:
                return "vision_only"
            elif search_needed:
                return "search_only"
            elif qa_needed:
                return "qa_only"
            else:
                return "search_only"  # Default fallback
                
        except Exception:
            return "error"
    
    async def _search_products(self, state: ShopBotState) -> ShopBotState:
        """Execute product search using SearchAgent"""
        
        try:
            search_response = await self.search_agent.process_query(state["user_query"])
            state["search_results"] = search_response.products_mentioned or []
            state["confidence_scores"]["search"] = search_response.confidence
            
            # Check if search results suggest QA is needed
            if search_response.content and any(phrase in search_response.content.lower() for phrase in 
                  ["care", "return", "policy", "warranty", "sizing", "shipping"]):
                state["needs_qa"] = True
                
        except Exception as e:
            state["search_results"] = []
            state["confidence_scores"]["search"] = 0.1
        
        return state
    
    async def _answer_questions(self, state: ShopBotState) -> ShopBotState:
        """Execute Q&A using QAAgent"""
        
        try:
            qa_response = await self.qa_agent.process_query(state["user_query"])
            state["qa_response"] = qa_response.content
            state["confidence_scores"]["qa"] = qa_response.confidence
            
        except Exception as e:
            state["qa_response"] = "I apologize, but I couldn't retrieve that information right now."
            state["confidence_scores"]["qa"] = 0.1
        
        return state
    
    async def _process_vision(self, state: ShopBotState) -> ShopBotState:
        """Execute vision processing using VisionAgent"""
        
        try:
            # For demo purposes, simulate vision processing
            # In production, this would process actual images
            if state.get("image_caption"):
                vision_response = await self.vision_agent.process_image_query(
                    image_base64=state["image_caption"],  # Simulated
                    user_text=state["user_query"]
                )
            else:
                # Extract potential item type from query for simulation
                query_lower = state["user_query"].lower()
                if "jacket" in query_lower:
                    item_type = "jacket"
                elif "boots" in query_lower:
                    item_type = "boots"
                elif "vest" in query_lower:
                    item_type = "vest"
                else:
                    item_type = "jacket"
                
                vision_response = await self.vision_agent.process_simulated_image(
                    item_type=item_type,
                    user_text=state["user_query"]
                )
            
            state["vision_response"] = vision_response.content
            state["search_results"] = vision_response.products_mentioned or []
            state["confidence_scores"]["vision"] = vision_response.confidence
            
        except Exception as e:
            state["vision_response"] = "I had trouble processing the image."
            state["confidence_scores"]["vision"] = 0.1
        
        return state
    
    def _check_after_search(self, state: ShopBotState) -> str:
        """Check what's needed after search"""
        if state["needs_qa"] and not state["qa_response"]:
            return "needs_qa"
        elif state["needs_vision"] and not state["vision_response"]:
            return "needs_vision"
        else:
            return "synthesis"
    
    def _check_after_qa(self, state: ShopBotState) -> str:
        """Check what's needed after QA"""
        if state["needs_search"] and not state["search_results"]:
            return "needs_search"
        elif state["needs_vision"] and not state["vision_response"]:
            return "needs_vision"
        else:
            return "synthesis"
    
    def _check_after_vision(self, state: ShopBotState) -> str:
        """Check what's needed after vision"""
        if state["needs_search"] and not state["search_results"]:
            return "needs_search"
        elif state["needs_qa"] and not state["qa_response"]:
            return "needs_qa"
        else:
            return "synthesis"
    
    async def _synthesize_response(self, state: ShopBotState) -> ShopBotState:
        """Combine agent outputs into coherent response"""
        
        # Collect all agent outputs
        components = []
        
        if state["search_results"]:
            components.append(f"Search results: Found {len(state['search_results'])} products")
        
        if state["qa_response"]:
            components.append(f"Policy information: {state['qa_response'][:100]}...")
        
        if state["vision_response"]:
            components.append(f"Vision analysis: {state['vision_response'][:100]}...")
        
        if not components:
            components.append("No specific information found")
        
        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful shopping assistant. Create a unified response that combines ALL available information.

CRITICAL: You must include BOTH product search results AND policy/Q&A information when both are available.

Guidelines:
- Always address ALL parts of the customer's query
- Present product results clearly with prices
- Include ALL relevant policy/care/warranty information 
- Combine search results and Q&A into one coherent response
- Use a conversational, helpful tone
- Don't mention internal agents or technical processes
- If the customer asks about products AND policies, provide BOTH"""),
            ("human", f"""Original customer query: {state['user_query']}

SEARCH RESULTS ({len(state['search_results'])} products found):
{state['search_results']}

QA INFORMATION ({len(state['qa_response'])} characters):
{state['qa_response']}

VISION INFORMATION:
{state['vision_response']}

REQUIREMENT: Create a response that addresses the customer's complete query, including BOTH product recommendations AND any policy/care information they requested.""")
        ])
        
        try:
            synthesis_response = await self.synthesis_llm.ainvoke(synthesis_prompt.format_messages())
            state["final_response"] = synthesis_response.content
        except Exception as e:
            # Improved fallback response that combines available information
            fallback_parts = []
            
            # Add product results if available
            if state["search_results"]:
                products = state["search_results"][:3]
                product_list = "\n".join([f"• {p['title']} - ${p['price']}" for p in products])
                fallback_parts.append(f"Here are some products that might interest you:\n\n{product_list}")
            
            # Add QA response if available
            if state["qa_response"]:
                fallback_parts.append(f"\n\n{state['qa_response']}")
            
            # Add vision response if available
            if state["vision_response"]:
                fallback_parts.append(f"\n\n{state['vision_response']}")
            
            # Combine all parts or provide default
            if fallback_parts:
                state["final_response"] = "".join(fallback_parts)
            else:
                state["final_response"] = "I'm here to help you find outdoor gear! What are you looking for?"
        
        return state
    
    async def _handle_error(self, state: ShopBotState) -> ShopBotState:
        """Handle errors gracefully"""
        state["final_response"] = "I apologize, but I'm having some technical difficulties. Please try rephrasing your question or contact our customer service team."
        return state
    
    async def chat(self, user_input: str, image_data: str = None) -> str:
        """Main interface for chatting with ShopBot"""
        
        initial_state = ShopBotState(
            messages=[HumanMessage(content=user_input)],
            user_query=user_input,
            search_results=[],
            qa_response="",
            vision_response="",
            needs_search=False,
            needs_qa=False,
            needs_vision=False,
            final_response="",
            intent_analysis={},
            image_caption=image_data or "",
            confidence_scores={}
        )
        
        try:
            final_state = await self.graph.ainvoke(initial_state)
            return final_state["final_response"]
        except Exception as e:
            return f"I apologize for the technical issue. Please try again or contact customer service. Error: {str(e)}"
    
    async def chat_with_image(self, user_input: str, image_type: str = "jacket") -> str:
        """Chat with simulated image input"""
        
        # Simulate image data
        simulated_image = f"simulated_{image_type}_image_data"
        
        return await self.chat(user_input, simulated_image)
    
    def get_workflow_info(self) -> Dict[str, Any]:
        """Get information about the workflow structure"""
        return {
            "agents": ["SearchAgent", "QAAgent", "VisionAgent"],
            "nodes": ["analyze_intent", "search_products", "answer_questions", "process_vision", "synthesize_response"],
            "entry_point": "analyze_intent",
            "capabilities": [
                "Product search with price filtering",
                "Business policy Q&A",
                "Image-based product search",
                "Multi-modal query handling",
                "Intelligent agent coordination"
            ]
        } 