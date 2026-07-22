from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from qa_system import BusinessKnowledgeRAG
from search_agent import AgentResponse
import os

class QAAgent:
    """RAG-powered agent for business policies and product knowledge"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-5.4-mini")
        self.name = "QAAgent"
        self.rag_system = BusinessKnowledgeRAG()
    
    async def process_query(self, query: str) -> AgentResponse:
        """Process Q&A queries using RAG"""
        
        try:
            # Get relevant context
            relevant_context = await self.rag_system.get_relevant_context(query)
            
            # Generate response
            response_content = await self._generate_response(query, relevant_context)
            
            # Assess confidence
            confidence = self._assess_confidence(query, relevant_context)
            
            return AgentResponse(
                agent_name=self.name,
                content=response_content,
                confidence=confidence
            )
        except Exception as e:
            return AgentResponse(
                agent_name=self.name,
                content="I apologize, but I'm having trouble accessing our policy information right now. Please contact customer service for assistance.",
                confidence=0.1
            )
    
    async def _generate_response(self, query: str, context: str) -> str:
        """Generate accurate responses using RAG context"""
        
        system_prompt = """You are a helpful customer service representative with deep knowledge of business policies and outdoor gear.

Guidelines:
- Answer questions about returns, shipping, warranties, and policies accurately
- Provide care instructions for outdoor gear and materials  
- Give sizing and fit advice based on our guidelines
- Be specific and cite policies when relevant
- If the context doesn't contain enough information, say so honestly
- Keep responses helpful and conversational
- Always prioritize customer satisfaction while being accurate about policies

Context Information:
{context}"""

        messages = [
            SystemMessage(content=system_prompt.format(context=context)),
            HumanMessage(content=f"Customer question: {query}")
        ]
        
        response = await self.llm.ainvoke(messages)
        return response.content
    
    def _assess_confidence(self, query: str, context: str) -> float:
        """Assess confidence in the response based on context relevance"""
        
        query_lower = query.lower()
        context_lower = context.lower()
        
        # Check for relevant keywords
        policy_keywords = ["return", "shipping", "warranty", "exchange", "refund"]
        care_keywords = ["care", "wash", "clean", "maintain", "dry"]
        sizing_keywords = ["size", "fit", "sizing", "chart"]
        
        relevant_keywords = 0
        total_keywords = 0
        
        for keyword_set in [policy_keywords, care_keywords, sizing_keywords]:
            for keyword in keyword_set:
                total_keywords += 1
                if keyword in query_lower and keyword in context_lower:
                    relevant_keywords += 1
        
        # Base confidence on keyword overlap
        if total_keywords > 0:
            keyword_confidence = relevant_keywords / total_keywords
        else:
            keyword_confidence = 0.5
        
        # Adjust based on context length (more context = higher confidence)
        context_confidence = min(len(context) / 1000, 1.0)
        
        # Combine factors
        final_confidence = (keyword_confidence * 0.7) + (context_confidence * 0.3)
        
        return max(0.2, min(0.95, final_confidence))
    
    async def handle_policy_query(self, query: str, policy_type: str = None) -> AgentResponse:
        """Handle specific policy queries with targeted retrieval"""
        
        if policy_type:
            enhanced_query = f"{policy_type} {query}"
        else:
            enhanced_query = query
        
        return await self.process_query(enhanced_query)
    
    def get_available_topics(self) -> list:
        """Get list of available knowledge topics"""
        return [
            "Return Policy",
            "Exchange Policy", 
            "Shipping Policy",
            "Product Care Instructions",
            "Sizing Guidelines",
            "Warranty Information",
            "Customer Service"
        ] 