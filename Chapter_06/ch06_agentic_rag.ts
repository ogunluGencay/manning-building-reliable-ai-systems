/**
 * Chapter 6: Agentic RAG System - TypeScript
 * =====================================================
 * Sections 6.3.2 through 6.3.7: building an agentic RAG system
 * with tool usage, memory, and transparent decision making.
 */

// ============================================================
// Section 6.3.2 - Setting Up Dependencies
// ============================================================

import { ChatOpenAI } from '@langchain/openai';
import { OpenAIEmbeddings } from '@langchain/openai';
import { createRetrievalChain } from 'langchain/chains/retrieval';
import { createStuffDocumentsChain } from 'langchain/chains/combine_documents';
import { DynamicTool } from '@langchain/core/tools';
import { AgentExecutor, createOpenAIFunctionsAgent } from 'langchain/agents';
import { Document } from '@langchain/core/documents';
import { MemoryVectorStore } from 'langchain/vectorstores/memory';
import {
  ChatPromptTemplate,
  SystemMessagePromptTemplate,
  HumanMessagePromptTemplate,
  AIMessagePromptTemplate,
  MessagesPlaceholder
} from '@langchain/core/prompts';
import { HumanMessage, AIMessage } from '@langchain/core/messages';
import crypto from 'crypto';

interface Message {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: number;
}

const model = new ChatOpenAI({ modelName: 'gpt-4' });
const embeddings = new OpenAIEmbeddings();

function generateId(): string {
  return crypto.randomUUID();
}


// ============================================================
// Section 6.3.3 - Building the Knowledge Base
// ============================================================

const travelDocs = [
  "The Eiffel Tower is 324 meters tall.",
  "The Louvre houses the Mona Lisa.",
  "Notre-Dame Cathedral is being restored.",
  "The Seine River runs through Paris."
].map(text => new Document({ pageContent: text }));     //A

const vectorStore = await MemoryVectorStore.fromDocuments(
  travelDocs,
  embeddings                                            //B
);

const retriever = vectorStore.asRetriever();
const questionAnswerChain = await createStuffDocumentsChain({
  llm: model,
  prompt: ChatPromptTemplate.fromTemplate(
    "Answer the question based on the context:\n\nContext: {context}\n\nQuestion: {input}"
  ),
});
const retrievalChain = await createRetrievalChain({
  combineDocsChain: questionAnswerChain,
  retriever,
});


// ============================================================
// Section 6.3.4 - Creating Interactive Tools
// ============================================================

async function getWeather(location: string): Promise<string> {
  // In production, this would call a real weather API
  return `The current weather in ${location} is 20°C and partly cloudy.`;
}

const tools = [
  new DynamicTool({
    name: "travel_knowledge",
    description: "Useful for answering questions about travel destinations, landmarks, and tourist attractions",
    func: async (input: string) => {
      const result = await retrievalChain.invoke({ input });
      return result.answer;
    },
  }),
  new DynamicTool({
    name: "weather_service",
    description: "Get the current weather conditions for a specific location or city",
    func: async (location: string) => {
      return await getWeather(location);                                     //B
    },
  }),
];


// ============================================================
// Section 6.3.5 - Configuring the Agent's Behavior
// ============================================================

const agentPrompt = ChatPromptTemplate.fromMessages([
  SystemMessagePromptTemplate.fromTemplate(
    "You are a helpful travel assistant. Provide direct and concise answers. Use the available tools to get accurate information about travel destinations and weather conditions."  //A
  ),
  new MessagesPlaceholder("chat_history"),              //B
  HumanMessagePromptTemplate.fromTemplate("{input}"),
  new MessagesPlaceholder("agent_scratchpad"),          //C
]);

const agent = await createOpenAIFunctionsAgent({
  llm: model,
  tools,
  prompt: agentPrompt,
});

const executor = new AgentExecutor({
  agent,
  tools,
  returnIntermediateSteps: false,                       //D
});


// ============================================================
// Section 6.3.6 - Implementing Transparent Decision Making
// NOTE: In a React app, use useState<Message[]> for state.
// ============================================================

// In a React application, messages state would be managed like:
// const [messages, setMessages] = useState<Message[]>([]);
let messages: Message[] = [];
function setMessages(updater: (prev: Message[]) => Message[]) {
  messages = updater(messages);
}

const chatHistory: (HumanMessage | AIMessage)[] = [];

const result = await executor.invoke({
  input: "Tell me about the Eiffel Tower",
  chat_history: chatHistory
}, {
  callbacks: [{
    handleAgentAction(action: any) {
      const toolInput = typeof action.toolInput === 'string' 
        ? action.toolInput 
        : JSON.stringify(action.toolInput);              //A
        
      const toolMessage: Message = {
        id: generateId(),
        role: 'system',
        content: `Thinking: I'll use the ${action.tool} tool to find information about "${toolInput}"`,  //B
        timestamp: Date.now()
      };
      setMessages(prev => [...prev, toolMessage]);
    }
  }]
});


// ============================================================
// Section 6.3.7 - Managing Conversation Context
// ============================================================

const formattedHistory = messages.map(m =>
  m.role === 'user' 
    ? new HumanMessage(m.content)
    : new AIMessage(m.content)                          //A
);

const exampleQueries = [
  "What's the weather like in Paris?",
  "Tell me about the Eiffel Tower",
  "What are the main attractions in Paris?",
  "Is it a good time to visit Notre-Dame?"              //B
];


// ============================================================
// Section 6.3.8 - Production Error Handling
// ============================================================

// Example query
const query = "Tell me about the Eiffel Tower and the current weather in Paris.";
const response = await executor.invoke({ input: query, chat_history: [] });
console.log(response.output);
