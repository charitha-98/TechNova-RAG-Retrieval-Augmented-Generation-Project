import gradio as gr
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

print("Vector Database connecting...")

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = Chroma(
    persist_directory="vector_db", 
    embedding_function=embedding_model
)

print("⏳ Local Ollama (Llama 3.2) getting ready model...")

llm = ChatOllama(model="llama3.2", temperature=0.0)

def chat_response(message, history):
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    retrieved_docs = retriever.invoke(message)

   
    context_text = ""
    for doc in retrieved_docs:
        context_text += f"\n--- START CHUNK (Source: {doc.metadata['source']}) ---\n"
        context_text += doc.page_content
        context_text += "\n--- END CHUNK ---\n"
        
   
    system_prompt = (
        "You are an expert AI Support Assistant for TechNova company.\n"
        "Your task is to answer the user's question using ONLY the provided context below.\n\n"
        "STRICT RULES:\n"
        "1. Every factual statement you make must be directly backed by the context.\n"
        "2. You MUST provide inline source citations at the end of relevant sentences using the exact format: (source: filepath.md).\n"
        "3. If the context does not contain the answer, or if the context is irrelevant, you MUST reply honestly with: 'I am sorry, but I don't have that information in my knowledge base.' Do NOT invent any facts or sources.\n\n"
        f"CONTEXT:\n{context_text}"
    )
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])
    
    chain = prompt_template | llm
    
    
    try:
        response = chain.invoke({"question": message})
        return response.content
    except Exception as e:
        return f"Error: {str(e)}"


demo = gr.ChatInterface(
    fn=chat_response,
    title="TechNova AI Support Assistant",
    description="Ask me anything about TechNova products, corporate policies, or customer FAQs. Powered by Local Llama 3.2 & RAG!",
    examples=[
        "How much is the Nova Phone X1?",
        "What is the return window for NovaCare+ members?",
        "How do I make Italian pasta?"
    ],
    cache_examples=False
)

if __name__ == "__main__":
    print("Gradio UI is activating...")
    demo.launch(share=False) 