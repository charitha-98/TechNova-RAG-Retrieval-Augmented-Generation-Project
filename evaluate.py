import os
import json
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

def load_json(filepath):
    """read JASON file and get data"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(filepath, data):
    """results JASON"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

def main():
    print("Evaluation Process starting...")

   
    print("Vector Database connecting...")
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory="vector_db", 
        embedding_function=embedding_model
    )

   
    print("Local Ollama (Llama 3.2) ready to process...")
    llm = ChatOllama(model="llama3.2", temperature=0.0)

    
    questions_path = os.path.join("evaluation", "questions.json")
    if not os.path.exists(questions_path):
        print(f"Error: '{questions_path}' file could not find! please check")
        return
        
    eval_data = load_json(questions_path)
    questions_list = eval_data.get("questions", [])
    print(f"total system questions: {len(questions_list)}")

    predictions = []

    
    for idx, q_info in enumerate(questions_list):
        q_id = q_info.get("id")
        question = q_info.get("question")
        category = q_info.get("category", "All")
        
        print(f"[{idx+1}/{len(questions_list)}] Q_ID: {q_id} finding answers...")

        
        search_kwargs = {"k": 3}
        if category and category != "All":
            search_kwargs["filter"] = {"category": category}
            
        retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
        retrieved_docs = retriever.invoke(question)

       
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
            response = chain.invoke({"question": question})
            answer = response.content
        except Exception as e:
            print(f"Q_ID: {q_id} at the error: {e}")
            answer = "I am sorry, but I encountered an error while processing your request."

       
        predictions.append({
            "id": q_id,
            "answer": answer
        })

    
    output_path = "predictions.json"
    save_json(output_path, {"predictions": predictions})
    print(f"\nsucesse! gebarated all the questions '{output_path}' file saved.")

if __name__ == "__main__":
    main()