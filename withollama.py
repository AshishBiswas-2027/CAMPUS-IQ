from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from vectordb_new import load_or_rebuild, TOP_K
import requests
import sys

def check_ollama_server():
    """Verify Ollama server is running and accessible"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            print("[OK] Ollama server is running")
            return True
    except requests.exceptions.ConnectionError:
        print("[ERROR] Ollama server is not running on localhost:11434")
        print("  Please start Ollama first: ollama serve")
        return False
    except Exception as e:
        print(f"[ERROR] Error checking Ollama server: {e}")
        return False

def check_model_available(model_name="mistral:7b"):
    """Check if the specified model is downloaded"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2).json()
        models = [m['name'].split(':')[0] for m in response.get('models', [])]
        if 'mistral' in models:
            print(f"[OK] Model '{model_name}' is available")
            return True
        else:
            print(f"[ERROR] Model '{model_name}' not found")
            print("  Run: ollama pull mistral:7b")
            return False
    except Exception as e:
        print(f"[ERROR] Error checking available models: {e}")
        return False

if __name__ == "__main__":
    # Pre-flight checks
    if not check_ollama_server():
        sys.exit(1)
    
    if not check_model_available():
        sys.exit(1)
    
    try:
        print("Initializing model and retriever...")
        model = ChatOllama(model="mistral:7b", temperature=0.3)
        print("[OK] Model loaded")
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        sys.exit(1)
    
    try:
        # Test retriever has content
        retriever = load_or_rebuild(rebuild_if_empty=True)
        test_results = retriever.invoke("test")
        if not test_results:
            print("[WARN] Vector database appears to be empty")
            print("  Please ensure PDFs are in 'new_pdfs/' folder")
        else:
            print(f"[OK] Retriever loaded (top_k={TOP_K}, returned {len(test_results)} chunks for test query)")
    except Exception as e:
        print(f"[ERROR] Error loading retriever: {e}")
        sys.exit(1)
    
    try:
        print("Setting up QA chain...")
        template = """
        You are an expert for question-answering tasks about NITW.
        Use the following pieces of retrieved context about the college to answer the questions.
        If you dont know the answer, reply context not provided.
        Context from documents: {context}
        Question: {input}
        Answer:
        """
        prompt = ChatPromptTemplate.from_template(template)
        doc_chain = create_stuff_documents_chain(model, prompt)
        chain = create_retrieval_chain(retriever, doc_chain)
        print("[OK] QA chain ready\n")
    except Exception as e:
        print(f"[ERROR] Error setting up chain: {e}")
        sys.exit(1)
    
    # Main loop
    while True:
        try:
            question = input("\nAsk your question (q to quit): ").strip()
            
            if question.lower() == "q":
                print("Exiting...")
                break
            
            if not question:
                print("Please enter a valid question.")
                continue
            
            print("Processing...\n")
            result = chain.invoke({"input": question})
            print("\nAnswer: \n", result["answer"])
            
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"Error processing question: {e}")