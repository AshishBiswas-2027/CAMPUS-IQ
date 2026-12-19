import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chrome_langchain_cb_new10_cs400_co200")
COLLECTION_NAME = "College_documents_8"
PDF_FOLDER = os.path.join(BASE_DIR, "new_pdfs")
CHUNK_SIZE = 400
CHUNK_OVERLAP = 200
TOP_K = 10

def load_pdf_documents(folder_path=PDF_FOLDER):
    docs = []
    if not os.path.exists(folder_path):
        print(f"PDF folder not found: {folder_path}")
        return docs

    loader = PyPDFDirectoryLoader(folder_path)
    pdf_docs = loader.load()
    print(f"Found {len(pdf_docs)} PDF pages in {folder_path}")

    for doc in pdf_docs:
        if "source" not in doc.metadata:
            doc.metadata["source"] = doc.metadata.get("file_path", "")
        docs.append(doc)

    print(f"Total PDF pages prepared: {len(docs)}")
    return docs

def get_collection_count(vector_store):
    try:
        col = vector_store._collection
        return col.count()
    except Exception:
        return None

def load_or_rebuild(db_path=DB_PATH, rebuild_if_empty=True):
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    
    # Initialize Chroma
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=db_path,
        embedding_function=embeddings
    )
    
    # Check existence
    count = get_collection_count(vector_store)
    print("Current VectorStore count:", count)
    needs_rebuild = rebuild_if_empty and (count == 0 or count is None)

    if needs_rebuild:
        print("Building new Index (Unstructured + Markdown + RecursiveSplit)...")
        os.makedirs(db_path, exist_ok=True)

        md_docs = load_pdf_documents()

        if md_docs:
            print("Splitting Markdown sections into smaller chunks...")
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            final_docs = text_splitter.split_documents(md_docs)
            print(f"Total small chunks to index: {len(final_docs)}")

            print(f"Adding {len(final_docs)} documents to Chroma in batches...")
            
            # Batching
            batch_size = 100 
            for i in range(0, len(final_docs), batch_size):
                batch = final_docs[i : i + batch_size]
                print(f"  Processing batch {i} to {i + len(batch)}...")
                vector_store.add_documents(batch)
            
            print("Indexing complete. Persisting...")
            vector_store.persist()
        else:
            print("No documents found to index.")
    
    # Return only the top matching chunks per query.
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    
    return retriever

if __name__ == "__main__":
    print("Initializing Retriever...")
    try:
        retriever = load_or_rebuild(rebuild_if_empty=True)
        
        if retriever:
            print("\nTest Query: 'curriculum'")
            results = retriever.invoke("What is the curriculum?")
            print(f"Retrieved {len(results)} chunks.")
            for i, doc in enumerate(results):
                preview = (doc.page_content or "")[:200].replace("\n", " ")
                print(f"Result {i+1}: {preview}...")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ != "__main__":
    retriever = load_or_rebuild(rebuild_if_empty=False)
