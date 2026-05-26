import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# 1. Initialize Streamlit Page Configuration
st.set_page_config(page_title="Semantic Search Engine", page_icon="🔍", layout="wide")

# 2. Load the Embedding Model (Cached to prevent reloading on every UI interaction)
@st.cache_resource
def load_embedding_model():
    # 'all-MiniLM-L6-v2' is fast, lightweight, and excellent for general semantic similarity
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# 3. Initialize ChromaDB (In-memory for easy deployment)
@st.cache_resource
def get_vector_db():
    client = chromadb.Client()
    # Create or get a collection to store our document vectors
    collection = client.get_or_create_collection(
        name="document_collection",
        metadata={"hnsw:space": "cosine"} # Use cosine similarity
    )
    return collection

model = load_embedding_model()
collection = get_vector_db()

# Sample Documents to populate our database initially
DEFAULT_DOCUMENTS = [
    "A vector database stores data as mathematical representations called embeddings.",
    "Artificial intelligence and machine learning are transforming modern software engineering.",
    "The golden retriever puppy chased its tail in the grassy backyard.",
    "Baking the perfect sourdough bread requires patience, a active starter, and high hydration.",
    "Quantum computing leverages superposition and entanglement to process complex data.",
    "To maintain good physical health, one should exercise regularly and eat balanced meals.",
    "The stock market experienced high volatility today due to unexpected inflation reports."
]

# 4. Streamlit UI Layout
st.title("🔍 Semantic Similarity Search Engine")
st.markdown("Search documents by *meaning* rather than exact keyword matches using Hugging Face Embeddings and ChromaDB.")

# Sidebar for managing documents
with st.sidebar:
    st.header("📄 Document Repository")
    st.write(f"Documents currently in DB: **{collection.count()}**")
    
    # Initialize database with defaults if empty
    if collection.count() == 0:
        if st.button("Populate DB with Sample Documents"):
            with st.spinner("Embedding and indexing sample documents..."):
                # Generate embeddings using Hugging Face
                embeddings = model.encode(DEFAULT_DOCUMENTS).tolist()
                # Create unique IDs
                ids = [f"doc_{i}" for i in range(len(DEFAULT_DOCUMENTS))]
                
                # Store in ChromaDB
                collection.add(
                    embeddings=embeddings,
                    documents=DEFAULT_DOCUMENTS,
                    ids=ids
                )
            st.success("Sample documents added successfully!")
            st.rerun()

    # Allow users to add their own custom document
    st.subheader("Add Custom Document")
    new_doc = st.text_area("Enter text:", placeholder="Type something to add to the knowledge base...")
    if st.button("Add to Database"):
        if new_doc.strip():
            with st.spinner("Processing text..."):
                doc_id = f"doc_custom_{collection.count() + 1}"
                embedding = model.encode([new_doc]).tolist()
                
                collection.add(
                    embeddings=embedding,
                    documents=[new_doc],
                    ids=[doc_id]
                )
            st.success("Document added!")
            st.rerun()
        else:
            st.warning("Please enter some text first.")

# Main Search Interface
query = st.text_input("💬 Enter your natural language query:", placeholder="e.g., Tell me about smart computers or cute animals...")

col1, col2 = st.columns([1, 4])
with col1:
    top_k = st.slider("Results to retrieve (Top K):", min_value=1, max_value=5, value=3)

if query:
    if collection.count() == 0:
        st.info("The database is empty. Please populate it using the sidebar first!")
    else:
        with st.spinner("Searching..."):
            # 1. Convert the user's query into an embedding vector
            query_embedding = model.encode([query]).tolist()
            
            # 2. Query the vector database
            results = collection.query(
                query_embeddings=query_embedding,
                n_results=top_k
            )
            
        st.subheader("🎯 Search Results")
        
        # 3. Parse and display the results cleanly
        if results and results['documents']:
            # ChromaDB returns nested lists; extract the first element
            docs = results['documents'][0]
            distances = results['distances'][0]
            ids = results['ids'][0]
            
            for i in range(len(docs)):
                # Calculate a friendly confidence score from cosine distance
                # Cosine distance ranges from 0 (identical) to 2 (opposite). 
                # Match score = 1 - (distance / 2) if normalized, or just show raw distance/similarity
                similarity_score = 1 - distances[i] 
                
                with st.container():
                    st.markdown(f"### Result #{i+1}")
                    st.info(f'"{docs[i]}"')
                    st.caption(f"**Document ID:** {ids[i]}  |  **Semantic Similarity Score:** {similarity_score:.4f}")
                    st.divider()
        else:
            st.warning("No matches found.")