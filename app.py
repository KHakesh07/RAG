import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from pypdf import PdfReader
import tempfile

#Page Configuration
st.set_page_config(
    page_title="Mini Rag With Gemini",
    page_icon="🤖",
    layout="wide",
)


# Load the api key from streamlit secrets
try:
    client = genai.Client(api_key=st.secrets["GOOGLE_API_KEY"])
except KeyError:
    st.error("API key not found in secrets.")
    st.stop()

# Load embedding model chached
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_embedding_model()

# Chunk Function

def chunk_text(text, chunk_size = 500, overlap = 100):
    words = text.split()
    if not words:
        return []
    
    overlap = min(overlap, chunk_size//2)  # Ensure overlap is less than chunk size
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)

        if i+chunk_size >= len(words):
            break  # Stop if we've reached the end of the text
    return chunks

# Build FAISS INDEX (Cached)
@st.cache_resource
def build_faiss_index(chunks):
    embeddings = embed_model.encode(chunks).astype('float32')
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, embeddings

# Retrieval
def retrieve(query, index, chunks, top_k=15):
    actual_k = min(len(chunks), top_k)
    if actual_k == 0:
        return []
    query_vector = embed_model.encode([query]).astype('float32')
    distances, indicees = index.search(np.array(query_vector), actual_k)


    valis_indices = [i for i in indicees[0] if i != -1]
    unique_indices = list(dict.fromkeys(valis_indices))  # Remove duplicates while preserving order
    return [chunks[i] for i in unique_indices]

# Gemini Generation
def generate_answer(query, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a precise AI assistant.
Answer ONLY using the provided context. If answer not in contenxt,
Say: "Sorry, I don't know the answer to that question based on the provided information."
Summarize the question
and Answer in a concise manner.

If the information is available, provide a summary.

If information is missing, explain what IS there (e.g., 'I see dates but no task descriptions').
Context: {context}
Question: {query}



Answer based only on context.
"""
    safety_setting = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    ]
    my_config = types.GenerateContentConfig(temperature=0.7, max_output_tokens=1000, safety_settings=safety_setting)
    try:
        response = client.models.generate_content(
            model= "gemini-2.5-flash-lite",    #"gemini-2.5-flash", 
            contents=prompt, 
            config=my_config
        )
        # Debugging: Print to console so you can see why it stopped
        print(f"Finish Reason: {response.candidates[0].finish_reason}")
        return response.text
    except Exception as e:
        if "quota" in str(e).lower():
            return "Daily API quota exceeded. Try again tomorrow."
        return f"Error during generation: {str(e)}"


# Document Processing
def extract_text_from_pdf(file):
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(file.read())
        reader = PdfReader(tmp_file.name)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
    return text


# Session limit (Rate Control)
if "request_count" not in st.session_state:
    st.session_state.request_count = 0
MAX_REQUESTS = 20

# Streamlit UI
st.title("Rretrieval-Augmented Generation with Gemini")

uploaded_files = st.file_uploader("Upload a PDF document", type=["pdf", "text"], accept_multiple_files=True)

if uploaded_files:
    all_document_text = ""
    for uploaded_file in uploaded_files:
        if uploaded_file.type == "application/pdf":
            all_document_text += extract_text_from_pdf(uploaded_file) + "\n"
        else:
            all_document_text += uploaded_file.read().decode("utf-8") + "\n"
    chunks = chunk_text(all_document_text)

    st.write(f"Total unique chunks found: {len(chunks)}")
    if len(chunks) == 0:
        st.error("Document appears empty.")
        st.stop()
    index, embeddings = build_faiss_index(chunks)
    st.success(f"Document processed and indexed {len(chunks)} chunks successfully!")

        
    query = st.text_input("Enter your question:")

    if query:
        if st.session_state.request_count >= MAX_REQUESTS:
            st.warning("Request limit reached. Please try again later.")
            st.stop()
        st.session_state.request_count += 1

        with st.spinner("Retrieving relevant information..."):
            if len(chunks) == 1:
                context = chunks
            else:
                context = retrieve(query, index, chunks)
    
        with st.spinner("Generating answer..."):
            answer = generate_answer(query, context)
    
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Answer:")
            st.write(answer)

        with col2:
            st.subheader("Retrieved Context:")
            for c in context:
                st.write("---")
                st.write(c[:500] + "...")

else:
    st.info("Please upload a PDF or text document to get started.")
