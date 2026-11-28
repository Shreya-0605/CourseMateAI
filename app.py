
import streamlit as st
import tempfile
import hashlib
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import JinaEmbeddings
from langchain_chroma import Chroma

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="CourseMate AI",
    page_icon="📚",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: white;
}

.main-title {
    font-size: 38px;
    font-weight: 700;
    color: white;
}

.subtitle {
    color: #9ca3af;
    font-size: 16px;
}

[data-testid="stChatMessage"] {
    background-color: #1c2333;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 12px;
}

section[data-testid="stSidebar"] {
    background-color: #151b29;
}
</style>
""", unsafe_allow_html=True)


# Load AI models only once
@st.cache_resource
def load_models():

    embedding_model = JinaEmbeddings()

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
        You are CourseMate AI, a helpful assistant.

        Answer questions using ONLY the provided context.
        Give clear and student-friendly answers.

        If the answer is not available in the context,
        say that you don't know.
        """),

        ("human", """
        Context:
        {context}

        Question:
        {question}
        """)
    ])

    return embedding_model, llm, prompt


embedding_model, llm, prompt = load_models()


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "processed_hash" not in st.session_state:
    st.session_state.processed_hash = None

if "processed_filename" not in st.session_state:
    st.session_state.processed_filename = None


# Sidebar
with st.sidebar:

    st.title("📚 CourseMate AI")

    st.markdown("---")

    st.subheader("Upload Your PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if uploaded_file:

        file_bytes = uploaded_file.getvalue()

        current_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if st.button("🚀 Process PDF", use_container_width=True):

            temp_path = None

            try:

                with st.spinner("Reading and processing your PDF..."):

                    # Save uploaded PDF temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(file_bytes)
                        temp_path = temp_file.name

                    # Load PDF
                    loader = PyPDFLoader(temp_path)
                    documents = loader.load()

                    if not documents:
                        raise ValueError("No pages found in this PDF.")

                    # Split text into chunks
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    chunks = splitter.split_documents(documents)

                    if not chunks:
                        raise ValueError("No readable text found in this PDF.")

                    # Create vector database
                    vectorstore = Chroma.from_documents(
                        documents=chunks,
                        embedding=embedding_model
                    )

                    # Create retriever
                    st.session_state.retriever = vectorstore.as_retriever(
                        search_type="mmr",
                        search_kwargs={
                            "k": 3,
                            "fetch_k": 10,
                            "lambda_mult": 0.5
                        }
                    )

                    st.session_state.processed_hash = current_hash
                    st.session_state.processed_filename = uploaded_file.name

                    # Reset old conversation
                    st.session_state.messages = []

                st.success("PDF processed successfully!")

            except Exception as e:

                st.error(f"PDF processing failed: {e}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    # Display document status
    if (
        uploaded_file
        and st.session_state.processed_hash == current_hash
    ):

        st.success("✅ PDF Ready!")

        st.write(
            f"**Document:** {st.session_state.processed_filename}"
        )

    elif uploaded_file:

        st.info("Click Process PDF to start.")

    st.markdown("---")

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by CourseMate AI")


# Main UI
st.markdown(
    '<div class="main-title">CourseMate AI ✨</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload your PDF and chat with your documents.</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# Welcome screen
if not st.session_state.messages:

    st.markdown("### 👋 Welcome to CourseMate AI!")

    st.markdown("""
    Upload your PDF and ask questions about its contents.

    **Example questions:**

    - Summarize this document.
    - Explain the important concepts.
    - What are the main topics?
    - Give me important points for my exam.
    """)


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
is_ready = (
    uploaded_file is not None
    and st.session_state.processed_hash == current_hash
    and st.session_state.retriever is not None
)

query = st.chat_input(
    "Ask something about your PDF...",
    disabled=not is_ready
)


# Generate answer
if query:

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching your PDF..."):

            try:

                # Retrieve relevant chunks
                docs = st.session_state.retriever.invoke(query)

                # Prepare context
                context = "\n\n".join(
                    [doc.page_content for doc in docs]
                )

                # Prepare prompt
                final_prompt = prompt.invoke({
                    "context": context,
                    "question": query
                })

                # Generate response
                response = llm.invoke(final_prompt)

                answer = response.content

                st.markdown(answer)

                # Display sources
                with st.expander("📄 View Sources"):

                    for i, doc in enumerate(docs):

                        page = doc.metadata.get("page", "N/A")

                        if isinstance(page, int):
                            page += 1

                        st.markdown(
                            f"**Source {i+1} | Page {page}**"
                        )

                        st.write(doc.page_content)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Something went wrong: {e}")
