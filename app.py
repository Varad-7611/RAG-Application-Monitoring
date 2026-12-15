import os
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError
from langsmith import traceable
from backend import extract_pdf_pypdf, extract_pdf_unstructured, extract_txt, split_text, get_vectorstore, get_chain
# ENV

load_dotenv()


def _get_streamlit_secret(name):
    try:
        return st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None


def _configure_langsmith():
    api_key = (
        os.getenv("LANGSMITH_API_KEY")
        or os.getenv("LANGCHAIN_API_KEY")
        or _get_streamlit_secret("LANGSMITH_API_KEY")
        or _get_streamlit_secret("LANGCHAIN_API_KEY")
    )
    if not api_key:
        return

    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_TRACING"] = str(
        os.getenv("LANGSMITH_TRACING")
        or os.getenv("LANGCHAIN_TRACING_V2")
        or _get_streamlit_secret("LANGSMITH_TRACING")
        or "true"
    )

    endpoint = (
        os.getenv("LANGSMITH_ENDPOINT")
        or os.getenv("LANGCHAIN_ENDPOINT")
        or _get_streamlit_secret("LANGSMITH_ENDPOINT")
        or _get_streamlit_secret("LANGCHAIN_ENDPOINT")
    )
    if endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = endpoint

    project = (
        os.getenv("LANGSMITH_PROJECT")
        or os.getenv("LANGCHAIN_PROJECT")
        or os.getenv("LANGCHAIN_PROJECT_NAME")
        or _get_streamlit_secret("LANGSMITH_PROJECT")
        or _get_streamlit_secret("LANGCHAIN_PROJECT_NAME")
    )
    if project:
        os.environ["LANGSMITH_PROJECT"] = project


_configure_langsmith()


GROQ_API_KEY = (
    os.getenv("GROQ_API_KEY")
    or _get_streamlit_secret("GROQ_API_KEY")
)


@traceable(name="Document chunk counts", run_type="chain")
def trace_document_chunk_counts(file_chunk_counts, total_chunks):
    return {
        "files": file_chunk_counts,
        "total_chunks": total_chunks
    }


# STREAMLIT CONFIG

st.set_page_config(
    page_title="AI-Based Document Retrieval Bot",
    layout="wide"
)

# Styling 

st.markdown("""
<style>
h1 { font-size: 1.7rem !important; font-weight: 600; }
.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 6px;
    padding: 0.35rem 0.8rem;
    font-size: 0.85rem;
    transition: all 0.25s ease-in-out;
}
.stButton > button:hover {
    background-color: #1e40af;
    color : black;
    transform: translateY(-2px) scale(1.04);
    box-shadow: 0 6px 16px rgba(37,99,235,0.45);
}
.stChatMessage {
    border-radius: 10px;
    padding: 10px;
    margin-bottom: 10px;
    transition: all 0.25s ease-in-out;
}
.stChatMessage:hover {
     transform: translateY(2px) scale(1.01);
}

</style>
""", unsafe_allow_html=True)


def main():
    st.title("📄 AI-Based Document Retrieval Bot")

    if not GROQ_API_KEY:
        st.error("GROQ_API_KEY not found")
        st.stop()

    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "document_chunk_counts" not in st.session_state:
        st.session_state.document_chunk_counts = []

    # Sidebar 
    with st.sidebar:
        st.header("📤 Upload Documents")

        uploaded_files = st.file_uploader(
            "Upload PDF / TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True
        )

        if st.button("Process Documents"):
            if not uploaded_files:
                st.error("Upload at least one document")
            else:
                all_chunks = []
                file_chunk_counts = []

                with st.spinner("Processing documents..."):
                    for file in uploaded_files:
                        text = ""

                        if file.name.endswith(".pdf"):
                            text = extract_pdf_pypdf(file)

                            if len(text.strip()) < 50:
                                st.info(f"OCR used for: {file.name}")
                                file.seek(0)
                                text = extract_pdf_unstructured(file)

                        elif file.name.endswith(".txt"):
                            text = extract_txt(file)

                        if len(text.strip()) < 50:
                            st.warning(f"Skipped (no text): {file.name}")
                            file_chunk_counts.append({
                                "file": file.name,
                                "chunks": 0,
                                "status": "skipped"
                            })
                            continue

                        chunks = split_text(text)
                        all_chunks.extend(chunks)
                        file_chunk_counts.append({
                            "file": file.name,
                            "chunks": len(chunks),
                            "status": "processed"
                        })

                    total_chunks = len(all_chunks)
                    st.session_state.document_chunk_counts = file_chunk_counts
                    trace_document_chunk_counts(file_chunk_counts, total_chunks)

                    if not all_chunks:
                        st.error("No readable text found")
                        st.stop()

                    st.session_state.vectorstore = get_vectorstore(all_chunks)
                    st.success(
                        f"Processed {total_chunks} chunks from "
                        f"{sum(item['status'] == 'processed' for item in file_chunk_counts)} documents."
                    )
                    st.dataframe(file_chunk_counts, hide_index=True)


    # Chat History 

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


    # Chat Input 
    if question := st.chat_input("Ask a question across all documents"):
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("assistant"):
            if not st.session_state.vectorstore:
                st.warning("Upload and process documents first")
            else:
                with st.spinner("Thinking..."):
                    total_chunks = sum(
                        item["chunks"]
                        for item in st.session_state.document_chunk_counts
                    )
                    chain = get_chain(
                        st.session_state.vectorstore,
                        api_key=GROQ_API_KEY
                    ).with_config(metadata={
                        "document_count": len(st.session_state.document_chunk_counts),
                        "total_chunks": total_chunks
                    })
                    response = chain.invoke(question)

                    answer = (
                        response.content
                        if hasattr(response, "content")
                        else str(response)
                    )

                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
        
if __name__ == "__main__":
    main()
    