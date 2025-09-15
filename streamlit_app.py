import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

# ✅ Updated FAISS import
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

# ✅ Mistral imports
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI

# Set your Mistral API key here
os.environ['MISTRAL_API_KEY'] = "tJiMDICbNxnMxooG97QfpfsA0C0rsCps"

def get_pdf_text(uploaded_files):
    """Extract text from uploaded PDFs."""
    text = ""
    for uploaded_file in uploaded_files:
        pdf_reader = PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def get_text_chunks(text):
    """Split extracted text into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """Create and save FAISS vector store using Mistral embeddings."""
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    """Build the QA chain with Mistral chat model."""
    prompt_template = """
    Answer the question as detailed as possible from the provided context. 
    If the answer is not in the context, say: "I can't help you with irrelevant context."
    
    Context:\n{context}\n
    Question:\n{question}\n
    Answer:
    """
    model = ChatMistralAI(model="mistral-medium", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

def user_input(user_question):
    """Handle user queries with vector search + QA chain."""
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question)
    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    return response["output_text"]

def main():
    st.set_page_config(page_title="Chitreshtha.ai")
    st.header("Chitreshtha.ai - AI Smart Tutor") 
    st.info("⚠️ **Disclaimer:** This is an experimental project. Use at your own risk.")

    if "history" not in st.session_state:
        st.session_state.history = []
    if "memory_activated" not in st.session_state:
        st.session_state.memory_activated = False

    # PDF upload section
    uploaded_files = st.file_uploader("Upload your PDF file(s)", type=['pdf'], accept_multiple_files=True)

    if uploaded_files and not st.session_state.memory_activated:
        if st.button("Activate Memory"):
            with st.spinner("Processing PDFs..."):
                try:
                    raw_text = get_pdf_text(uploaded_files)
                    text_chunks = get_text_chunks(raw_text)
                    get_vector_store(text_chunks)
                    st.session_state.memory_activated = True
                    st.success("Memory Activated successfully!")
                except Exception as e:
                    st.error(f"An error occurred: {e}")

    if st.session_state.memory_activated:
        user_question = st.chat_input("Your question")
        if user_question:
            with st.spinner("Thinking..."):
                response = user_input(user_question)
                st.session_state.history.append({"user": user_question, "bot": response})

        for chat in st.session_state.history:
            st.chat_message("user").write(chat["user"])
            st.chat_message("bot").write(chat["bot"])

    with st.sidebar:
        st.title("Memory Status")
        if st.session_state.memory_activated:
            st.success("Memory is activated!")
        else:
            st.warning("Upload PDFs and activate memory to start.")

if __name__ == "__main__":
    main()
