import os
import tempfile
import uuid
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_community.vectorstores import InMemoryVectorStore
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

# data in st session
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


def process_document(path):
    # load the documents
    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()

    # split into chunk
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(documents=docs)

    # Embeddings and vectorDB
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vector_store = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings
    )
    st.session_state.vector_store = vector_store

    # create agent, tool, llm, prompt
    llm = ChatGroq(model="openai/gpt-oss-20b")

    @tool
    def retrieve_context(query: str):
        """Retrieve documents relevant to a query from the knowledge base."""
        context = ""
        docs = vector_store.similarity_search(query=query, k=3)
        for doc in docs:
            context += doc.page_content + "\n"
        return context

    system_prompt = """You are a helpful assistant that answers questions using retrieved context.
    My knowledge base consists of the details from the uploaded documents.
    Always use the 'retrieve_context' tool for questions requiring knowledge from the uploaded documents.
    """

    memory = InMemorySaver()

    agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=memory
    )

    st.session_state.agent = agent
    st.session_state.document_uploaded = True


# upload ui
if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label="select pdf files", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        with st.spinner("processing.."):
            with tempfile.TemporaryDirectory() as temp_dir:
                for file in uploaded:
                    file_path = os.path.join(temp_dir, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.getvalue())
                process_document(temp_dir)
            st.rerun()

# chat ui
if st.session_state.document_uploaded and st.session_state.agent:
    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content")
        st.chat_message(role).markdown(content)

    query = st.chat_input("Ask Anything Related to uploaded documents.")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        st.chat_message("user").markdown(query)
        res = st.session_state.agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            {"configurable": {"thread_id": st.session_state.thread_id}}
        )
        answer = res["messages"][-1].content
        st.chat_message("ai").markdown(answer)
        st.session_state.messages.append({"role": "ai", "content": answer})
