import os
import pickle
import streamlit as st
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

DATA_DIR = "data"
VECTORSTORE_PATH = os.path.join(DATA_DIR, "vectorstore.pkl")

# Page config
st.set_page_config(page_title="Support Chatbot", page_icon="🤖", layout="centered")

@st.cache_resource
def load_vectorstore():
    if os.path.exists(VECTORSTORE_PATH):
        with open(VECTORSTORE_PATH, "rb") as f:
            chunks = pickle.load(f)
            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
            vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)
            return vectorstore
    return None

@st.cache_resource
def load_chain(_vectorstore):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    
    # Prompt
    system_prompt = (
        "You are a helpful customer support chatbot. Use the following pieces of retrieved "
        "context to answer the user's question. If you don't know the answer based on the "
        "context, just say that you don't know. Keep the answer concise and professional.\n\n"
        "Context: {context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    retriever = _vectorstore.as_retriever(search_kwargs={"k": 3})
    retrieval_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return retrieval_chain

def main():
    st.title("🤖 Customer Support Chatbot")
    st.markdown("Ask me anything about our products and services!")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("Sources"):
                    for idx, source in enumerate(message["sources"]):
                        source_name = source.metadata.get('source', 'Unknown')
                        page = source.metadata.get('page', '')
                        source_text = f"**{source_name}**" + (f" (Page {page})" if page else "")
                        st.markdown(f"{idx+1}. {source_text}")
                        st.caption(f'"{source.page_content[:200]}..."')

    # API Key check
    api_key_set = bool(os.environ.get("GEMINI_API_KEY")) and os.environ.get("GEMINI_API_KEY") != "your_api_key_here"
    if not api_key_set:
        st.error("Please add a valid GEMINI_API_KEY to your .env file.")
        return
        
    vectorstore = load_vectorstore()
    if not vectorstore:
        st.warning(f"No vector database found. Please add documents to '{DATA_DIR}/' and run 'python ingest.py' first.")
        return
        
    qa_chain = load_chain(vectorstore)

    if prompt := st.chat_input("How can I help you today?"):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = qa_chain.invoke({"input": prompt})
                    answer = response.get("answer", "I couldn't generate an answer.")
                    sources = response.get("context", [])
                    
                    st.markdown(answer)
                    
                    if sources:
                        with st.expander("Sources"):
                            for idx, source in enumerate(sources):
                                source_name = source.metadata.get('source', 'Unknown')
                                page = source.metadata.get('page', '')
                                source_text = f"**{source_name}**" + (f" (Page {page})" if page else "")
                                st.markdown(f"{idx+1}. {source_text}")
                                st.caption(f'"{source.page_content[:200]}..."')
                                
                    # Add to state
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "sources": sources
                    })
                except Exception as e:
                    st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
