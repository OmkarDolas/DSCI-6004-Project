import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


# ----------------------------
# CONFIG
# ----------------------------
st.set_page_config(page_title="Medibot", page_icon="🩺", layout="centered")

DB_FAISS_PATH = r"D:\Semester II\DSCI-6004\Medibot\vectorstore\db_faiss"

# Better than STREAMLIT_WATCHER_IGNORE_FILES: set in .streamlit/config.toml:
# [server]
# fileWatcherType = "none"


# ----------------------------
# CACHED RESOURCES
# ----------------------------
@st.cache_resource(show_spinner=False)
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    return db, embeddings

@st.cache_resource(show_spinner=False)
def load_llm_local(max_new_tokens: int, temperature: float):
    model_id = "HuggingFaceH4/zephyr-7b-beta"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=True,
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=pipe)

def set_custom_prompt(template: str):
    return PromptTemplate(template=template, input_variables=["context", "question"])


# ----------------------------
# UI HELPERS
# ----------------------------
CUSTOM_PROMPT_TEMPLATE = """Use the pieces of information provided in the context to answer user's question.
If you don't know the answer, say you don't know. Don't make up an answer.
Only answer from the given context.

Context:
{context}

Question:
{question}

Start the answer directly. No small talk.
"""


# ----------------------------
# SIDEBAR (ChatGPT-like controls)
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    k = st.slider("Top-k documents", 1, 10, 3)
    max_new_tokens = st.slider("Max new tokens", 64, 1024, 512, step=64)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.5, step=0.1)

    show_sources = st.toggle("Show sources", value=False)

    st.divider()
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Model: HuggingFaceH4/zephyr-7b-beta (local/offloaded if CPU)")


# ----------------------------
# MAIN APP
# ----------------------------
st.title("🩺 Medibot")
st.caption("Ask questions. Answers are generated **only** from your FAISS knowledge base.")

# Init chat state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me something from the knowledge base."}
    ]

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_prompt = st.chat_input("Message Medibot...")

if user_prompt:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Assistant response
    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown("⏳ Thinking...")

        try:
            vectorstore, _ = get_vectorstore()

            qa_chain = RetrievalQA.from_chain_type(
                llm=load_llm_local(max_new_tokens=max_new_tokens, temperature=temperature),
                chain_type="stuff",
                retriever=vectorstore.as_retriever(search_kwargs={"k": k}),
                return_source_documents=True,
                chain_type_kwargs={"prompt": set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)},
            )

            response = qa_chain.invoke({"query": user_prompt})

            answer = response.get("result", "").strip()
            source_docs = response.get("source_documents", [])

            thinking.empty()
            st.markdown(answer if answer else "I don't know based on the provided context.")

            # Optional: Show sources like ChatGPT “Sources”
            if show_sources and source_docs:
                with st.expander("Sources", expanded=False):
                    for i, d in enumerate(source_docs, start=1):
                        meta = d.metadata or {}
                        src = meta.get("source", meta.get("file_path", "Unknown source"))
                        page = meta.get("page", meta.get("page_number", ""))
                        snippet = (d.page_content or "")[:500].strip().replace("\n", " ")
                        st.markdown(f"**{i}. {src}** {f'(page {page})' if page != '' else ''}")
                        st.write(snippet + ("..." if len(d.page_content or "") > 500 else ""))

            # Save assistant message
            st.session_state.messages.append({"role": "assistant", "content": answer})

        except Exception as e:
            thinking.empty()
            st.error(f"Error: {e}")
