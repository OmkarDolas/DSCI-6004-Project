import os

from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


# Step 1: Setup LLM using local model
def load_llm_local():
    model_id = "HuggingFaceH4/zephyr-7b-beta"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",   # will offload to CPU/disk if needed
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.5,
        do_sample=True,
        return_full_text=False,   # helps reduce prompt echo
    )

    return HuggingFacePipeline(pipeline=pipe)


# Step 2: Prompt (modern)
PROMPT = ChatPromptTemplate.from_template(
    """Use the pieces of information provided in the context to answer the user's question.
If you don't know the answer, say you don't know. Don't make up an answer.
Only answer from the given context.

Context:
{context}

Question:
{input}

Start the answer directly. No small talk.
"""
)


# Load Database
DB_FAISS_PATH = r"D:\Semester II\DSCI-6004\Medibot\vectorstore\db_faiss"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={"k": 3})

# Build chain (replacement for RetrievalQA)
llm = load_llm_local()
combine_docs_chain = create_stuff_documents_chain(llm, PROMPT)
rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

# Run
user_query = input("Write Query Here: ")
response = rag_chain.invoke({"input": user_query})

print("\nRESULT:", response["answer"])
# If you want to see retrieved docs:
print("\nSOURCE DOCUMENTS:", response["context"])
