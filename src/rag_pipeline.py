from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv
import tempfile

load_dotenv()
embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
)

KNOWLEDGE_BASE = """
# LangChain Framework

LangChain is a framework for developing applications powered by language models. It was created by Harrison Chase in October 2022.

## Core Components

1. **Models**: LangChain supports various LLM providers including OpenAI, Anthropic, and local models.

2. **Prompts**: Templates for structuring inputs to language models.

3. **Chains**: Sequences of calls to models and other components.

4. **Agents**: Systems that use LLMs to determine which actions to take.

5. **Memory**: Components for persisting state between chain/agent calls.

## LangGraph

LangGraph is a library for building stateful, multi-actor applications. Key features:
- State management
- Cycles and loops
- Human-in-the-loop
- Persistence

## Pricing

LangChain itself is open source and free. LangSmith (the observability platform) has a free tier and paid plans starting at $39/month.

## Getting Started

Install with: pip install langchain langchain-openai
Create your first chain in under 10 lines of code.
"""

llm = init_chat_model(model="claude-haiku-5-5", reasoning_effort="medium")


def create_kb():

        # split on full stops, zero overlap: one sentence per chunk
        sentences = [s.strip() + "." for s in KNOWLEDGE_BASE.split(".") if s.strip()]
        chunks = [Document(page_content=s, metadata={"source": "langchain_knowledge_base.md"}) for s in sentences]
        print(f"Created {len(chunks)} chunks")

        # create a vector store from the chunks
        vector_store = Chroma.from_documents(
                documents = chunks,
                embedding = embeddings_model,
                persist_directory = tempfile.mkdtemp(),
        )
        return vector_store

def demo_basic_rag():
        vector_store = create_kb()
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 2})
        # llm = init_chat_model(
        #         model="gpt-4o-mini",
        #         temperature=0.2
        # )

        prompt = ChatPromptTemplate.from_template(
                """
                Answer the question based only on the following context:
                {context}
                Question: {question}
                Answer: 

                Make sure to answer in concise manner, and if you don't know then answer, just say "I don't know
                """
        )

        def format_docs(docs):
                return "\n\n".join([doc.page_content for doc in docs])

        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )

        # Test the RAG chain
        # test
        questions = [
                "What is LangChain?",
                "Who created LngChain?",
                "What is LangGraph used for?",
                "When was Langchain created?"
        ]

        print("Basic RAG Demo:\n")
        for q in questions:
                answer = rag_chain.invoke(q)
                print(f"Q: {q}")
                print(f"A: {answer}\n")

if __name__ == "__main__":
    demo_basic_rag()