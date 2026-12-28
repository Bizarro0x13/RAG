"""
Hands-on walkthrough of chunking, embeddings, retrieval and RAG.
Run: uv run src/learn_rag.py
Change the CHUNK_SIZE / OVERLAP / TOP_K values and rerun to see the effect.
"""
import math
import tempfile

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ---- knobs you can play with ------------------------------------------------
CHUNK_SIZE = 200     # max characters per chunk
OVERLAP = 40         # characters shared between neighbouring chunks
TOP_K = 2            # how many chunks to retrieve per question
SPLIT_ON_FULL_STOP = True  # True: one sentence per chunk (ignores CHUNK_SIZE/OVERLAP)

TEXT = """
LangChain is a framework for building applications powered by language models. \
It was created by Harrison Chase in October 2022. It provides components such as \
models, prompts, chains, agents and memory.

LangGraph is a library for building stateful, multi-actor applications on top of \
LangChain. Its key features are state management, cycles and loops, human-in-the-loop \
review and persistence, so an agent can pause, resume and remember.

Chroma is an open-source vector database. It stores text chunks together with their \
embeddings and finds the chunks whose vectors are closest to a query vector.

Embeddings turn text into a list of numbers. Texts with similar meaning get vectors \
that point in similar directions, which is what makes semantic search possible.
""".strip()

QUESTIONS = [
    "Who created LangChain?",
    "What is LangGraph good for?",
    "How does a vector database find relevant text?",
]


def step(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# ---- 1. CHUNKING ------------------------------------------------------------
print(f"Original text length: {len(TEXT)} characters")

if SPLIT_ON_FULL_STOP:
    step("1. CHUNKING  (split on full stops, overlap=0)")
    sentences = [s.strip() + "." for s in TEXT.split(".") if s.strip()]
    chunks = [Document(page_content=s, metadata={"source": "demo"}) for s in sentences]
else:
    step(f"1. CHUNKING  (chunk_size={CHUNK_SIZE}, overlap={OVERLAP})")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=OVERLAP)
    chunks = splitter.split_documents([Document(page_content=TEXT, metadata={"source": "demo"})])

for i, c in enumerate(chunks):
    print(f"\n--- chunk {i}  ({len(c.page_content)} chars) ---")
    print(c.page_content)

print("\nNotice: chunks break at paragraph/sentence boundaries where possible,")
print("and neighbouring chunks repeat about OVERLAP characters of each other.")

# ---- 2. EMBEDDINGS ----------------------------------------------------------
step("2. EMBEDDINGS  (text -> vector of numbers)")
embedder = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

sample = [
    "LangChain was created by Harrison Chase.",   # about who created it
    "Harrison Chase founded LangChain in 2022.",  # same meaning, different words
    "Chroma stores vectors for search.",          # different topic
]
vectors = embedder.embed_documents(sample)
print(f"Each text becomes a vector of {len(vectors[0])} numbers. First 5 of text 0:")
print(f"  {[round(x, 3) for x in vectors[0][:5]]}")

print("\nCosine similarity (1.0 = same direction = same meaning):")
for i in range(len(sample)):
    for j in range(i + 1, len(sample)):
        print(f"  [{i}] vs [{j}]: {cosine(vectors[i], vectors[j]):.3f}")
print("  -> [0] and [1] mean the same thing, so they score higher than [0] vs [2].")

# ---- 3. RETRIEVAL -----------------------------------------------------------
step(f"3. RETRIEVAL  (store chunks, search with top_k={TOP_K})")
store = Chroma.from_documents(
    documents=chunks,
    embedding=embedder,
    persist_directory=tempfile.mkdtemp(),
)

for q in QUESTIONS:
    print(f"\nQuestion: {q}")
    results = store.similarity_search_with_score(q, k=TOP_K)
    for doc, distance in results:
        print(f"  distance={distance:.3f}  |  {doc.page_content[:90].replace(chr(10), ' ')}...")
print("\n(Chroma returns a DISTANCE: lower = closer = more relevant.)")

# ---- 4. RAG -----------------------------------------------------------------
step("4. RAG  (retrieved chunks + question -> LLM answer)")
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = init_chat_model(model="claude-haiku-5-5", reasoning_effort="medium")
prompt = ChatPromptTemplate.from_template(
    "Answer using only this context. If it's not there, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer briefly:"
)

for q in QUESTIONS:
    docs = store.similarity_search(q, k=TOP_K)
    context = "\n---\n".join(d.page_content for d in docs)
    answer = (prompt | llm | StrOutputParser()).invoke({"context": context, "question": q})
    print(f"\nQ: {q}\nA: {answer}")

print("\nTry this: set TOP_K = 1, or CHUNK_SIZE = 60, and rerun. Watch what gets retrieved")
print("and whether the answer still holds.")
