# Learnings

Three topics, kept separate so each can be reviewed on its own:

1. **Basic RAG**: the pipeline, retrieval, and how the chain runs.
2. **Text splitters**: how documents are chunked, and what chunking does to answers.
3. **Embeddings**: how text becomes vectors, similarity, and caching.

---

# Topic 1: Basic RAG

## What we built

- **`src/rag_pipeline.py`**: a basic RAG pipeline.
  1. Takes a small knowledge base about LangChain and LangGraph.
  2. Splits it into chunks.
  3. Turns each chunk into an embedding and stores it in Chroma.
  4. For each question, retrieves the most similar chunks.
  5. Sends the chunks and the question to Claude, which answers from them.
- **`src/learn_rag.py`**: a walkthrough script that prints each step, so we can see what happens inside RAG. It has three settings you can change: `CHUNK_SIZE`, `OVERLAP` and `TOP_K`. It also has a `SPLIT_ON_FULL_STOP` switch.
- **`src/main.py`**: a quick check that the OpenAI and Anthropic keys work.

## Setup we did

- `uv` was already installed. We added these packages with `uv add`:
  - `langchain-core`, `langgraph`, `langchain-openai`, `langchain-anthropic`, `python-dotenv`
  - `langchain-community`, `chromadb`, `langchain`, `langchain-chroma`
  - `langchain-huggingface`, `sentence-transformers` (for the free local embeddings)
- Run files with `uv run src/<file>.py`.

## Main concepts

- **RAG** = Retrieve, then Generate. The model answers from documents we fetch for it, so it doesn't have to rely on memory.
- **Vector store (Chroma)** = stores the chunks and their vectors, and finds the closest ones to a question.
- **Distance** = Chroma's measure of how far a chunk is from the question. Lower is closer and more relevant.
- **Retriever** = the piece that takes a question and returns the top `k` chunks.
- **`k` (`TOP_K`)** = how many chunks are retrieved for each question.

## How the question flows through the chain

Question: how does the question reach `rag_chain` and then the LLM?

- `rag_chain.invoke(q)` starts with the question string.
- The dictionary `{"context": ..., "question": ...}` runs on that string:
  - `context` = the retriever finds the top `k` chunks, and `format_docs` joins their text.
  - `question` = `RunnablePassthrough()` passes the question through unchanged.
- The dictionary's keys must match the placeholders in the prompt (`{context}`, `{question}`).
- `prompt` fills the placeholders and produces the full prompt text.
- `llm` (Claude) receives the prompt and returns an `AIMessage` object.
- `StrOutputParser()` pulls the plain text out of that message, so the final answer is a string.
- `|` connects each step's output to the next step's input.

## Notes to remember

- **Retrieval decides the answer.** If the right chunk isn't retrieved, the model can't answer, no matter how good it is. Most RAG problems start with chunking or retrieval, not the model.
- **The prompt controls honesty.** "Answer using only this context" makes the model say "I don't know" instead of guessing, but it also means a bad retrieval gives a bad answer.
- **`k` matters with small chunks.** With one sentence per chunk, `k=2` can miss the sentence that holds the answer. A larger `k` gives the model more to work with, at the cost of a longer prompt.

## Open questions (RAG)

- Use a larger `k` with sentence-level chunks?
- Save the `rag_pipeline.py` chunk list to a log file?

---

# Topic 2: Text splitters

## What a splitter does

A splitter breaks a long text into chunks. Chunks are what get embedded and retrieved, so the splitter's choices decide what the model can find.

- **Chunking** = splitting a long text into smaller pieces. Each chunk is embedded and searched separately.

## Chunking experiments

Text: a 766-character description of LangChain, LangGraph, Chroma and embeddings (from `src/learn_rag.py`).

| Setting | Chunks | What happened |
|---|---|---|
| Size 200, overlap 40 | 6 | Best of the three. Most answers were correct. |
| Size 60, overlap 10 | 17 | Tiny fragments (13 to 16 characters). Several answers were "I don't know" or cut off. |
| Size 120, overlap 0 | 8 | Correct for the first question. Sentences were cut mid-way, so some answers stopped early. |
| Full stops, overlap 0 | 9 | Each chunk is one sentence. "Who created LangChain?" failed because the sentence with the answer doesn't name LangChain. |

Saved logs: `chunk_experiments/chunk60_overlap10.log`, `chunk_experiments/chunk120_overlap0.log`, `chunk_experiments/fullstop_overlap0.log`.

## Notes from the experiments

- **Chunk size is a trade-off.** Small chunks are precise but lose context. Large chunks keep context but can include unrelated text.
- **Overlap protects sentences at the cut.** Without it, a sentence can be split across two chunks, and neither one holds the full thought.
- **A chunk must make sense on its own.** A sentence like "It was created by Harrison Chase" is useless without its subject. The name of the thing needs to be in the same chunk.
- **Splitting on full stops can cut too much.** Numbered lists (`1.`, `2.`) and headings become separate tiny chunks, and some chunks hold several unrelated sections.

## Splitters in `src/text_splitters.py`

| Splitter | What it does | When to use |
|---|---|---|
| `RecursiveCharacterTextSplitter` | Tries separators in order (`\n\n`, `\n`, space, then characters) to keep chunks under `chunk_size`. | Default choice for plain text. |
| `CharacterTextSplitter` | Splits on one separator only. | Simple, predictable splits. |
| `TokenTextSplitter` | Counts tokens, not characters. | When you need to match a model's token limit. |
| `MarkdownHeaderTextSplitter` | Splits on `#`, `##`, `###` headers and stores each header in the chunk's metadata. | Markdown docs, where sections should stay together. |
| `RecursiveCharacterTextSplitter.from_language(Language.PYTHON)` | Splits code at function and class boundaries. | Source code. |
| `split_documents` on a PDF | Splits loaded documents (from `PyPDFLoader`) and keeps their metadata. | PDFs and other loaded files. |

**Functions in the file**
- `recursive_splitter()`: splits the sample text with `chunk_size=500`, `chunk_overlap=50`, and prints the chunk sizes.
- `chunk_size_comparison()`: runs sizes 200, 500 and 1000, each with 20% overlap, and compares the chunk counts.
- `overlap_importance()`: shows how overlap repeats text at the boundary between two chunks.
- `markdown_splitter()`: splits on headers and prints each chunk's header metadata.
- `code_splitter()`: splits Python code at function boundaries.
- `document_splitter()`: loads a PDF and splits it. It reads `./docs/langchain_demo.pdf`, which must exist.

**Loading files first**
- `src/document_loaders.py` loads a text file with `TextLoader`. Its output is what a splitter takes as input.

**Key ideas**
- **Chunk size** sets the maximum length. Small chunks are precise but lose context. Large chunks keep context but add noise.
- **Overlap** repeats some text between neighbouring chunks, so a sentence cut at the boundary still appears whole in one chunk.
- **Separators** decide where cuts are allowed. The recursive splitter prefers paragraph breaks, then lines, then spaces.
- **Structure-aware splitting** (markdown headers, code language) keeps logical sections together. That usually beats fixed character counts for structured content.
- **Metadata** (such as the header a chunk sits under) can be stored with each chunk and used later for filtering or context.

## Open questions (text splitters)

- Keep list items and headings together with their text, so chunks make sense on their own?

---

# Topic 3: Embeddings

## What an embedding is

- **Embedding** = turning text into a list of numbers (a vector). Texts with similar meanings get vectors that point in similar directions.
- **Cosine similarity** = a score for how similar two vectors are. 1.0 means the same meaning, and values near 0 mean unrelated.

## Functions in `src/embeddings_deep.py`

- `basic_embeddings()`: embeds one question with `embed_query`, then prints the vector size, the first 5 values, and the vector's norm.
- `batch_embeddings()`: embeds several texts at once with `embed_documents`.
- `similarity_search()`: embeds documents and a query, scores each document with cosine similarity, and prints them ranked from most to least similar.
- `embedding_caching()`: wraps the model in `CacheBackedEmbeddings` so repeated texts are read from a store instead of re-embedded.

## Methods to know

- `embed_query(text)`: for one search query. Returns one vector.
- `embed_documents([texts])`: for many documents. Returns a list of vectors.
- The two can differ in some models, which is why both exist. Use `embed_documents` for the chunks you store and `embed_query` for the question.

## Direct embedding call with OpenAI

- `src/raw_emb.py`: a single embedding call with OpenAI, `text-embedding-3-small`. It needs OpenAI billing, which is why we use the local model for the pipeline.
- Anthropic has no embeddings API, so Claude can't produce embeddings. Use OpenAI, Voyage AI, or a local model.

## Embedding caching, in short

- Caching saves each vector the first time, keyed by the text and a `namespace`. The next call with the same text reads the saved vector instead of calling the model.
- Use it when the same texts are embedded often, when the API costs money, or when you re-index only changed chunks.
- The text must match exactly, and `namespace` should change when you change the model, so old vectors aren't reused.
- `TemporaryDirectory` in the file deletes the cache after the demo. A real project should use a permanent folder.

## Notes

- `np.linalg.norm` gives a vector's length. Sentence-transformer vectors are not always unit length, so cosine similarity divides by the norms.
- Cosine similarity compares direction, not size. Two texts with the same meaning score near 1.0 even if their vectors have different lengths.
- Typos in queries hurt retrieval. "LngChain" was not matched well, because the embedding of a misspelled name is different.
- The `ollama` import at the top of `embeddings_deep.py` is a bug: it shadows the embeddings object. The working code uses `embeddings_model`.

## HNSW (how vector search finds matches fast)

- **HNSW** = Hierarchical Navigable Small World. It's an index that finds the closest vectors without comparing the question against every stored vector.
- **Analogy:** local streets connect nearby points, and highways connect distant ones. HNSW links each vector to nearby neighbours, and some vectors sit on a top layer with long links.
- **How a search works:**
  1. Start at a vector on the top layer.
  2. Hop to the neighbour closest to the question.
  3. When no neighbour is closer, drop down a layer and keep going.
  4. Stop at the bottom layer, where the closest vectors are.
- **Example:** with 1,000,000 chunks, exact search checks all of them. HNSW might check a few hundred by following the links, and usually returns the same answer.
- **Trade-off:** it's approximate, so it can occasionally miss the very closest vector. More links and a bigger search budget improve accuracy but slow it down.
- **Where it's used:** Chroma uses HNSW by default, so the searches in our RAG code already use it.

---

# Topic 4: Hybrid search

## Why hybrid search

- **Keyword search (BM25)** matches exact words. It finds codes like "SKU-7742X" or "E_CONN_REFUSED" that embeddings can blur.
- **Vector search** matches meaning. It finds "How do I authenticate?" even when the text says "authentication process".
- **Hybrid search** runs both and combines the results, so exact codes and meaning both count.

## The files

- `src/hybrid-search/prod_hybrid_search.py`: a test script. It builds a vector retriever and a BM25 retriever over six sample documents, runs five test queries, and prints the results from each method and from the hybrid.
- `src/hybrid-search/final_production.py`: the cleaner version. It wraps everything in a `HybridRetriever` class with a `search` method and an `add_documents` method.

## How `hybrid_retrieve` combines the results (Reciprocal Rank Fusion)

The two methods give scores on different scales, so the scores can't be added directly. The function uses each document's **rank position** instead.

1. For each retriever, run the query and get a ranked list.
2. Give each document points based on its rank: `weight × 1 / (rank + rrf_k)`. With `rrf_k = 60`, rank 0 gets about 0.0167 × weight, and lower ranks get less.
3. Identify a document by its `page_content`. If it appears in both lists, its points add up.
4. Sort by total points and return the top `k`.

**Example** (both weights 0.5):

| Document | BM25 rank | Vector rank | Total |
|---|---|---|---|
| A (router SKU) | 0 → 0.0083 | 1 → 0.0082 | 0.0165 |
| B (auth text) | — | 0 → 0.0083 | 0.0083 |

A ranks first because both methods found it, even though it's second in one list.

## Key points

- **Weights** decide how much each method counts. `0.5` and `0.5` treat them equally.
- **`rrf_k`** stops the top spot from dominating. A larger value makes the ranks count more evenly.
- **Documents are matched by text.** Two documents with identical text are treated as one.
- **Two `k` values exist.** The retrievers' `k` sets how many each method returns. The function's `k` sets how many final results come back. They're separate.

## Bugs found and fixed

- **`prod_hybrid_search.py`, line 62:** `search_kwargs={"k", 3}` uses a set instead of a dict. It should be `search_kwargs={"k": 3}`. With the set, `k` isn't passed to the vector retriever.
- **`prod_hybrid_search.py`, line 2:** the install comment lists `langchain-openai`, but the file uses HuggingFace embeddings, and `rank_bm25` is needed for `BM25Retriever`.
- **Adjacent string literals:** two lines like `"Product SKU-7742X ... supports "` and `"gigabit speeds ..."` are joined into one string. The space at the end of the first line is what keeps the words apart.

## Notes from `final_production.py`

- **`HybridRetriever.__init__`** builds the embeddings, the Chroma store, the vector retriever, and the BM25 retriever. `bm25_weight` sets the BM25 share, and the vector weight is `1 - bm25_weight`.
- **`add_documents`** adds to Chroma, then rebuilds BM25 from the stored text. BM25 can't add documents incrementally, so it's rebuilt each time.
- **`add_documents` drops metadata.** It rebuilds BM25 with `Document(page_content=doc)`, so the `type` metadata is lost for those documents.
- **Default `k` differs.** `hybrid_retrieve` defaults to `k=2`, while `HybridRetriever` defaults to `k=4`, and the usage line passes `k=4`.
- **Typo in a comment:** "Create BM35 retriever" should say BM25.
- **Collection names differ.** The test script uses `hybrid-test`, and the production class uses `hybrid_search`. Keep them separate if both run against the same database.

## Open questions (hybrid search)

- Should `add_documents` keep metadata when it rebuilds BM25?
- What weights work best for codes versus meaning questions? The test queries could be used to compare them.

---

# Topic 5: Cost optimization (`src/cost_optimization.py`)

## Why it matters

LLM calls are billed per token. Long prompts and long answers cost more, so a production app needs to limit and track usage.

## Token budgeting

- **`TokenBudget`** tracks usage and checks each request against a limit.
  - `estimate_tokens(text)` approximates tokens as `words × 1.3`. This is a rough estimate, not the real count. The docstring mentions `tiktoken`, which gives exact counts for OpenAI models.
  - `check_budget(text)` returns `(within_budget, tokens)`.
  - `record_usage(input, output)` adds to running totals.
  - `get_stats()` returns totals, total tokens, and the average per request.
- **`BudgetLLM`** wraps a Claude model (`claude-haiku-5-5`) with a `TokenBudget`.
  - `invoke(query)` checks the query, calls the model, then records the usage.
  - It raises `ValueError` when the query is over budget, so the call never reaches the API.
- **`@traceable(name="budgeted_invoke")`** sends each call to LangSmith so it can be traced.

## Bugs found and fixed

- **`__inti__` instead of `__init__`** (line 25): Python never called the constructor, so `TokenBudget(max_tokens_per_request=...)` failed with `TypeError`. Now fixed.

## Open problems

- **Missing comma in the demo list** (line 91): `"What is AI?" "Explain " + ...` is joined into one string, so only one query runs and the "within budget" case never runs.
- **Typos:** "Quer exceeds" (line 68) should be "Query exceeds", and "Rouh token estimation" (line 30) should be "Rough".
- **Only the input is checked before the call.** The output is counted after the response, so a long answer can't be stopped.
- **Unused imports:** `hashlib`, `json`, `Optional`, `Callable`, `lru_cache`, `ChatOpenAI`, `ChatPromptTemplate`.
- **Empty "Model Routing" section** (lines 18–20): a header with no code under it.

## Open questions (cost)

- Should the budget check the output as well as the input, and stop the response early?
- Would `tiktoken` (or Anthropic's token counting) give a better estimate than `words × 1.3`?

---

# Topic 6: LangSmith setup and observability (`src/langsmith_setup.py`)

## What LangSmith does

LangSmith records each run of a chain or model call: the inputs, outputs, timing, and errors. You open the LangSmith dashboard to see the traces, which helps when a production answer looks wrong.

## How it's enabled

- `os.environ["LANGSMITH_TRACING"] = "true"` turns tracing on. It must be set before the calls run.
- The API key is read from `.env` by `load_dotenv()`.
- **`@traceable(name=...)`** marks a function so its run appears in LangSmith under that name.

## The demos in the file

- **`demo_basic_tracing()`** (`@traceable(name="basic_chaining")`): runs a prompt, Claude, and parser chain on "machine learning".
- **`demo_named_runs()`** (`tags=["production", "summarization"]`): tags the run so it's easy to filter in the dashboard.
- **`demo_trace_with_metadata(user_id, request_type)`** (`tags=["metadata", "filtering"]`): tags the run. The comment says metadata is captured automatically, but the `user_id` and `request_type` arguments are not passed on to LangSmith. Only the tags are recorded.

## Notes

- Keep tracing on in development and staging, and check the cost before enabling it everywhere in production.
- Tags let you filter runs, such as "production" versus "testing".
- Set `LANGSMITH_PROJECT` to group runs by project. The last line of the file has this commented out.

## Issues in the file

- **Typo in the comment** (line 17): "Enbale tracing" should be "Enable tracing".
- **Unused imports:** `RunTree` (line 12) and `ChatOpenAI` (line 7). `os` is used, for the tracing setting.
- **Metadata isn't passed through.** The `user_id` and `request_type` arguments aren't attached to the trace, so the "filtering" tag doesn't filter by user.

## Open questions (LangSmith)

- Should `user_id` and `request_type` be added as run metadata so they can be filtered in the dashboard?
- Should `LANGSMITH_PROJECT` be set in the code instead of commented out?

---

# Topic 7: Advanced retrieval (`src/advanced_rag.py`)

Basic RAG retrieves whole chunks and passes them on. Advanced retrieval changes what gets searched and what gets returned, so the answer step gets better context.

## Parent and child chunking (Parent Document Retriever)

**The idea:** a small chunk matches a question precisely, but it often lacks the context needed to answer. A large chunk has the context, but it's a worse match for search. So keep both sizes:

- **Child chunks** (200 characters, 20 overlap) are small. They're embedded and searched.
- **Parent chunks** (800 characters, 100 overlap) are large. They're what the answer step gets.

Each child knows which parent it came from. A search matches a child, and the retriever returns its parent.

**How the demo works (`demo_parent_document_retriever()`):**
1. Builds a long document about AI agents (LangChain, LangGraph, CrewAI).
2. Creates two splitters, one for parents and one for children.
3. Chroma stores the child chunks and their embeddings. `InMemoryStore` stores the parent text, in memory only, so it's lost when the script ends.
4. `ParentDocumentRetriever` connects the two stores and splitters.
5. `add_documents` splits the document and stores both sizes.
6. For "What is LangGraph used for ?":
   - `vectorstore.similarity_search(query, k=1)` returns the **child**, which is the match.
   - `retriever.invoke(query)` returns the **parent**, which has the full context.

**Why it helps:** search is precise, and the answer still has enough context.

**Trade-off:** you store two sets of chunks, and you need a docstore that keeps the parents. Chunk sizes need tuning: children that are too small match too loosely, and parents that are too large dilute the prompt.

## Contextual compression

**The idea:** a retrieved chunk often has a few useful sentences and some irrelevant ones. Contextual compression shrinks each chunk down to the parts that answer the question.

**How it works:**
1. Retrieve chunks as usual.
2. An LLM reads each chunk with the question and extracts only the relevant sentences.
3. The trimmed text goes to the answer step.

**Example:** question "What is LangGraph used for?", chunk "LangChain is a framework... LangGraph is a library for building stateful, multi-actor applications. LangSmith provides observability..." After compression: "LangGraph is a library for building stateful, multi-actor applications."

**In the code (imported, not wired up yet):**
```python
ContextualCompressionRetriever(
    base_compressor=LLMChainExtractor.from_llm(llm),
    base_retriever=vectorstore.as_retriever(),
)
```
- `base_retriever` does the normal search.
- `LLMChainExtractor` is the compressor that asks the LLM to extract relevant parts.
- `ContextualCompressionRetriever` wraps both, so one `invoke` returns compressed results.

**Trade-off:**
- Benefit: shorter, more focused prompts, which cost less and can improve answers.
- Cost: one extra LLM call per retrieved chunk, so more latency and money.
- Risk: if the compressor drops a sentence that matters, the answer is wrong, and nothing in the output shows what was removed.

**Rule of thumb:** short chunks rarely need compression. Long, noisy chunks can benefit from it.

## Other techniques in the file (imported, not wired up yet)

- **Multi-query** (`MultiQueryRetriever`): an LLM rewrites your question into several phrasings (3 by default). Each phrasing is searched, and the results are merged and deduplicated.
  - Example: "How do I authenticate?" might become "What are the login steps?", "How does user sign-in work?", and "What authentication methods are supported?". A chunk that says "Use OAuth2 for secure API access" may match one of these even when the original question missed it.
  - It uses only the **question**, not the context. The retrieved documents don't exist yet when the phrasings are written, so the rephrasing step has nothing else to work from. Contextual compression is different: it runs after retrieval and does use the retrieved chunks.
  - The rephrasings come from an LLM, so two runs on the same question can produce different queries.
- **Ensemble / hybrid** (`EnsembleRetriever`, `BM25Retriever`): combines keyword and vector search, as in Topic 4.
- **Test data in the file:** `INFO_BURIED` (two long company documents, for a "needle in a haystack" test) and `TECH_DOCS` (eight short tech documents with metadata for filtered search). Neither is used yet.

## Open questions (advanced retrieval)

- What child and parent sizes work best for the AI agents document?
- Should compression run on the demo query, and does it drop anything important?
- Which technique should be wired up next: multi-query, compression, or metadata filtering with `TECH_DOCS`?

# Topic 8: Production vector database (`src/supabase/`)

## What we built

- `src/supabase/production_example.py`: a `RAGService` class that stores vectors in Supabase Postgres with the `pgvector` extension, using `langchain_postgres.PGVector`.
- `src/supabase/supabase_connection.py`: a smaller script that only checks the connection (add a test document, search it, delete it).
- Both read the connection string from `.env` (`SUPABASE_DATABASE_URL`) using `load_dotenv()`.

## Why a database instead of Chroma in a file

- Chroma here writes to a temp folder. The vectors vanish when the script ends, and other machines can't see them.
- Supabase is hosted Postgres. The vectors persist, several services can share them, and you can run normal SQL next to vector search (filters, joins, backups).
- `pgvector` is an extension that adds a vector column type and similarity operators to Postgres.

## How the connection string works

- Format: `postgresql://<user>:<password>@<host>:<port>/<database>`
- Supabase's direct host (`db.<project-ref>.supabase.co`) may not resolve from some networks. We hit this as a DNS error.
- The **Session pooler** host (`aws-<n>-<region>.pooler.supabase.com:5432`) worked for us. Its username must be `postgres.<project-ref>`, not `postgres`. A wrong username gives `password authentication failed`, even when the password is right.
- Special characters in the password must be URL-encoded (`@` becomes `%40`), or the URL parser splits it wrongly.
- Never print the full URL in logs or chat. It contains the password.

## Config in one place

- `Config` is a `@dataclass` holding the database URL, collection name, model names, `k`, and similarity threshold.
- Values come from `.env` and defaults, so you change behaviour without editing code.
- Real-world note: production systems read these from the environment or a secrets manager, and often validate them at startup (fail fast with a clear message, instead of failing on the first query).

## Lazy initialisation

- `vectorstore` and `chain` are `@property` getters that build the object on first use.
- Benefit: importing the module or creating `RAGService()` does not connect to the database or call any API.
- We saw this in practice: the Google key error only appeared when the first search or add ran.

## Embeddings must match the table

- The vector size is fixed when the table/collection is created. `all-MiniLM-L6-v2` gives 384 dimensions. Gemini and OpenAI models give other sizes.
- If you switch the embedding model, the old vectors are useless for the new model, and the column size may not fit. In practice you create a new collection (or re-embed everything).
- Rule: **one embedding model per collection**. Record which model a collection was built with.

## Search returns distances, not similarity

- `similarity_search_with_score` returns a distance. Lower is closer, as in Topic 3.
- `min_similarity` in `Config` only makes sense if you convert the score first. Check the direction before filtering on it.

## How production teams do this

- **Migrations:** the table and extension are created with versioned migration scripts (Alembic, Supabase migrations, or SQL files in git), not with code that runs on every start.
- **Index:** for large tables, add an HNSW index on the vector column (see Topic 3). Without it, search is an exact scan over every row.
- **Connection pooling:** the app reuses a small pool of connections. The Session pooler and Transaction pooler exist for this. Opening a new connection per request is slow and exhausts Postgres.
- **Secrets:** the connection string lives in the host's secret store (cloud secrets, CI variables), never in git. `.env` is only for local development, and must be in `.gitignore`.
- **Least privilege:** the app uses a role that can only read/write its own tables, not the `postgres` superuser.
- **Ingestion is separate from querying:** documents are loaded and embedded in a batch job, and the web app only reads. This keeps query latency predictable.
- **Monitoring:** log latency, number of results, and empty-result rate. Tools like LangSmith (Topic 6) trace the chain.
- **Backups and re-indexing:** Supabase backs up the database, but if the embedding model changes, you must plan a re-embed of all documents.

## Bugs and mistakes we hit

- `.env` had the variable name repeated in its value (`SUPABASE_DATABASE_URL=SUPABASE_DATABASE_URL=...`). The URL parser then failed with `Could not parse SQLAlchemy URL`.
- A missing `@` between password and host gave `invalid literal for int()` (the parser read the host as the port).
- Wrong username (`postgres` instead of `postgres.<project-ref>`) gave `password authentication failed`.
- `production_example.py` used `GoogleGenerativeAIEmbeddings` with no key set, so it failed with `API key required`. The fix is a key in `.env`, or switching to the local HuggingFace model.

## Open questions (production database)

- Should `production_example.py` use the local `all-MiniLM-L6-v2` model, so it runs without an API key?
- Do we create the `pgvector` HNSW index in the script, or in a separate migration?
- Which pooler mode (Session or Transaction) should the production app use?
- How should `supabase_connection.py` be changed so it also works with the local embedding model?

# Topic 9: Semantic caching (`src/cost_optimization.py`)

## What it is

- A cache stores LLM answers so repeated questions don't cost another API call.
- **Exact cache:** matches only the same text (after lowercase and strip). "What is Python?" and "what is python?" match, but "What do you mean by Python?" does not.
- **Semantic cache:** matches on meaning. The question is turned into an embedding (Topic 3), and the cached question with the closest embedding is returned if the score is high enough.

## How `SemanticCache` works

1. **Exact match first.** The normalized text is hashed. A hit here costs no embedding call.
2. **Semantic match.** The new question is embedded and compared with every cached question using cosine similarity.
3. **Threshold.** The best match is returned only if its score is **≥ 0.9**. Otherwise the LLM is called, and the new question and answer are stored with their embedding.
4. Each cached entry keeps its embedding, so stored questions are not re-embedded on every lookup.

## Cosine similarity, in simple terms

- Each embedding is a list of numbers that points in a direction. Similar meanings point in similar directions.
- Cosine similarity measures the angle between two vectors: `1.0` means the same direction, `0.0` means unrelated.
- The code is in `_cosine()`. The dot product is divided by the product of the two vector lengths.

## Scores we measured (`all-MiniLM-L6-v2`, against "What is Python?")

| Query | Score | Result at 0.9 |
|---|---|---|
| What is python? | 1.000 | hit (exact after normalizing) |
| What do you mean by Python? | 0.922 | hit |
| Explain Python to me | 0.822 | miss |
| What is JavaScript? | 0.316 | miss |
| How do I cook pasta? | 0.076 | miss |

- Lesson: wording that is different but means the same ("Explain Python to me") can fall under 0.9. Lowering the threshold catches more, but risks wrong answers.
- Lesson: unrelated questions score far below 0.5, so they are never confused with each other.

## Trade-offs

- **Benefit:** fewer LLM calls, lower cost, faster answers for repeated or paraphrased questions.
- **Risk:** a wrong hit returns an answer to a different question. Questions with similar wording but different intent ("Python 2 vs Python 3" and "What is Python?") can score above 0.9.
- **Threshold choice:** pick it by testing real pairs from your own traffic, not by guessing. Too high means few hits. Too low means wrong answers.
- **Cost of a lookup:** every cache miss needs one embedding call (here local and free). On a large cache, comparing against every entry gets slow. A vector index (HNSW, Topic 3) or a database like pgvector (Topic 8) fixes this.

## Limits of the current version

- The cache is in memory only. It is lost when the script stops.
- The lookup compares against every entry (a linear scan), which is fine for a demo, not for millions of entries.
- The model used for embedding is local, so no API key is needed for the cache.

## How production teams do it

- **Store it in a database** (pgvector, Redis with vector search) so the cache survives restarts and is shared between servers.
- **Set a TTL** (time to live). Answers about prices or news go stale; cached entries expire after a set time.
- **Scope the cache** by user, tenant, model, and system prompt. A cached answer must not leak to someone with different permissions or a different prompt.
- **Measure the hit rate and the wrong-hit rate** on real traffic. A hit rate alone hides wrong answers.
- **Tune the threshold** on a labelled set of question pairs ("same" or "different") before going live.
- **Keep the exact cache as the first layer.** It is free and catches most repeats before any embedding call.

## Open questions (semantic cache)

- Should the threshold be lower (around 0.85) to catch "Explain Python to me"?
- Should the cache be stored in Supabase (Topic 8) so it survives restarts?
- How do we detect a wrong hit automatically, rather than by reading the output?

# Topic 10: Monitoring with LangSmith (why traces go missing)

## What monitoring gives you

- Every LLM call, retrieval, and chain step is recorded as a **run** with its inputs, outputs, latency, and token counts.
- A **trace** is the tree of runs for one request. It shows where time and money went.
- Monitoring answers questions the code can't: which step was slow, which prompt got the wrong answer, how often the cache hit.

## How tracing is turned on

- `.env` needs three values: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`, and `LANGSMITH_PROJECT=...`.
- `load_dotenv()` loads them when the script starts. `@traceable` decorators and LangChain calls then send runs automatically.
- `langsmith_setup.py` also sets `os.environ["LANGSMITH_TRACING"] = "true"` in code. This only helps if the module is imported before the calls run.
- **Project name matters.** Runs go to the project named in `LANGSMITH_PROJECT`. If the dashboard is open on a different project, the runs look missing.

## Why runs can look missing (what we hit)

1. **Wrong project selected in the dashboard.** Our runs went to `multi-agent-research`. Check the project name first.
2. **Background sending.** The LangSmith client sends runs in a background thread. If a script exits right after the last call, some runs may not be uploaded yet. Adding a short wait, or flushing the client before exit, avoids this. We did not confirm this was the cause; re-running the script fixed it.
3. **Decorators only trace what they wrap.** `@traceable` on `invoke` records that method as one run. The LLM call inside shows up as a child run only if it goes through LangChain.
4. **Name filters can mislead.** When we filtered by run name in the API, the results did not match what we expected. Fetch recent runs for the project and group them by name to see what is really there.

## How to check if traces arrived (without the dashboard)

```python
from langsmith import Client
c = Client()
runs = list(c.list_runs(project_name="multi-agent-research", limit=100))
```

- `limit` must be 100 or less. Larger values return `400 Limit exceeds maximum allowed value of 100`.
- `list_runs` is deprecated in newer LangSmith versions. Use `client.runs.query()` in new code (the warning gives the migration link).
- Print the start time and name of each run. Count them by name to see if the expected names (for example `cached_invoke`) appear.
- Never print the API key. Check that it is set by its length or first few characters only.

## A real bug seen in the traces

- The Rust answer in the cache demo printed as a list with a `thinking` block and a `text` block, not a plain string.
- Cause: with reasoning turned on, `response.content` returns a list of content blocks. Our code (`BudgetLLM.invoke`, `CachedLLM.invoke`) returns that list as the answer, and the semantic cache stores the list too.
- Fix: read the text blocks (for example `"".join(b["text"] for b in content if b.get("type") == "text")`), or use the response's `.text` property if the installed version has it.
- Lesson: traces show what the model really returned. Check the output field in a trace before trusting the code's return value.

## What to monitor in production

- **Latency per step:** retrieval, reranking, LLM call. Find the slowest one.
- **Tokens and cost per request:** tie this to the `TokenBudget` from Topic 5.
- **Cache hit rate and wrong-hit rate** (Topic 9). Hit rate alone hides wrong answers.
- **Errors and empty results:** a retrieval that returns nothing is often the real cause of a bad answer.
- **Feedback:** record a thumbs up/down or a label for each answer, so quality can be measured over time, not only checked by hand.
- **Tags and metadata:** tag runs with the user tier, the feature, or the model version, so you can filter the dashboard. Do not put personal data in metadata.
- **Alerts:** notify when error rate, latency, or cost crosses a limit.

## Open questions (monitoring)

- Should `langsmith_setup.py` flush the client before it exits, so no runs are lost?
- Should the content-block fix in `BudgetLLM` and `CachedLLM` come before we trust the cost numbers?
- Which runs should carry tags, and which metadata is safe to store?

# Topic 11: Configuration and API models (`app/config.py`, `app/models.py`)

## Why these two files matter

- `config.py` decides what the app runs with: API keys, model names, tracing, rate limits, cache TTL, retries.
- `models.py` decides what the API accepts and returns: the request shape, the response shape, and error shapes.
- Together they are the contract between the outside world and the code. Bad config fails at startup. Bad requests fail at the door.

## `config.py`: settings from the environment (pydantic-settings)

- `Settings` is a class whose fields are read from environment variables. `anthropic_api_key: str` has no default, so the app refuses to start without it. That is the point: fail early, with a clear error.
- Each field has a type, and pydantic converts the string from `.env` into it. `cache_ttl_seconds: int = 300` turns `"300"` into the number 300. A value like `"abc"` fails at startup.
- Defaults (`primary_model`, `rate_limit`, `max_retries`) apply when the variable is not set.
- `get_settings()` is wrapped in `@lru_cache`, so the settings are built once and reused. Without the cache, every call would re-read `.env`.
- `is_production` is a property, so the rest of the code asks `settings.is_production` instead of comparing strings everywhere.
- `load_dotenv()` puts `.env` values into `os.environ`. This is needed because LangChain and the LangSmith SDK read `os.environ` directly, not the `Settings` object.

### Name mapping: a real trap for tracing

- pydantic-settings maps a field to an environment variable with the same name, uppercased. `langchain_project` reads `LANGCHAIN_PROJECT`.
- Our `.env` uses `LANGSMITH_PROJECT`. So `Settings.langchain_project` is **not** filled from `.env`. It falls back to the default `"production-api"`.
- The LangSmith SDK reads `LANGSMITH_PROJECT` itself, which is why our traces went to `multi-agent-research`. Two places now disagree about the project name.
- Lesson: use one name per setting, and make the code read the same name the SDK reads. Either rename the field to `langsmith_project` or set `LANGCHAIN_PROJECT` in `.env`.
- `langchain_tracing_v2` and `langchain_api_key` have the same problem. `.env` uses `LANGSMITH_TRACING` and `LANGSMITH_API_KEY`.

### Secrets

- `langchain_api_key: str = ""` has an empty default. A missing key passes silently and tracing just fails later. For secrets, prefer a required field, so the error shows at startup.
- Never print `Settings` objects in logs. Pydantic's `repr` includes every value, including keys.

### Other points

- `model_config = {"env_file": ".env", "extra": "ignore"}`: reads `.env` directly, and ignores variables that have no matching field. Useful, because `.env` holds keys for other tools too.
- `rate_limit: str = "20/minute"` is a string, not a number. A rate-limit library parses it later. Validate its format if a typo would be dangerous.
- `cache_ttl_seconds` ties to the semantic cache (Topic 9): entries older than this should expire.

## `models.py`: request and response shapes (Pydantic models)

- `ChatRequest` validates the input before any model call:
  - `message` must be 1 to 10,000 characters. An empty message or a huge one is rejected with a clear error, which protects cost (Topic 5).
  - `thread_id` defaults to `"default"`, so one conversation thread can be tracked over several requests.
- `ChatResponse` is the answer the client gets back. It includes `model_used`, `cached`, `processing_time_ms`, and `security_notes`. These fields let the client, and monitoring (Topic 10), see how each answer was produced.
- `default_factory` for `timestamp` and `security_notes` creates a fresh value for each object. A plain default list like `= []` would be shared between objects, a classic bug.
- `MetricsResponse` returns totals as numbers, but `error_rate` and `cache_hit_rate` as strings like `"12.5%"`. Keep the type consistent, so clients can do math on it.
- `ErrorResponse` gives every error the same shape: `error`, `detail`, `request_id`. A `request_id` lets you find the matching trace in LangSmith.

## Mistakes in these files

- `HeathResponse` is misspelled. It should be `HealthResponse`. Renaming it later breaks any import that uses the old name.
- The docstrings have typos: "retuned" in `ChatResponse`. Minor, but it shows up in generated API docs.
- `version: str = "1.1.0"` is hard-coded in the model. It is better read from one place (for example the package version), so it cannot drift.
- `Settings` and the models are not imported by anything in `app/` yet. They are ready to use, but nothing enforces them until the routes import them.

## Production practice

- Keep secrets out of code and out of git. Load them from the host's secret store, and keep `.env` for local development only (listed in `.gitignore`).
- Validate config at startup, not on the first request. Import `get_settings()` in the app's startup hook so a bad value stops the deploy.
- Use separate settings per environment (`development`, `staging`, `production`), and keep the defaults safe. For example, `langchain_tracing_v2` could default to off outside production.
- Version the API models. When a response field changes, add a new version rather than breaking existing clients.
- Validate every external input with a model, including thread IDs and any filter values, not only the message text.

## Open questions (config and models)

- Should `langchain_project` be renamed to `langsmith_project`, so it matches `.env`?
- Should `langchain_api_key` be required, so a missing key fails at startup?
- Which errors should return `ErrorResponse`, and should every route use it?
- Should `HeathResponse` be renamed to `HealthResponse` now, before any route imports it?

# Topic 12: Final app (`app/`)

## The big picture

The app is an API. Another program sends a question to `POST /chat`, and gets an answer back as JSON. Before the answer goes out, it passes through checks, a cache, an AI agent, and a metrics recorder.

We built and debugged it from the bottom layer up. Each layer depends on the ones below it:

```
main.py      ← the front door: routes, wiring, and the chat flow      (top)
agent.py     ← asks Claude, with retries and a backup model
cache.py     ← remembers recent answers
security.py  ← removes personal data and blocks attacks
monitoring.py← logs and counts what happens
models.py    ← the shapes of requests and responses
config.py    ← settings read from .env                                (bottom)
```

Keep this order in mind when something breaks. Start at the bottom and check each layer, because a problem in a lower layer shows up as an error in a higher one.

## Layer 1: `config.py` (the settings)

**What it does.** It reads values from `.env`, such as the API key, model names, the cache lifetime, and the rate limit, and checks their types. The rest of the app asks this file for values instead of reading `.env` directly.

**How it works.**
- `Settings` is a class. Each field is a setting: `anthropic_api_key: str` must be a string, `cache_ttl_seconds: int` must be a whole number.
- Fields with defaults (`primary_model`, `rate_limit`) are used when `.env` doesn't set them.
- A field with no default (`anthropic_api_key`) makes the app refuse to start if it's missing. This is intentional: fail early, with a clear error.
- `get_settings()` is cached with `@lru_cache`, so `.env` is read once and the same object is reused.
- `load_dotenv()` copies `.env` into the process environment. LangChain and LangSmith read the environment directly, so they need this too.

**What we learned.**
- **Name mismatch broke tracing.** The field `langchain_project` reads an environment variable called `LANGCHAIN_PROJECT`. Our `.env` used `LANGSMITH_PROJECT`, so the setting silently fell back to `"production-api"`. The LangSmith SDK reads `LANGSMITH_PROJECT` directly, so the two disagreed. Rule: one name per setting, and the code must read the name the library reads.
- **Empty defaults hide problems.** `langchain_api_key: str = ""` lets the app start without a key. Required secrets should have no default.
- **Never print a `Settings` object in logs.** Its text form includes every value, including the key.

## Layer 2: `models.py` (the shapes of data)

**What it does.** It defines what a valid request and a valid response look like, using Pydantic models. FastAPI uses them to check input automatically and to produce the JSON output.

**The main models.**
- `ChatRequest`: `message` (1 to 10,000 characters) and `thread_id` (defaults to `"default"`). A bad request gets a 422 error before any of our code runs.
- `ChatResponse`: the answer, the thread ID, which model answered (`model_used`), whether it came from the cache, the processing time, security notes, and a timestamp.
- `HealthResponse`, `MetricsResponse`, `ErrorResponse`: the shapes for the health check, the metrics, and errors.

**What we learned.**
- **Typos break imports.** The class was named `HeathResponse`, but `main.py` imported `HealthResponse`. The app failed on startup with an `ImportError`. Fix: match the spelling everywhere, and check with a quick import (`import app.main`) after every rename.
- **Mutable defaults are shared.** Writing `security_notes: list = []` would share one list between every response. `Field(default_factory=list)` gives each object its own list.
- **Keep types consistent.** `error_rate` is a string like `"12.5%"`, which is fine for display, but clients can't do math on it. Decide once what a field is.

## Layer 3: `monitoring.py` (logs and metrics)

**What it does.** It writes each log line as JSON, and it counts requests, errors, latency, tokens, and cache hits. `MetricsCollector.summary` gives the totals, and `RequestTimer` measures how long a request took.

**How it works.**
- `JSONFormatter` turns a log record into a JSON object. Extra data passed with `extra={"extra_data": {...}}` is merged into that object.
- `get_logger()` creates the logger once, so log lines aren't duplicated.
- `RequestTimer` is a context manager, meaning `with RequestTimer() as timer:` starts a clock on entry and stops it on exit.

**What we learned.**
- **A typo in the formatter broke every log line.** It called `json.dups` instead of `json.dumps`. Python's logging library catches formatter errors and prints them as "Logging error" tracebacks, so the app kept running while logs silently failed. Lesson: when logs look broken, look for "Logging error" in the output, not only for crashes.
- **Metrics are in memory.** They reset when the app restarts. In production, export them to a system like Prometheus.

## Layer 4: `security.py` (input and output checks)

**What it does.** Three jobs.
1. **Block attacks on the input.** `InputSanitizer` looks for phrases like "ignore all previous instructions." A match rejects the request with a 400 error, and the model is never called.
2. **Clean and mask personal data.** `PIIDetector` replaces emails, phone numbers, SSNs, and card numbers with markers like `[EMAIL REDACTED]`. It runs on the input (before the model sees it) and on the output (before the user sees it).
3. **Check the output.** `OutputValidator` runs the same masking on the answer and blocks some harmful phrases.

**How it works.** Each check is a regular expression, a pattern that matches text shapes. `SecurityPipeline.check_input` returns `(allowed, cleaned_text, notes)`, and `check_output` returns `(text, warnings)`.

**What we learned.**
- **Phone patterns were too narrow.** The first pattern only matched 10 digits with dashes or dots. Numbers with spaces, parentheses, or a `+1` country code got through. We widened it, and the boundary markers `(?<!\w)` and `(?!\w)` stop it from matching inside longer numbers.
- **Some matches are false positives.** A 10-digit order ID looks exactly like a phone number, and the pattern can't tell them apart without context. Known trade-off.
- **Test the detector directly.** Calling `PIIDetector().detect("...")` on sample text is faster than hitting the API, and it showed us the misses immediately.
- **The output check crashed on a list.** Claude's answer sometimes arrived as a list of blocks, and the regex only accepts strings. See the agent section for the fix.

## Layer 5: `cache.py` (remembering answers)

**What it does.** Stores answers for a short time (`cache_ttl_seconds`, 300 seconds by default). If the same question comes in again, the saved answer is returned without calling Claude.

**How it works.**
- The key is a SHA-256 hash of the question, after lowercasing and trimming spaces. "What is Python?" and "what is python?" share a key.
- Each entry stores the answer and a timestamp. On a read, if the entry is older than the TTL, it's deleted and counted as a miss.
- `stats` reports hits, misses, and the hit rate.

**What we learned.**
- **The cache stores what it's given, including mistakes.** If both models fail, the agent returns an apology, and the cache saves it for 5 minutes. Every user asking that question gets the apology until it expires. Fix idea: don't cache error responses.
- **Exact matching only.** This cache doesn't understand meaning. The semantic cache from Topic 9 does.
- **In-memory means per-process.** Two server copies would each have their own cache. Redis solves this in production.

## Layer 6: `agent.py` (asking Claude, with a flowchart)

**What it does.** Sends the question to Claude. If the main model (Haiku) fails, it tries the backup (Sonnet). If both fail, it returns a polite apology.

**How it works.** It's a LangGraph state machine (see Topic 12 explanation in the conversation, summarized here):
- **State** is a set of notes: the messages, the error, the retry count, and which model answered.
- **Nodes** are boxes: `process` (main model), `fallback` (backup model), `error` (apology).
- **Edges** are arrows: after `process`, success goes to the end, a failure goes to `fallback` if retries are left, and otherwise to `error`.
- `invoke()` builds the starting state, runs the flowchart, and returns the last message as the answer.

**What we learned.**
- **Claude's answer is not always a string.** With reasoning turned on, `response.content` can be a list of blocks: a `thinking` block (private reasoning) and a `text` block (the answer). Passing the list downstream crashed the PII check with `TypeError: expected string or bytes-like object, got 'list'`. The fix is `_content_to_text()`, which keeps only the text blocks.
- **Test the helper with fake input first.** A plain string, a list with a thinking block, and a list with two text blocks cover the real cases, and they run without spending money.
- **Each call starts fresh.** The state is wiped after every `invoke()`, so the agent has no memory of earlier questions. The `thread_id` is logged but not used. Remembering across calls needs a LangGraph checkpointer.
- **The `try` in `main.py` catches only surprises.** The graph already handles model errors, so the `except` in the route handles unexpected failures only.

## Layer 7 (top): `main.py` (the front door)

**What it does.** Creates the FastAPI app, starts the shared components, and defines the routes. The main route is `POST /chat`.

**The parts, in order.**
1. **Startup and shutdown (`lifespan`).** Runs once at start: it creates the security pipeline, cache, metrics, and agent. Everything after `yield` runs at shutdown and logs the final totals. Every request then shares these objects.
2. **The rate limiter (`slowapi`).** Allows 20 requests per minute per client IP by default. Going over returns a 429 error, handled by a custom exception handler.
3. **The `/chat` route.** Runs these steps in order:
   - Security check on the input. Blocked requests get a 400 error.
   - Cache lookup. A hit returns immediately.
   - Agent call, inside a `try`. An unexpected failure returns a 500 error.
   - Output check (masking). Warnings go into `security_notes`.
   - Cache save.
   - Metrics and a log line.
   - Return a `ChatResponse`.
4. **`/health` and `/metrics` and `/cache/stats`.** Simple read-only routes for monitoring.

**How we tested it.** `fastapi.testclient.TestClient` runs the app in the same process, with startup and shutdown, and sends requests without starting a server. Useful checks:
- A blocked message should return 400 and never reach Claude.
- An empty message should return 422.
- A real message should return 200, and the same message again should come from the cache.

**What we learned.**
- **`response_class` is not `response_model`.** The route used `response_class=ChatResponse`, which tells FastAPI to treat the model as a response type. Every request returned 500 with `TypeError: BaseModel.__init__() takes 1 positional argument but 2 were given`. The fix is `response_model=ChatResponse`.
- **Read the real exception.** The client hid it behind a 500 response. Setting `raise_server_exceptions` to True (or leaving it on) showed the full traceback.
- **Startup errors show up before any request.** `import app.main` finds missing names and bad imports immediately.

## Open issues (as of this writing)

- `@app.get("/heath")` is misspelled. It should be `/health`, which is the path Docker and Kubernetes usually check.
- `chat` is `async def`, but `agent.invoke` waits on Claude without yielding. This blocks the whole server while one question is answered. Fix: `await asyncio.to_thread(agent.invoke, cleaned_message)`, or make `chat` a normal `def`.
- The agent's apology is cached (see Layer 5).
- `thread_id` doesn't keep conversation history (see Layer 6).
- `BudgetLLM.invoke` and `CachedLLM.invoke` in `src/cost_optimization.py` still return `response.content` directly, so they can return a list. The same `_content_to_text()` helper would fix them.
- The phone pattern can mask 10-digit order IDs.

## How to debug this app next time (a checklist)

1. Run `uv run python -c "import app.main"`. If it fails, the problem is an import or a typo.
2. Look for `Logging error` in the output. That means a log formatter is broken.
3. Test each layer directly, bottom to top: settings, then models, then `PIIDetector().detect(...)`, then `agent.invoke(...)`.
4. Use `TestClient(app)` with `raise_server_exceptions=True` to see the real traceback for a failing route.
5. Check the output of `agent.invoke` for a list before it reaches the PII check.

# Topic 13: Docker and Docker Compose (`Dockerfile`, `docker-compose.yml`)

## Why Docker at all

- The app runs on your laptop with a specific Python, specific packages, and a `.env` file. Another machine may have none of that.
- Docker packs the app and everything it needs into one box called an **image**. A running copy of an image is a **container**.
- The same image runs the same way on your laptop, on a test server, and in production. That is the point.
- Mental model: an image is a recipe with the ingredients baked in. A container is a dish made from it. You can make many dishes from one recipe.

## Key words

- **Image**: a frozen, read-only snapshot of a file system with the app and its dependencies inside.
- **Container**: a running instance of an image, isolated from the host machine.
- **Layer**: each instruction in a Dockerfile creates a layer. Docker caches layers, so an unchanged early layer is reused on the next build.
- **Build context**: the files Docker is allowed to see during `docker build`. Only files named in `COPY` end up in the image, but the whole folder is still sent to the builder.
- **Port mapping**: `8000:8000` means "port 8000 on my laptop goes to port 8000 inside the container". Without it, you can't reach the app from outside.
- **Service** (Compose): one container in a multi-container setup. Our file has one service, `agent-api`.

## `Dockerfile`: the recipe, line by line

1. `FROM python:3.12-slim`: start from an official Python image. "slim" is a smaller version with fewer tools.
2. `WORKDIR /app`: every later command runs inside `/app`.
3. `RUN useradd --create-home appuser && chown appuser:appuser /app`: create a normal user and give it the folder. Running as a non-root user limits damage if the app is hacked.
4. `RUN pip install uv`: install `uv`, the package manager the project uses. It reads `uv.lock`, so the same versions are installed every time.
5. `COPY pyproject.toml` and `COPY uv.lock*`: copy only the dependency files first.
6. `USER appuser`: from here on, commands run as the normal user, so the virtual environment belongs to that user.
7. `RUN uv sync --frozen --no-dev`: install the exact locked packages, without development tools. `--frozen` fails if the lock file is out of date, which keeps builds reproducible.
8. `COPY app/ app/`: copy the application code last. This is the trick for fast rebuilds (see below).
9. `EXPOSE 8000`: documentation for humans. It does not open the port by itself; the compose file does that.
10. `HEALTHCHECK`: Docker runs this command every 30 seconds. If it fails 3 times, the container is marked unhealthy. The check calls `/health`.
11. `CMD`: the command that starts the container. It runs uvicorn on `app.main:app`, listening on `0.0.0.0` so connections from outside the container are accepted.

### Why the order of the lines matters

- Docker rebuilds from the first changed line down. Dependencies change rarely, but code changes often.
- By copying `pyproject.toml` and `uv.lock` first and installing packages before copying `app/`, a code change only re-runs the last `COPY`. The slow `uv sync` step is reused from cache.
- Rule: put the things that change least at the top, and the things that change most at the bottom.

### Why `USER appuser` comes after installing `uv`

- Installing system tools needs root. Installing app packages does not, and doing it as the normal user means the `.venv` folder belongs to that user.

## `docker-compose.yml`: running the container with settings

- `build: .` builds the image from the Dockerfile in this folder.
- `ports: '8000:8000'` exposes the app to your browser or other programs on your machine.
- `env_file: .env` loads the `.env` values into the container. Secrets stay out of the image, which is what you want, because an image can be shared.
- `environment:` sets two values directly: `APP_ENV=production` and `LOG_LEVEL=INFO`. These override the file. Note that `APP_ENV=production` means the container behaves as production.
- `healthcheck:` tells Docker how to check the container. Compose's version runs `curl`.
- `restart: unless-stopped`: if the container crashes, Docker starts it again, unless you stopped it yourself.

### The commands you use

```
docker compose up --build     # build the image and start the container
docker compose logs -f        # watch the logs
docker compose ps             # show status and health
docker compose down           # stop and remove the container
```

- Test it after starting: open `http://localhost:8000/docs`, or call `/health`.

## Issues we found by reading the files

These come from reading the files. We could not build the image yet because the Docker daemon was not running on this machine.

1. **Python version mismatch.** `pyproject.toml` says `requires-python = ">=3.14"`, but the Dockerfile uses `python:3.12-slim`. `uv sync` will either fail or try to fetch a newer Python. Fix: use a Python 3.14 base image, or match the version in `pyproject.toml`.
2. **`curl` is missing in the slim image.** The compose healthcheck runs `curl -f http://localhost:8000/health`, but `python:3.12-slim` has no `curl`. The check will always fail. The Dockerfile's own health check uses Python's `urllib` for this reason, and the comment says so. Fix: remove the compose `healthcheck` block so the Dockerfile's check is used, or install `curl`.
3. **Two health checks disagree.** The compose file overrides the Dockerfile one. Keep only one.
4. **No `.dockerignore`.** Without it, Docker sends the whole folder, including `.venv`, `.git`, `.pytest_cache`, and `.env`, to the builder. That makes builds slow. The `.env` file is not copied into the image by the Dockerfile (good), but a `.dockerignore` makes that guarantee explicit. Add one that lists `.venv`, `.git`, `.env`, `__pycache__`, `tests`, and `learnings.md`.
5. **`.env` is not in `.gitignore`.** The `.gitignore` covers Python files and `.venv` but not `.env`. A commit could publish your API keys. Add `.env` to `.gitignore` before any commit.
6. **The `/health` route was misspelled earlier.** It is now `/health` in `app/main.py`, which matches the Dockerfile. Keep the two in sync.
7. **Tests are not run in the image.** `tests/` is not copied, which is correct for production. Run the tests on your machine, or in a separate build stage.

## Production practice (what to keep in mind)

- **Never bake secrets into the image.** Pass them at runtime (`env_file` in development, a secret manager or the platform's secret store in production).
- **Pin versions.** `python:3.12-slim` moves over time. Pin a specific tag (for example `python:3.14-slim-bookworm`) so builds don't change under you.
- **Run as non-root.** Already done with `appuser`.
- **Keep images small.** A `.dockerignore`, `slim` base images, and `--no-dev` all help.
- **One process per container.** Uvicorn runs the app; scaling means running more containers, not more processes inside one.
- **Health checks should be cheap and honest.** `/health` should report on the components that matter (agent, cache, security), which `main.py` already does.
- **Log to stdout.** Docker collects anything the app prints, so the JSON logs from `monitoring.py` show up in `docker compose logs`.

## Open questions (Docker)

- Which Python version should the image use: 3.14 to match `pyproject.toml`, or should `pyproject.toml` be lowered?
- Should the compose healthcheck be removed in favour of the Dockerfile one?
- Where will the production secrets live: a platform secret store, or an env file on the server?
- Should `.env` go into `.gitignore` now, before the first commit?

# Topic 14: Long context vs RAG (`src/long_context_vs_rag.py`)

## The question this answers

- Newer models accept very large prompts, over a million tokens. So: do we still need RAG (retrieving a few relevant chunks), or can we paste all the documents into the prompt?
- Short answer: it's not either/or. It depends on cost, speed, the size of the documents, how many queries you run, and whether you need exact sources.

## The two approaches

- **Long context ("stuff everything"):** send the whole document set with every question. Simple, nothing to index, and the model can see everything at once.
- **RAG:** split documents into chunks, embed them (Topic 3), store them (Topics 8 and 9), and send only the top few chunks (for example 4 chunks of about 500 tokens) with each question.
- **Hybrid:** use RAG to find the right document, then load that full document into the prompt for a detailed answer. The demo in the file does this.

## Cost: what the numbers show

The `calculate_costs()` function compares one query against 100,000 tokens of docs. Its output (run once, no API calls):

| | Input tokens | Cost per query |
|---|---|---|
| Long context | 100,100 | $0.25525 |
| RAG (4 chunks × 500) | 2,100 | $0.01025 |

- RAG is about **25x cheaper per query**.
- At 10,000 queries a day: long context $2,552.50/day, RAG $102.50/day. The monthly difference is $73,500.00.
- Why it matters: the input bill grows with every token you send, every time. The retrieval step is cheap compared with paying for 100,000 tokens on every question.

### How to read the cost formula

- Cost = (input tokens × price per input token) + (output tokens × price per output token).
- Prices are per million tokens. For example, $2.50 per 1M input tokens means 100,000 tokens cost $0.25.
- Output tokens are priced higher than input, so a long answer costs more than a long question.

### Caveats in the file

- **The prices are GPT-4o prices, not Claude's.** The script calls Claude Haiku in other functions, so the dollar figures are a model of the trade-off, not a real bill. To get real numbers, use the current price list for the model you call and put those values in.
- **Cost is not the only factor.** The comparison ignores retrieval costs: embedding the documents, storing vectors, and running the search.
- **Long context also loses accuracy in the middle.** Models often pay less attention to material buried in the middle of a very long prompt. RAG keeps the prompt short, so the relevant part is easier to find.

## Latency

- `compare_latency()` times one short prompt against one long prompt. A longer prompt takes longer to process, so the response starts later.
- The file's own note: at 100K+ tokens the difference is much bigger than in its small demo.
- The timing in the script comes from one call each, so it's noisy. For real numbers, run each case several times and take the median.
- The "large context" in this demo is about 2,500 characters of text, not 2,500 tokens. The comment is approximate.

## When to use each (the file's decision framework)

**Long context fits when:**
- the corpus is small (under about 50K tokens)
- query volume is low (under about 100 a day)
- you need to read the whole document (summaries, contract review, one-off analysis)
- documents change often, so re-indexing is a burden
- simplicity matters more than cost

**RAG fits when:**
- the corpus is large (over about 100K tokens)
- query volume is high (thousands a day)
- users ask about specific facts, not the whole document
- cost and latency matter
- you need citations, meaning which document and chunk an answer came from
- documents are mostly stable

**Hybrid fits when:**
- RAG can find the right document, but the answer needs the full text of that document

## The hybrid demo, step by step

1. Build a small vector store from three HR policy documents (remote work, expenses, PTO). The documents are whole, not chunked.
2. Ask: "What's the policy on working from home and what equipment do I get?"
3. Retrieve the single most relevant document (`k=1`).
4. Pass that full document to the model, with the question, in a system prompt.
5. Delete the test collection at the end.

## Things to notice in the code

- **The demo documents are whole, so "load the full document" is trivial.** In a real system, chunks are small, and you need a way to go from a chunk back to its parent document. Topic 7 covers this with the Parent Document Retriever.
- **The embedding model name differs from earlier code.** This file uses `gemini-embedding-2`, while `cost_optimization.py` and `production_example.py` use `gemini-embedding-2-preview`. Check which name your key supports.
- **`effort="medium"` may be the wrong argument name.** Earlier we used `reasoning_effort` for `ChatAnthropic`. If this file errors, that's the first thing to check.
- **Unused imports:** `os`, `ChatOpenAI`, `OpenAIEmbeddings`, and `tiktoken`. `tiktoken` is OpenAI's tokenizer, so it doesn't count Claude tokens correctly, even though the script imports it.
- **Curly braces in documents break the prompt template.** The document text is placed inside a `{document}` template. A policy with `{` or `}` in it would confuse the template. Escape the text, or pass it as a separate variable.
- **The "stuffing" function is computed, not run.** `calculate_costs()` only does arithmetic. The live comparison is `compare_latency()`, which calls the model.

## Rules of thumb

- Count the tokens before choosing. A 20-page policy is about 10K tokens, and stuffing it is cheap. A year of support tickets is millions, and stuffing is not an option.
- Compare the cost of input over a full month, not one query. Small per-query differences become large at volume.
- Measure accuracy on real questions, not just cost. A cheaper approach that gives wrong answers costs more in the end.
- Check the price list for the model you actually call. Don't reuse numbers from another provider.

## Open questions

- At what query volume does RAG's setup cost (embedding, storage, maintenance) pay for itself against long context?
- Does the answer quality drop with long context on our own documents? We should test it with real questions.
- Should the hybrid demo use chunks with a parent lookup instead of whole documents?
- What are the current Claude prices, so the cost model uses real numbers?

# Topic 15: Contextual retrieval (`src/contextual_retrieval.py`)

## The problem it solves

- When a document is split into chunks, each chunk loses its surroundings.
- A chunk that says "The company plans to expand into renewable energy in 2026" doesn't name the company. Search for "ACME's expansion plans" may not match it, because "ACME" isn't in the chunk.
- Splitting is necessary for retrieval, but it cuts the links between a chunk and the document it came from.

## The idea

- Before embedding each chunk, ask an LLM to write a short context prefix (1 to 2 sentences). It names the document, the company, and anything the chunk depends on from earlier in the text.
- Put the prefix in front of the chunk, then embed and store the combined text.
- The model sees the whole document while writing each prefix. The search index only sees the short, self-contained result.
- Anthropic's published research reports about 67% fewer retrieval failures with this technique, combined with BM25 keyword search. Treat that as their result, not ours; we measured much smaller differences on a tiny example (see below).

## The code, step by step

1. **`demonstrate_context_loss()`**: prints three chunks from an annual report with the company name removed, and explains why a search for "ACME's revenue" might miss them.
2. **`add_contextual_prefix(chunk, full_document, document_title, llm)`**: sends the full document and one chunk to the model, with a system prompt asking for a short prefix only. It returns the text of the response.
3. **`demonstrate_contextual_retrieval()`**: calls step 2 for each chunk and joins the prefix and chunk with a space.
4. **`compare_retrieval()`**: builds two Chroma stores, one with plain chunks and one with contextual chunks. It runs three queries against both and compares the best match's distance.
5. **`create_contextual_chunks()`**: the production version. It splits each document with `RecursiveCharacterTextSplitter`, then adds a prefix to each chunk. Each output document keeps the original metadata and stores the prefix and the original chunk in its metadata.
6. **`demo_production_pipeline()`**: runs step 5 on a press-release sample, stores the result in Chroma, and runs a query.

## The prompt design

- The system prompt says: write 1 to 2 sentences, include the document title and key entities, output only the prefix. The output limit matters. A long prefix adds tokens to every chunk and dilutes the embedding.
- The human prompt includes the title, the full document, and the chunk, in that order. Putting the full document before the chunk lets the model read the whole context first.

## Results from our run

- We ran the script after fixing two bugs (see the notes below).
- Three queries on the ACME example, comparing the best match's distance with Chroma's default metric (lower is closer):
  - "What is ACME's revenue?": contextual chunk 13.2% closer
  - "What does ACME Corporation manufacture?": 27.7% closer
  - "What are ACME's expansion plans?": 10.3% closer
- This is three queries on one small document. It shows the direction of the effect. It is not evidence for the 67% figure.
- Contextual chunks come out about 20 to 30% longer (the file's own estimate). Each prefix adds tokens to storage and to any reranker or prompt that reads the chunk.

## Cost and latency

- **One LLM call per chunk, at indexing time.** A document with 100 chunks means 100 calls. The file estimates about $0.01 to $0.05 per document. Real cost depends on document length, because the full document is sent with every chunk.
- **Long documents cost the most.** Each call includes the whole document. A 100-page report with 200 chunks sends the whole report 200 times. Prompt caching (sending the same long prefix once and reusing it) reduces this, and Anthropic offers it for this reason.
- **Query time is unchanged.** Retrieval is still one embedding and one search. The cost is paid once, when the documents are indexed.

## Bugs we found and fixed

- **Typo in the vector store call.** Line 229 had `embeddingd=`. Chroma rejected it with `TypeError: Chroma.__init__() got an unexpected keyword argument 'embeddingd'`. Fixed to `embedding=`.
- **Wrong argument for the model.** The script passed `effort="medium"`. That name is not a `ChatAnthropic` setting, so it went to the API unchanged, and the model rejected it with `This model does not support the effort parameter`. The right name is `reasoning_effort`, the same one `agent.py` uses.
- **Old model name.** The production demo used `claude-haiku-4-5`. Changed to `claude-haiku-5-5` to match the rest of the project.

## Bugs still open

- **`create_contextual_chunks` returns too early.** The `return` is indented inside the loop over documents, so only the first document is processed. The demo has one document, so the bug is hidden.
- **`ChatOpenAI` is used in a type hint but never imported.** Python 3.14 evaluates annotations lazily, so it runs. On older Python it fails at import.
- **`long_context_vs_rag.py` has the same `effort=` bug** (line 28), so it fails the same way.
- **Typos:** "Unkown Document" should be "Unknown Document", and "retireves" should be "retrieves" in one comment.

## Connection to the other topics

- **Topic 2 (splitters):** the chunks come from `RecursiveCharacterTextSplitter`. Contextual retrieval depends on the splitter's chunk size: small chunks lose more context, so they benefit most.
- **Topic 4 (hybrid search):** the file ends by saying to combine this with BM25. Prefixes also help keyword search, because the company name now appears in the indexed text.
- **Topic 7 (parent/child):** a different way to recover context. Parent/child returns a bigger parent chunk at query time. Contextual retrieval adds the context to the chunk at index time.
- **Topic 14 (long context vs RAG):** the prefix is a cheap way to give a chunk some of the document's context, without sending the whole document at query time.

## Rules of thumb

- Use it when chunks use pronouns or short references ("the company", "it", "the plan"), or when many documents look alike.
- Keep prefixes short. One or two sentences is enough. Longer prefixes cost more and can drown out the chunk's own meaning.
- Measure retrieval on real questions before and after. Compare which chunk ranks first, not only the distance.
- Batch the indexing step offline, and cache the prefixes so re-indexing doesn't pay for them again.

## Open questions

- How much does the gain hold up on our own documents, with real questions?
- Does BM25 plus contextual prefixes beat either one alone?
- Should prefixes be cached in the database (Topic 8), keyed by a hash of the chunk, so re-indexing is cheap?
- What is the right chunk size once prefixes are added?

# Topic 16: Late chunking (`src/late_chunking.py`)

## The problem it solves

- Early chunking means: split the text first, then embed each chunk on its own.
- A chunk loses the text that came before it. In a biography, the sentence "He co-founded Apple Computer in 1976" is on its own, so "He" has no name to attach to. The chunk's embedding is about "founding a company," not about Steve Jobs.
- A query like "What company did Steve Jobs found?" may not match that chunk, because the name isn't in it.
- Contextual retrieval (Topic 15) fixes this by writing a prefix for the chunk with an LLM. Late chunking fixes it differently: the embedding model reads the whole document first, and the chunk's vector is built from that full reading.

## The idea, in plain words

- **Early chunking:** split text → embed each piece separately → store the pieces.
- **Late chunking:** embed the whole document → each token gets a vector that already reflects the whole document → split by position → average the token vectors inside each chunk's span → store those averages.
- The word "late" means the split happens after the embedding, not before.
- Result: the vector for "He co-founded Apple" has absorbed the knowledge that "He" is Steve Jobs, because the model saw the sentence about Steve Jobs while it computed that token's vector.

## What the file contains

1. **`demonstrate_early_chunking_problem()`**: splits a short Steve Jobs biography with `RecursiveCharacterTextSplitter` (200 characters, no overlap). It prints, for each chunk, whether the name appears and how many "he" words it has. Chunks with only "he" are the problem case.
2. **`visualize_chunking_approaches()`**: two diagrams, early and late. Text-only, no API call.
3. **`simulate_late_chunking()`**: embeds two chunks, and a query, with OpenAI's `text-embedding-3-small`. It compares the query's similarity with the plain chunk against the same chunk with a hand-written line of context in front. Then it prints the percentage change.
4. **`show_implementation_options()`**: four options, with pros and cons: Jina's native support, contextual retrieval, parent/child retrieval, and overlap with headers.
5. **`print_comparison()`**: a table rating each approach on context quality and cost, and a list of accuracy gains.

## Important: the simulation is not late chunking

- The file says it is a simulation. Read it that way.
- The "late" version adds a context line that was typed in by hand: `"[Context: This is about Steve Jobs, founder of Apple]"`. The code knows the answer and gives it to the embedding. That shows the effect of adding the right context, not the effect of the method.
- A real late chunking pipeline builds the context from the model itself. Nothing is typed in.
- So the percentage printed by `simulate_late_chunking()` is not evidence that late chunking works.

## What we ran

- `uv run src/late_chunking.py` ran the text parts, then failed at the first embedding call with `openai.RateLimitError: 429 - You have no credits remaining`.
- This is the same OpenAI billing problem we saw earlier with `raw_emb.py` and `supabase_connection.py`. The code is not the cause.
- We did not get the similarity numbers. Re-run after switching the embedding model to a local one, or after adding OpenAI credits.

## How real late chunking works (the method)

1. **Use a long-context embedding model.** It must accept the whole document (thousands of tokens) in one pass, and it must return one vector per token, not only one vector for the whole text. Jina's embedding models are one family built for this.
2. **Tokenize the full document** and keep track of where each chunk starts and ends, in token positions. Chunk boundaries are usually picked from text (sentences, paragraphs), then converted to token positions.
3. **Run one forward pass** over the full document. You get a vector for every token, and each token's vector has seen the whole document.
4. **Pool per chunk.** For each chunk, average the token vectors that fall inside its span. This is one vector per chunk.
5. **Store the pooled vector** for each chunk, with the chunk text. At query time, the query is embedded normally and compared to these vectors.

- Cost: one long forward pass per document, not one per chunk. Indexing is cheaper than contextual retrieval, which calls an LLM for every chunk.
- Limit: a model's maximum input length caps how long a document can be processed in one pass. Long documents need to be split into large windows first.

## Options in the file, compared

| Approach | Where the context comes from | Extra cost | Needs a special model |
|---|---|---|---|
| Early chunking | none | none | no |
| Overlap and headers | repeated text and a title | none | no |
| Contextual retrieval (Topic 15) | an LLM writes a prefix per chunk | one LLM call per chunk | no |
| Late chunking | the embedding model, from the full document | one long pass per document | yes (token-level, long input) |
| Parent-child (Topic 7) | returns the bigger parent at query time | extra storage | no |

## Points to verify before use

- **The Jina example in the file may not match the real API.** The code passes `late_chunking=True` to `JinaEmbeddings`. We did not check this against the current library. Check the library's documentation before relying on it.
- **The accuracy figures are unsourced.** The file says late chunking gives "10-12%" and contextual retrieval "15-20%". The file gives no source or test for these, and our contextual run measured much smaller changes on a small example. Treat the table as a summary of claims, not measurements.
- **The diagram says "Each chunk vector KNOWS about the whole document".** That is a simplification. The vector is built from attention over the full document, so it carries signal from the whole text, but it does not store the text.

## Bugs and mistakes in the file

- `show_implementation_options()` Option 4 loops over `chunks` and sets `chunk.page_content`. That only works on `Document` objects, but the text above it uses plain strings. Copying it as written would fail.
- `simulate_late_chunking()` uses `np.dot` on the raw embedding lists. This is correct only if the vectors are already normalized. OpenAI's embeddings are normalized, so it works here, but it is fragile.
- The module-level `import os` is unused.
- `demonstrate_early_chunking_problem()` counts `" he "` with spaces on both sides. It misses "He" at the start of a chunk, which is exactly where the problem shows up. The count is wrong for the case it's trying to show.

## How this fits with the other topics

- **Topic 2 (splitters):** the chunks are still made with a splitter in early chunking. Late chunking uses the same boundaries but applies them after embedding.
- **Topic 3 (embeddings):** late chunking changes how a chunk's vector is computed. Cosine similarity and the vector store work the same.
- **Topic 15 (contextual retrieval):** the two solve the same problem. Contextual retrieval costs one LLM call per chunk and works with any embedding model. Late chunking costs one pass per document and needs a special model.
- **Topic 7 (parent/child):** returns more text at query time. Late chunking improves the vector at index time.

## Rules of thumb

- If the text uses many pronouns and short references, context matters more, and either contextual retrieval or late chunking is worth testing.
- If you can't change the embedding model, use contextual retrieval.
- Test on real questions before choosing. A demo with one hand-written context line proves nothing about the method.
- Check the maximum input length of any model before relying on whole-document embedding.

## Open questions

- Can we get a token-level, long-context embedding model that runs locally, to test late chunking on our own documents?
- How much does late chunking help compared with contextual retrieval on the same questions?
- Does the Jina `late_chunking` option exist in the version we have installed?
- Re-run `simulate_late_chunking()` with a local embedding model, once OpenAI credits or a local model are set up, and record the actual numbers here.

# Topic 17: Agentic RAG (`src/agentic_rag.py`)

## What "agentic" means here

- **Traditional RAG** is one pass: retrieve, then generate. If retrieval finds the wrong chunks, the answer is wrong, and nothing checks it.
- **Agentic RAG** adds decisions. After retrieving, the system grades the documents. If they're poor, it rewrites the question and retrieves again. If they're good, it generates. If nothing works, it says so.
- "Agent" here doesn't mean a free-thinking program. It means a fixed flowchart where some boxes are LLM calls, and arrows depend on what those calls return.
- The flowchart is built with LangGraph, the same tool as `agent.py` (Topic 12 in the final app section).

## The flowchart

```
START → RETRIEVE → GRADE → router ─┬─ good docs ───────────→ GENERATE → END
                     ▲             ├─ bad docs, retries left → REWRITE ┐
                     │             └─ bad docs, no retries    → FALLBACK → END
                     └──────────────── (loop back) ←───────────────────┘
```

- **RETRIEVE**: searches the vector store for the top 3 chunks (`k=3`).
- **GRADE**: asks the LLM to score each chunk from 0 to 1 for relevance to the question.
- **Router** (`should_retry_or_generate`): decides the next step from the average score and the retry count.
- **REWRITE**: asks the LLM to rephrase the question, then the flow goes back to RETRIEVE.
- **GENERATE**: writes the answer from the kept chunks, and asks the model to cite sources.
- **FALLBACK**: returns a fixed message saying no relevant information was found.

## The state: the shared notebook

`RAGState` is a `TypedDict` with these fields:

| Field | What it holds |
|---|---|
| `query` | the user's original question |
| `rewritten_query` | the rephrased question, empty until a rewrite happens |
| `documents` | the chunks currently being worked on |
| `generation` | the final answer or fallback message |
| `relevance_score` | the average grade from the last GRADE step |
| `retry_count` | how many rewrites have happened |
| `max_retries` | how many rewrites are allowed (2 in the demo) |

- Every node reads the state and returns only the fields it changes. LangGraph merges them.
- **Rule: a key must be declared in the state schema to survive.** This is the bug explained below.

## Each step, in order

1. **`retrieve_documents`:** uses `rewritten_query` if it's set, otherwise `query`. Gets the top 3 chunks from the vector store and prints their sources.
2. **`grade_documents`:** for each chunk, sends the grading prompt (the question and the chunk) to Claude Haiku. Asks for a single number. Keeps chunks scoring 0.5 or more. The returned score is the **average of all three**, including the ones that were thrown away.
3. **`should_retry_or_generate` (router):**
   - average ≥ 0.5 and at least one chunk → GENERATE
   - retries left (`retry_count < max_retries`) → REWRITE
   - out of retries but some chunks exist → GENERATE, with the weak chunks
   - out of retries and no chunks → FALLBACK
4. **`rewrite_query`:** asks the model for a more specific rephrasing of the **original** question, then adds one to `retry_count`.
5. **`generate_answer`:** formats the kept chunks with their source names, then asks the model to answer using only that context and to name its sources.
6. **`generate_fallback`:** returns a fixed text. It makes no model call.

## Cost per question

- Each retrieval attempt costs one grade call per chunk: 3 calls.
- With `max_retries=2`, the worst case is 3 retrievals, so up to 9 grade calls, plus up to 2 rewrite calls and 1 generate call: about 12 model calls for one question.
- The easy case (good docs on the first try) costs 4 calls: 3 grades and 1 generate.
- Grading is the expensive part. It grows with the number of chunks and retries. Grading cheaply (a small model, or a reranker) is a common change.

## What we ran

- The demo runs three queries: "How do I install LangGraph?", "What is StateGraph in LangGraph?", and "How do I make pizza?" (should fall back).
- **Query 1 worked.** Grades were 1.00, 1.00, and 0.50, the average was 0.83, all 3 chunks were kept, and the router chose GENERATE.
- **Query 2 crashed** during grading with `AttributeError: 'list' object has no attribute 'strip'`. The third query never ran.
- The run stopped. We have not seen the fallback path work.

## Bugs found

### 1. The vector store is dropped from the state (the most important one)

- `run_demo()` puts `_vectorstore` into the initial state. But `RAGState` doesn't declare that key.
- We tested this with a tiny graph and no model calls: the node does not see the key. LangGraph drops keys it doesn't know.
- So `retrieve_documents` never finds the store. It runs its fallback and calls `create_sample_vectorstore()` on every retrieval.
- Each call embeds the five sample documents again and adds them to a collection with the same name. That explains the duplicates in the retrieve output: `langgraph_install.md` appears twice, and `langgraph_docs.md` three times.
- Effects: duplicate results, extra embedding calls on every attempt, and the cost grows with every retry.
- Fix: declare `_vectorstore` in `RAGState`, or pass the store through a closure or a config object. Passing an object through the state is also a poor idea, because state is supposed to be data that can be saved.

### 2. Model output read as a string when it can be a list

- `grade_documents` (`result.content.strip()`) and `rewrite_query` (`result.content.strip()`) assume a string. With reasoning on, `.content` can be a list of blocks. That is the `AttributeError` we saw.
- `generate_answer` returns `result.content` directly. If that's a list, the answer is a list.
- Fix: use the same `_content_to_text()` helper as `agent.py` (Topic 12) everywhere the code reads `.content`.

### 3. The average grade includes the chunks that were thrown away

- The router uses the average of all graded chunks, not only the kept ones. A query with one perfect chunk and two bad ones can average below 0.5 and trigger a rewrite, even though a good chunk is available.
- The rule should be: decide on the kept chunks, or on the best score.

### 4. The rewrite loop grades against the original question

- Retrieval uses the rewritten query, but grading compares chunks with `state["query"]`, the original. The grader doesn't see the rephrased version.
- This may be the intent (judge relevance against what the user actually asked). It should be a deliberate choice, and it should be written down.

### 5. Smaller problems

- The docstring for `RAGState` says `Annotated[list, add]` merges lists. No `Annotated` field exists in the class, so the comment is wrong.
- `Chroma` is imported twice. `os`, `Annotated`, `add`, `OpenAIEmbeddings`, and `ChatOpenAI` are imported and unused.
- Typos: "docuemnts" (twice), "reties", "base" in the router docstring should be "based", and "Unkown" elsewhere.
- The fallback test ("How do I make pizza?") is not verified. The grader may score the weather or Python documents at 0.5 or more, which would generate an answer from unrelated text. We need to see the real scores before trusting that test.
- `grade_documents` defaults to 0.5 when the score can't be parsed, so a parse failure counts as relevant.

## Concepts worth remembering

- **Self-correction:** the system checks its own retrieval before answering, and changes the query when the check fails.
- **Bounded loops:** the retry counter is what stops the loop from running forever. Any cycle in a graph needs such a limit.
- **Graders are LLM calls too:** they cost money, can be wrong, and need their own tests.
- **The fallback is part of the design:** an honest "I don't know" beats a confident answer built from unrelated text.

## How this fits with the other topics

- **Topic 3 and 8:** the vector store and embeddings are the same as in ordinary RAG.
- **Topic 4 (hybrid search):** a grader can be added to any retriever, including hybrid search.
- **Topic 7 (advanced retrieval):** the multi-query retriever (Topic 7) does the rewriting step automatically. Here we wrote it ourselves.
- **Topic 12 (final app):** `agent.py` is also a LangGraph flowchart, with retries and a fallback model. This file applies the same pattern to retrieval.
- **Topic 14 (long context vs RAG):** the grader is a cheap way to decide whether a document is worth the cost of including it.

## Rules of thumb

- Declare every key the graph uses in the state schema. A key that isn't declared is dropped without an error.
- Put a hard limit on every loop.
- Read the grader's scores before trusting the router. Print them, and test the fallback with a question you know is unrelated.
- Grade the documents you keep, not the whole list.
- Use one helper for model output everywhere, so a list of blocks never reaches the rest of the code.

## Open questions

- After declaring `_vectorstore` (or passing the store another way), does the duplicate-result problem disappear?
- What do the grader scores look like for the pizza question? Does the fallback path run?
- Should the router use the best score, or the average of the kept chunks?
- Is grading against the original question the right design, or should the rewritten question be graded too?


---

# Topic 18: GraphRAG introduction (`src/graph_rag_intro.py`)

## What we were trying to learn

Ordinary RAG finds text that is *similar* to the question. Some questions need facts that are *connected*, not similar. This file shows the problem, builds a small knowledge graph by hand, walks it to get the answer, and then shows how an LLM can build the graph from text. It is a concept lesson. It does not implement full GraphRAG.

## The problem: multi-hop questions

A "hop" is one step from one fact to the next. Take this question:

> "Who works in the same department as the CEO's assistant?"

The answer needs a chain of facts:

1. Who is the CEO? → John Smith
2. Who is John Smith's assistant? → Sarah Johnson
3. What department is Sarah in? → Executive
4. Who else is in Executive? → Mike Brown, Lisa Chen

Each fact is in a different document. The question says "CEO's assistant", but the document that names Sarah says "John Smith's executive assistant". The words "CEO" and "Sarah" never appear together. Vector search compares the question's meaning with each chunk's meaning, so it can find chunks about "department" but has no way to follow the chain from the CEO to the assistant to the department.

**Simple example:** searching for "the friend of my friend's dog" by similarity finds pages about dogs and friends. Finding the answer needs you to follow the links one at a time.

## The solution: a knowledge graph

A knowledge graph stores facts as:

- **Nodes (entities):** things, such as people, companies, departments. Each can have attributes (role, floor).
- **Edges (relationships):** labelled arrows between nodes, such as `Sarah Johnson --[ASSISTANT_TO]--> John Smith`.

A graph can be walked. Start at a node and follow the arrows.

The file builds it with `networkx`:

```python
G = nx.DiGraph()                          # directed: arrows have a direction
G.add_node("John Smith", type="Person", role="CEO")
G.add_edge("Sarah Johnson", "John Smith", relation="ASSISTANT_TO")
```

The printed graph has 6 entities and 6 relationships.

## How the walk works

`traverse_graph_for_answer()` does four steps, one per hop:

| Step | What it looks for | Result in our run |
|------|-------------------|-------------------|
| 1 | a node whose `role` is `CEO` | John Smith |
| 2 | an edge `X --[ASSISTANT_TO]--> CEO` | Sarah Johnson |
| 3 | an edge `Sarah --[WORKS_IN]--> dept` | Executive Department |
| 4 | edges `X --[WORKS_IN]--> dept`, excluding Sarah | John Smith, Mike Brown, Lisa Chen |

The answer printed:

```text
The CEO's assistant is Sarah Johnson.
Sarah Johnson works in the Executive Department.
Others in the same department: John Smith, Mike Brown, Lisa Chen
```

**Point to notice:** step 4 includes John Smith. He is the CEO, and he also has a `WORKS_IN` edge to the department. The walk is correct, because the graph says he is there. If the question meant "other employees", we would have to exclude him too.

**Point to notice:** each step is a plain loop over edges. A real graph database (Neo4j) does the same thing with a query language (Cypher), and it scales better.

## Building the graph with an LLM

Writing the graph by hand does not scale. GraphRAG uses an LLM to read each document and return entities and relationships. `extract_entities_with_llm()` does this with a prompt that asks for a fixed output format:

```text
ENTITIES:
- [TYPE] Name: description

RELATIONSHIPS:
- Source --[RELATION]--> Target
```

We ran it on a sample press release (`claude-haiku-5-5`, `reasoning_effort="medium"`). It returned 10 entities and 13 relationships. Some were good:

- `Jennifer Lee --[REPORTS_TO]--> Marcus Chen`
- `DataTech Inc. --[LOCATED_IN]--> Boston`

Others are noisy. There are two entries for the same fact, such as `Acme Corporation --[APPOINTED]--> Jennifer Lee` and `Jennifer Lee --[HOLDS_ROLE]--> Chief Technology Officer`. Roles such as "Chief Executive Officer" are listed as separate entities. Relation names are not standardized: `HOLDS_ROLE`, `LEADS`, and `WORKED_FOR` are all free-text choices.

**Why this matters:** the output is text, not a graph. Turning it into a real graph means parsing the `--[RELATION]-->` lines, merging duplicate names ("Acme" vs "Acme Corporation"), and deciding which relation names to allow. The file does none of this.

## The two query modes

Microsoft's GraphRAG describes two ways to query:

- **Local search:** find the entities in the question, then walk their neighbours. Good for "who is connected to X?". This is what our walk does.
- **Global search:** use summaries of groups of related entities (communities). Good for "what are the main themes?", where no single chunk has the answer.

Community detection groups the graph into clusters, and an LLM writes a summary for each cluster. The architecture printout shows this indexing flow.

## Implementation options (from the file)

| Option | What it is | Trade-off |
|--------|------------|-----------|
| 1. Microsoft `graphrag` | full pipeline: index, then `graphrag query --method local` or `global` | full-featured; heavy and costly to index |
| 2. LangChain + Neo4j | `GraphCypherQAChain` turns a question into a Cypher query | full control; you run Neo4j |
| 3. LlamaIndex `KnowledgeGraphIndex` | builds triples from documents and queries them | easy; less powerful than full GraphRAG |
| 4. Hybrid vector + graph | vector search finds documents, then graph walk finds connections | best of both; most work to build |

**Point to notice:** option 4 is the one that fits the rest of this project. It starts from the retrieval we already have (Topics 1, 3, 4) and adds a graph step.

## Costs and when to use it

Indexing sends every document through an LLM, so it costs a lot up front. The file's own list:

- **Use it when:** documents describe relationships (org charts, research papers), questions need several hops, or you need themes across many documents.
- **Do not use it when:** questions are simple facts (plain RAG is cheaper), the corpus is small (under about 100 documents), the data changes often (re-indexing is expensive), or cost is tight.

This connects to Topic 14: long context and RAG were compared by cost per query. GraphRAG adds a one-time indexing cost that is spread over all queries, so it pays off only when the questions need the graph.

## Concepts used

- **Node and edge:** the two parts of a graph. A node is a thing, an edge is a labelled link between two things.
- **Directed graph:** each edge has a direction, so `A → B` is not the same as `B → A`. `DiGraph` in networkx.
- **Multi-hop:** an answer that needs more than one link.
- **Local vs global search:** asking about specific connections vs asking about the whole corpus.
- **Entity extraction:** using an LLM to turn text into nodes and edges.

## How this fits with the other topics

- **Topic 1 and 3 (basic RAG, embeddings):** vector search is the part that cannot follow links. It stays useful for finding where to start.
- **Topic 4 (hybrid search):** option 4 combines vector search with a graph walk, the same way hybrid search combines two rankings.
- **Topic 14 (long context vs RAG):** the same cost question applies. Indexing cost has to be justified by the queries it answers.
- **Topic 17 (agentic RAG):** an agent could decide when a question needs a graph walk instead of vector search.

## Rules of thumb

- Use plain RAG first. Reach for a graph only when the questions are about connections.
- Use a fixed set of relation names (for example `WORKS_IN`, `REPORTS_TO`) and reject anything else. Free-text relations make the graph hard to query.
- Merge duplicate entity names before you walk the graph.
- Test the walk with a question you can answer by hand, and check each step's output.
- Keep the graph in a real store (Neo4j, or a table) once it is built, so you do not pay to rebuild it.

## Bugs and gaps found in this run

- `extract_entities_with_llm(text)` ignores its `text` argument. It always uses the hardcoded `sample_text`. The call in `__main__` passes `""`, which hides the bug.
- `traverse_graph_for_answer()` hardcodes the query text and the CEO role, so it only works for this sample graph.
- The LLM output is printed and returned as text, not parsed into a graph.
- The file imports `os` and `ChatOpenAI` but does not use them.
- The docstring says "Lesson 6.5", which does not match the topic numbering here.
- `show_implementation_options()` puts code blocks inside a plain string, so the triple backticks print as-is.

## Open questions

- If the walk should accept any question, how do we get the entity names from the question (the step the file skips)? An LLM call, or a name match against the graph?
- Should the LLM output be parsed into a `networkx` graph, and then the walk run on it? That would connect sections 2 and 4 of this file.
- Would the hybrid option (4) answer the CEO question with fewer LLM calls than full GraphRAG?


---

# Topic 19: Multimodal RAG with ColPali (`src/multimodal_rag.py`)

## What we were trying to learn

Every RAG pipeline so far started by turning the PDF into text. This file explains why that step can destroy information. Tables, charts, and diagrams lose their meaning when they become plain text. The fix is to skip the text step: embed the page as an image, retrieve the image, and send the image to a vision model.

This is a concept lesson. Most of the code is printed text. The one real API call is a text-only demo, and the ColPali code is a string that is printed, not run.

## The problem: text extraction is lossy

The file uses a sales table as the example. Here is the table as it looks in the PDF:

```text
Region      Q1 Target   Q1 Actual   Variance
North       $2.5M       $2.8M       +12% ✓
South       $1.8M       $1.5M       -17% ✗
...
```

After a text extractor (PyPDF, pdfminer), it often becomes one line:

```text
Q1 2025 Sales by Region Region Q1 Target Q1 Actual Variance North $2.5M $2.8M +12% South ...
```

The file lists what was lost:

1. **Table structure:** rows and columns are jumbled.
2. **Visual marks:** the ✓ and ✗ can disappear.
3. **Alignment:** it is hard to tell which number belongs to which region.
4. **Context:** "South is underperforming" is obvious from the red X, but it is not written anywhere in the text.

**Simple example:** a bar chart's text extraction usually gives you the axis labels and nothing about the bar heights. The chart's meaning is in its shape, and text extraction does not keep shapes.

## The solution: embed the page as an image

The file contrasts two pipelines.

| Step | Text RAG | Vision RAG (ColPali) |
|------|----------|----------------------|
| 1 | extract text from the PDF | convert each page to an image |
| 2 | chunk the text | (no chunking) |
| 3 | embed each chunk | embed each page image |
| 4 | search the text vectors | search the image vectors |
| 5 | send **text** chunks to the LLM | send **page images** to a vision LLM |

**Point to notice:** the information is lost at step 1 in text RAG. In the vision pipeline, nothing is lost, because the page image is what gets stored and what gets sent to the LLM.

## What ColPali is (from the file)

ColPali is a model that embeds document page images. The file says:

- It is based on PaliGemma, a Google vision-language model.
- It creates one embedding per page image.
- A text query is embedded and matched against the page images. No text extraction is needed.

The name stands for "Contextual Late-interaction for PaliGemma". "Late interaction" means each query word is compared with parts of the page, not with one vector for the whole page. The file's code does not do this (see the bugs section).

## The demo: what actually ran

`demo_vision_llm_analysis()` is meant to show a vision model reading a page. It does not send an image. It sends a text description of the page to `gpt-4o`, with the question "Which region is underperforming and by how much?" The file's own comment says this.

Running the file produced:

- The extraction-problem section printed correctly.
- The ColPali explanation printed correctly.
- The demo failed with `openai.RateLimitError: 429 - You have no credits remaining`.

This is the same OpenAI billing problem as in Topics 8, 15, and 16. The run stopped before `show_colpali_implementation()` and `show_use_cases()` printed. So the vision answer is not in our notes. The demo does not test vision at all, so it would not have proven anything even with credits.

## The ColPali code (printed, not run)

`show_colpali_implementation()` prints a full pipeline as a string:

1. **Load the model:** `ColPali.from_pretrained("vidore/colpali-v1.2", ...)` on a GPU.
2. **PDF to images:** `pdf2image.convert_from_path(path, dpi=150)`, one image per page.
3. **Embed pages:** run each image through the model and take the mean over the tokens.
4. **Embed the query:** the same, for text.
5. **Search:** dot product of the query vector with each page vector, keep the top `k`.
6. **Answer:** send the top pages as base64 PNG images to `gpt-4o`.

Things that need checking before anyone copies this:

- **The mean-pooling step does not match ColPali's late-interaction design.** Mean pooling gives one vector per page, which is a plain similarity search. ColPali's scoring keeps one vector per image patch and per query token. I have not checked the current `colpali_engine` API, and it is not installed here, so the import paths in the string (`from colpali_engine import ColPali`) are unverified.
- **`np` is used but not imported** in the printed code.
- **`pdf2image` needs Poppler** installed on the system. The file does not mention this.
- **The printed pipeline has no batching, no storage, and no cache.** It re-embeds every page on every run. The checklist at the end says "store in vector DB", but the code does not.

## Costs (from the file, not checked)

The file gives these numbers:

| | Embedding per page | Query |
|---|---|---|
| Text RAG | about $0.0001 | about $0.01 (GPT-4o-mini) |
| Multimodal RAG | about $0.001 (ColPali + GPU) | about $0.10 (GPT-4o with images) |

The file calls this "about 10x more expensive". These numbers are not sourced. Treat them as estimates until we measure them with our own key and our own pages. Image tokens depend on the image size, so the query cost changes with `dpi`.

## Concepts used

- **Lossy operation:** a step that throws information away and cannot get it back.
- **Vision-language model (VLM):** a model that takes images and text as input. Examples named in the file: GPT-4o and Claude.
- **Late interaction:** matching a query against parts of a document, then combining the matches. Used by ColPali.
- **Base64 image:** an image encoded as text, so it can be sent inside a JSON request. Format: `data:image/png;base64,...`.
- **DPI:** the resolution used when a PDF page is turned into an image. Higher DPI keeps more detail and costs more.

## How this fits with the other topics

- **Topic 2 (text splitters) and Topic 3 (embeddings):** the text pipeline we built earlier is exactly the pipeline this file says can lose information.
- **Topic 8 (production Supabase):** the vector store would need to hold image vectors, which changes the table design.
- **Topic 14 (long context vs RAG):** sending page images to a model is another form of "put everything in the context", and it costs more per query.
- **Topic 18 (GraphRAG):** both topics are about information that text chunks cannot keep. One keeps the layout, the other keeps the links.

## Rules of thumb

- Check first whether text extraction is good enough. Plain text PDFs do not need this approach.
- Only use images when the content depends on layout, such as tables, charts, or diagrams.
- Store page embeddings once. Do not re-embed on every query.
- Check the cost with a real page and a real key before you design around it.
- Keep a text fallback for pages that have plain text.

## Bugs and gaps found in this run

- The demo never sends an image. It sends a text description, so it does not demonstrate vision.
- The run stopped on the OpenAI 429 (no credits), before the ColPali and use-case sections printed.
- The ColPali code is a string, so nothing in it has been run or type-checked.
- The mean-pooling embedding does not match the late-interaction design the file describes.
- `np` is missing from the printed code's imports.
- The cost figures are unsourced.
- The file imports `os` and `base64` at the top and does not use them. (`base64` is imported again inside the printed code.)

## Open questions

- Once OpenAI credits are added, does the vision demo answer "South, -17%" from the description alone? That would only show the text path works, not vision.
- To test vision for real, we need a rendered PNG of a real table. Which PDF should we use?
- Does `colpali_engine` on this machine (CPU only, no GPU) run at all? If not, do we use a hosted ColPali-style API instead?
- Should we use Claude's vision instead of GPT-4o, since the project already uses Anthropic models?
