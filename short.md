# RAG System: Short Read

A fast summary of every topic in `learnings.md`. Read it top to bottom once, then use `learnings.md` for the details.

---

## 1. The whole system in one picture

```
            OFFLINE (indexing, once per document)
 Document ─► split into chunks ─► embed each chunk ─► store vectors
 (PDF/text)   (Topic 2)           (Topic 3)            (Topics 8, 9)
                 │                                         │
                 └─ optional: add context to each chunk     │
                    (Topic 15 contextual, Topic 16 late)    │
                                                            ▼
            ONLINE (each question)                 vector store (Chroma / pgvector)
 Question ─► embed question ─► search top k ◄───────────────┘
              (Topic 3)         (Topics 3, 4 hybrid, 7 advanced)
                                    │
                                    ▼
                       optional: grade, rewrite, retry (Topic 17)
                                    │
                                    ▼
              prompt = context + question ─► LLM (Claude) ─► answer
                                    │
          wrapped by: cache (9), cost limits (5), security (12),
                      tracing (6, 10), API + Docker (11, 12, 13)
```

**The one rule that explains most problems:** retrieval decides the answer. If the right chunk is never retrieved, no model can answer it. Most RAG bugs are in chunking or retrieval, not in the model.

---

## 2. Topic map (one line each)

| # | Topic | What it is about | File |
|---|-------|------------------|------|
| 1 | Basic RAG | Retrieve chunks, put them in the prompt, ask Claude | `rag_pipeline.py`, `learn_rag.py` |
| 2 | Text splitters | How chunk size, overlap, and separators change answers | `text_splitters.py` |
| 3 | Embeddings | Text to vectors, cosine similarity, HNSW search | `embeddings_deep.py`, `raw_emb.py` |
| 4 | Hybrid search | Keyword (BM25) + vector, merged with RRF | `hybrid-search/` |
| 5 | Cost optimization | Token budget and per-request limits | `cost_optimization.py` |
| 6 | LangSmith setup | Turning tracing on, tagging runs | `langsmith_setup.py` |
| 7 | Advanced retrieval | Parent/child chunks, compression, multi-query | `advanced_rag.py` |
| 8 | Production DB | Supabase Postgres + pgvector, connection rules | `supabase/` |
| 9 | Semantic cache | Reuse answers for similar questions (≥ 0.9) | `cost_optimization.py` |
| 10 | Monitoring | Why traces go missing, what to watch | (LangSmith) |
| 11 | Config and models | Settings from `.env`, request/response shapes | `app/config.py`, `app/models.py` |
| 12 | Final app | FastAPI `/chat` with security, cache, agent, metrics | `app/` |
| 13 | Docker | Image, container, Dockerfile, Compose | `Dockerfile`, `docker-compose.yml` |
| 14 | Long context vs RAG | When to paste everything vs retrieve | `long_context_vs_rag.py` |
| 15 | Contextual retrieval | LLM writes a prefix for each chunk | `contextual_retrieval.py` |
| 16 | Late chunking | Embed the whole doc first, then pool per chunk | `late_chunking.py` |
| 17 | Agentic RAG | Grade, rewrite, retry, fallback (LangGraph) | `agentic_rag.py` |
| 18 | GraphRAG intro | Knowledge graphs for multi-hop questions | `graph_rag_intro.py` |
| 19 | Multimodal RAG | Embed page images (ColPali) instead of text | `multimodal_rag.py` |

---

## 3. Topic by topic

### Topic 1: Basic RAG
- **RAG = Retrieve, then Generate.** The model answers from fetched documents, not from memory.
- **Chroma** stores chunks and vectors. **Distance:** lower = closer.
- **`k`** = how many chunks come back per question.
- **The chain:** question → `{context, question}` dict → prompt fills `{context}` and `{question}` → Claude → `StrOutputParser` → string.
- `|` connects steps; dict keys must match prompt placeholders.
- **Watch out:** a small `k` with tiny chunks can miss the answer.

### Topic 2: Text splitters
- **Chunk size is a trade-off:** small = precise but loses context; large = context but noise.
- **Overlap** repeats text at the cut, so a sentence is not lost between two chunks.
- **A chunk must make sense alone.** "It was created by Harrison Chase" is useless without the subject.
- **Results from our runs:** size 200 + overlap 40 was best. Size 60 gave fragments. Full-stop splitting broke "who created LangChain?".
- **Splitter types:** `RecursiveCharacterTextSplitter` (default), `CharacterTextSplitter`, `TokenTextSplitter`, `MarkdownHeaderTextSplitter`, code splitter by language, PDF splitting.

### Topic 3: Embeddings
- **Embedding** = text → vector. Similar meaning = similar direction.
- **Cosine similarity** = angle between vectors. 1.0 = same meaning, near 0 = unrelated.
- **`embed_query`** for the question, **`embed_documents`** for the chunks.
- **Anthropic has no embeddings API.** Use OpenAI, Voyage, or a local model (`all-MiniLM-L6-v2`, 384 dims, free).
- **Caching embeddings** avoids re-embedding the same text. The text must match exactly.
- **HNSW** = fast approximate vector search using layered neighbour links. Chroma uses it by default. Trade-off: approximate, can miss the very closest vector.

### Topic 4: Hybrid search
- **BM25** matches exact words (codes like `SKU-7742X`). **Vector** matches meaning.
- **Hybrid** runs both, then merges with **Reciprocal Rank Fusion**: each doc scores `weight × 1/(rank + 60)`; scores add up across lists.
- A doc found by both methods rises to the top.
- **Two `k` values:** each retriever's `k` and the function's final `k`. They are separate.
- **Bugs fixed:** `search_kwargs={"k", 3}` (set instead of dict). `add_documents` drops metadata when it rebuilds BM25.

### Topic 5: Cost optimization
- LLM calls are billed per token, so limit and track usage.
- **`TokenBudget`** estimates tokens as `words × 1.3` (rough; `tiktoken` is exact for OpenAI only).
- **`BudgetLLM`** checks the input and refuses over-budget queries before calling the API.
- **Open:** only the input is checked; output is counted after the call. `__inti__` typo fixed.

### Topic 6: LangSmith setup
- LangSmith records each run: inputs, outputs, time, errors.
- Turn on with `LANGSMITH_TRACING=true` and set the API key in `.env`.
- **`@traceable(name=...)`** names a run. **Tags** let you filter in the dashboard.
- **Open:** `user_id` and `request_type` are not attached as metadata, so filtering by user does not work.

### Topic 7: Advanced retrieval
- **Parent/child:** search small child chunks (200 chars), return the big parent (800 chars). Precise search, full context in the answer.
- **Contextual compression:** an LLM trims each retrieved chunk to the relevant sentences. Costs one extra call per chunk; risk: a dropped sentence is invisible.
- **Multi-query:** an LLM rewrites the question into several phrasings, searches each, merges results. Uses only the question, not the retrieved docs.
- **Status:** these are imported but not wired into the app yet.

### Topic 8: Production vector database (Supabase)
- **Why:** Chroma in a temp folder loses vectors on exit. Supabase Postgres + **pgvector** keeps them, shares them, and allows SQL filters next to vector search.
- **Connection string:** `postgresql://user:password@host:port/db`.
  - Use the **Session pooler** host. The username must be `postgres.<project-ref>`, not `postgres`.
  - URL-encode special characters in the password (`@` → `%40`).
  - Never print the full URL; it contains the password.
- **Lazy init:** `vectorstore` and `chain` are built on first use, so importing does not connect.
- **One embedding model per collection.** Changing the model means re-embedding.
- **Production habits:** versioned migrations, HNSW index, connection pooling, secrets in a secret store, least-privilege DB role, batch ingestion separate from querying.

### Topic 9: Semantic cache
- **Exact cache:** same normalized text → hit, no API or embedding call.
- **Semantic cache:** embed the question, compare with cached questions by cosine similarity. Return the cached answer if the score is **≥ 0.9**.
- **Measured scores** against "What is Python?": "What is python?" 1.000 (hit), "What do you mean by Python?" 0.922 (hit), "Explain Python to me" 0.822 (miss), "What is JavaScript?" 0.316, "How do I cook pasta?" 0.076.
- **Risk:** a wrong hit gives an answer to a different question. Pick the threshold from real question pairs.
- **Limits:** in memory only; linear scan. Production: store in Redis or pgvector, set a TTL, scope by user, measure wrong-hit rate.

### Topic 10: Monitoring
- A **run** is one recorded step. A **trace** is the tree of runs for one request.
- **Why runs look missing:** (1) the dashboard is on the wrong project; (2) runs are sent in a background thread, so a script that exits at once can lose them; (3) `@traceable` only records what it wraps; (4) name filters can mislead.
- **Check without the dashboard:** `Client().list_runs(project_name=..., limit=100)`. The limit max is 100.
- **Real bug seen in traces:** the output was a list of `thinking` and `text` blocks, not a string. Fix: keep only text blocks.
- **Watch in production:** latency per step, tokens and cost per request, cache hit and wrong-hit rate, empty retrievals, errors.

### Topic 11: Config and API models
- **`config.py`** (pydantic-settings) reads `.env` into typed fields. A required field with no default makes the app refuse to start without it.
- **`get_settings()`** is cached with `@lru_cache`, so `.env` is read once.
- **Name trap:** `langchain_project` reads `LANGCHAIN_PROJECT`, but `.env` has `LANGSMITH_PROJECT`. The setting silently fell back to `"production-api"`. Rule: one name per setting, matching what the library reads.
- **Never print `Settings`** in logs; it shows the keys.
- **`models.py`:** `ChatRequest` (message 1 to 10,000 chars), `ChatResponse`, `HealthResponse`, `MetricsResponse`, `ErrorResponse`. Bad input gets a 422 before our code runs.
- **Use `default_factory`** for list defaults, so objects do not share one list.

### Topic 12: Final app (`app/`)
- A FastAPI API. `POST /chat` takes a question and returns JSON.
- **Flow:** security check on input (400 if blocked) → cache lookup (hit returns now) → agent call (in `try`) → security check on output (mask PII) → cache save → metrics → `ChatResponse`.
- **Layers, bottom up:** config → models → monitoring → security → cache → agent → main. When something breaks, check from the bottom.
- **Security:** `InputSanitizer` blocks injection phrases; `PIIDetector` masks emails, phones, SSNs, cards (regex). Phone widening fixed misses; 10-digit order IDs can be false positives.
- **Cache:** SHA-256 of the lowercased question, 300 s TTL. **Bug:** it caches the agent's apology too.
- **Agent:** LangGraph with `process` (Haiku) → `fallback` (Sonnet) → `error` (apology). State resets each call, so there is no memory across calls.
- **Bugs fixed:** `response_class` → `response_model` (every /chat was 500); `json.dups` → `json.dumps`; `HeathResponse` → `HealthResponse`; content-list crash fixed by `_content_to_text()`.
- **Open:** `async def chat` blocks the server while Claude answers; `/heath` route name (now `/health`); thread memory not used.
- **Debug checklist:** `import app.main` → look for "Logging error" → test each layer → `TestClient` with `raise_server_exceptions=True` → check agent output for lists.

### Topic 13: Docker and Compose
- **Image** = frozen recipe; **container** = running copy; **layer** = one Dockerfile instruction, cached.
- **Dockerfile order:** base image → workdir → non-root user → install `uv` → copy lock files → `uv sync --frozen --no-dev` → copy app code last → `CMD` uvicorn on `0.0.0.0:8000`.
- **Rule:** put what changes least at the top, what changes most at the bottom.
- **Compose:** `build`, `ports 8000:8000`, `env_file .env` (secrets stay out of the image), `restart: unless-stopped`.
- **Open issues:** Python 3.12 image vs `requires-python >= 3.14`; Compose `curl` healthcheck (not in slim); no `.dockerignore`; `.env` not in `.gitignore`. The Docker daemon was off, so the image was not built.

### Topic 14: Long context vs RAG
- **Long context:** paste all documents every time. Simple, no indexing.
- **RAG:** retrieve a few chunks per question. Cheap per query.
- **Numbers from the file** (100K-token corpus, GPT-4o prices, not Claude): long context $0.25525/query; RAG $0.01025/query. About 25x cheaper. At 10,000 queries/day, the monthly gap is about $73,500.
- **Cost formula:** input tokens × input price + output tokens × output price (prices per million tokens).
- **Rules:** small corpus + few queries → long context. Large corpus + many queries + need citations → RAG. Hybrid: RAG finds the document, then load the whole document.
- **Caveat:** the file's prices are not Claude's; check current prices.

### Topic 15: Contextual retrieval
- **Problem:** a chunk like "The company plans to expand..." does not name the company, so searches miss it.
- **Fix:** an LLM writes a 1 to 2 sentence prefix per chunk (sees the whole document). Prefix + chunk is embedded and stored.
- **Our results** (tiny ACME example): best match 13.2%, 27.7%, 10.3% closer on three queries. Anthropic's published 67% figure is theirs, not ours.
- **Cost:** one LLM call per chunk, at indexing time only. Query time is unchanged.
- **Bugs fixed:** `embeddingd=` → `embedding=`; `effort=` → `reasoning_effort=`; model name updated.
- **Open:** `return` inside the document loop (only the first document is processed).

### Topic 16: Late chunking
- **Early chunking:** split first, embed each piece alone. "He co-founded Apple" loses the name "Steve Jobs".
- **Late chunking:** embed the whole document first (one vector per token, each seeing the full text), then average the token vectors inside each chunk's span.
- **Needs** a long-context, token-level embedding model (for example, Jina).
- **Our simulation is not late chunking:** it adds a hand-typed context line, so its percentage proves nothing. It also hit the OpenAI 429 (no credits), so no numbers were produced.
- **Compare:** contextual retrieval = one LLM call per chunk; late chunking = one long pass per document, special model.

### Topic 17: Agentic RAG
- **Flowchart:** retrieve → grade each chunk (0 to 1) → router → generate, or rewrite and retry (bounded), or fallback.
- **State fields:** query, rewritten query, documents, generation, relevance score, retry count, max retries.
- **Rule:** every key must be declared in the state, or LangGraph drops it silently.
- **Cost:** up to about 12 model calls per question (9 grades, 2 rewrites, 1 generate).
- **Run results:** query 1 worked (grades 1.00, 1.00, 0.50 → GENERATE). Query 2 crashed on a list-as-string bug. Query 3 (fallback test) did not run.
- **Bugs:** `_vectorstore` not declared in state → the store is rebuilt on every retrieval, causing duplicate results. Router averages discarded chunks. Grading uses the original question. Unused imports and typos.

### Topic 18: GraphRAG introduction
- **Multi-hop questions** need a chain of connected facts ("CEO's assistant → their department → coworkers"). Vector similarity cannot follow links.
- **Knowledge graph:** nodes (entities) + directed, labelled edges (relationships). Walk it one hop at a time.
- **Our walk** found Sarah Johnson as the CEO's assistant and listed the department's coworkers.
- **LLM extraction** turns text into entities and relations. Output is noisy (duplicates, free-text relation names) and is printed as text, not parsed into a graph.
- **Options:** Microsoft GraphRAG (full, heavy); LangChain + Neo4j (Cypher queries); LlamaIndex KG index (easy); hybrid vector + graph (fits this project best).
- **Use only when** questions are about connections. Indexing costs an LLM pass over every document.
- **Bug:** `extract_entities_with_llm(text)` ignores its argument and always uses the hardcoded sample.

### Topic 19: Multimodal RAG (ColPali)
- **Problem:** text extraction loses tables' structure, ✓/✗ marks, and alignment, and charts lose their meaning.
- **Fix:** convert each page to an image, embed the image (ColPali), retrieve the page image, send it to a vision LLM.
- **Our run:** the extraction-problem and ColPali explanation sections printed. The vision demo failed with OpenAI 429 (no credits). The demo sends a **text description**, not an image, so it does not test vision.
- **Code is printed, not run:** mean-pooling does not match ColPali's late-interaction design; `colpali_engine` API is unverified; `np` not imported; `pdf2image` needs Poppler.
- **Cost figures are unsourced.** Use only if measured.

---

## 4. The concepts that come back everywhere

| Concept | Where it shows up | Remember |
|---------|-------------------|----------|
| Chunk size and overlap | 2, 7, 15, 16 | Chunks must make sense alone |
| Embedding + cosine | 3, 4, 7, 9, 15, 16 | Compare direction, not size |
| Distance (lower = closer) | 1, 3, 8, 15 | Check the direction before filtering |
| Token and cost math | 5, 14, 19 | Input and output are priced differently |
| Caching | 3, 9, 12, 15 | Exact match first, then semantic; set a TTL |
| Lists instead of strings | 10, 12, 17 | Use one helper to read model output |
| Bounded loops | 17, 12 | Every retry loop needs a limit |
| Declared state | 17, 12 | Undeclared keys are dropped silently |
| Secrets in `.env` | 6, 8, 11, 13 | Never print or bake into images |
| Tracing and checking | 6, 10, 12 | Check the real output, not the code's return |

---

## 5. Recurring bugs (what goes wrong most)

1. **Model output is a list, not a string** (Topics 5, 9, 10, 12, 17). Fix: `_content_to_text()` everywhere.
2. **Names do not match** (Topics 4, 8, 11, 15). Keyword typos (`embeddingd`, `effort`, `HeathResponse`, `json.dups`) and env names (`LANGSMITH_PROJECT` vs `LANGCHAIN_PROJECT`).
3. **Silent drops** (Topics 11, 17). Undeclared state keys, misnamed settings, metadata lost in rebuilds.
4. **Cached mistakes** (Topic 12). The apology is cached like a real answer.
5. **Demos that do not prove the claim** (Topics 15, 16, 19). Hand-written context, text instead of images, unsourced numbers.
6. **Billing blocks runs** (Topics 8, 15, 16, 19). OpenAI has no credits; several scripts stopped there.

---

## 6. What to do next (open items, in priority order)

1. **Topic 17:** declare `_vectorstore` in `RAGState`, switch to `_content_to_text()` in grade, rewrite, and generate. Re-run all three queries and check the fallback.
2. **Topic 12:** stop caching the apology; make `chat` non-blocking (`asyncio.to_thread`).
3. **Topic 11:** rename `langchain_project` to match `.env`, and make the API key required.
4. **Topic 13:** Python version match, one healthcheck, `.dockerignore`, `.env` in `.gitignore`, then build the image.
5. **Topic 15:** return inside the loop; `ChatOpenAI` import.
6. **Topic 16 and 19:** get a working embedding or vision model (local or with credits), then measure real numbers.
7. **Topic 18:** parse the LLM output into a `networkx` graph, and take the entity names from the question.
8. **Topic 9:** choose the threshold from real question pairs; move the cache into Redis or pgvector.

---

## 7. If you only remember five things

1. **Retrieval decides the answer.** Fix chunking and search before touching the model.
2. **Chunks need context.** Use overlap, contextual prefixes, late chunking, or parent chunks, and measure the difference.
3. **Model output can be a list.** Read the text through one helper.
4. **Every loop and every state key needs a rule.** Bound retries; declare state keys.
5. **Measure, do not assume.** Numbers from demos with typed-in context or unsourced prices do not count.
