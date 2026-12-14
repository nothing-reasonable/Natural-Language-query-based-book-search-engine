# Natural-Language Book Search Engine — Technical Documentation

## Executive summary

**বইখোঁজ (BoiKhoj)** is a Bangla-first, natural-language book search engine. A reader types a question the way they would ask a librarian — in Bengali, English or a mix — and gets a ranked list of books with a grounded explanation of why each one matched.

The system runs fully on local hardware. It combines five retrieval channels, reciprocal-rank fusion and a multilingual cross-encoder reranker behind a Flask web application and a Typer command-line tool. No query or catalogue text leaves the machine; the optional chat model is served locally through LM Studio.

### The problem it solves

Keyword search fails Bengali readers in three ways. Bengali spelling varies (the same author is written with different vowel signs), readers ask by concept rather than by title ("books on the 1971 Liberation War by Humayun Ahmed"), and catalogue metadata is sparse and inconsistent. BoiKhoj addresses each: normalisation and alias resolution for spelling, concept understanding and semantic retrieval for intent, and enrichment plus a curated taxonomy for thin metadata.

### Key capabilities

- **Natural-language queries** in Bengali, English or mixed script, including multi-hop questions such as "books by authors who were freedom fighters".
- **Hybrid retrieval** across exact title, BM25 lexical, dense multilingual embeddings, a knowledge graph and metadata facets, fused with weighted reciprocal-rank fusion.
- **Semantic reranking** with `BAAI/bge-reranker-v2-m3`, with an LM Studio log-probability reranker as a fallback.
- **Structured filters** for author, publisher, subject, genre, period, place, language and publication year, inferred from the query or set explicitly in the UI.
- **Grounded explanations**: every "why this book" line is rendered from recorded evidence and verbatim catalogue excerpts, never generated.
- **Bounded personalisation** from session and long-term profiles that can re-order but never bury a relevant result.
- **Full observability**: per-query stage traces, a manifest-guarded index contract, and a reproducible evaluation harness reporting nDCG@10, Precision@10 and MRR@10 with paired confidence intervals.

### At a glance

| Item | Value |
| --- | --- |
| Catalogue | Two cleaned CSVs: 10,170 and 6,101 rows (title, author, bio, publisher, flap description, year) |
| Primary language | Bengali, with English and mixed-script queries |
| Codebase | \~11,000 lines of Python across 60+ modules, plus a vanilla JS web client |
| Retrieval channels | 5 (title, lexical, dense, graph, facet) |
| Embedding model | `microsoft/harrier-oss-v1-270m` (640-dim, multilingual) |
| Reranker | `BAAI/bge-reranker-v2-m3` cross-encoder, 1,024-token pairs |
| Interfaces | Web app (`/api/*` JSON + SPA) and CLI (`cli.py`) |
| Test suite | 6 pytest modules covering ranking, grounding, filters, web options and evaluation |
| Development period | August – December 2026 |

## System architecture

BoiKhoj splits cleanly into an offline build that produces versioned indexes and an online path that answers one query in six stages.

```mermaid
flowchart TB
    subgraph OFF["Offline build · cli.py ingest, enrich, build-index"]
        direction LR
        CSV["Source CSVs<br/>10,170 + 6,101 rows"] --> ING["Ingest + clean<br/>normalise, de-dup, author aliases"]
        ING --> ENR["Enrich<br/>taxonomy tags + optional LLM"]
        ENR --> BLD["Build indexes<br/>BM25, vectors, graph, manifest last"]
    end
    BLD --> ART[("artifacts/<br/>books.jsonl · enrichment.jsonl · lexical/ · vector/ · graph.json · index_manifest.json")]
    ART -- loaded at start-up --> ON
    subgraph ON["Online search · one request"]
        direction TB
        UI["Browser SPA<br/>static/app.js"] --> API["Flask API<br/>web.py, validation, LRU cache, GPU queue"]
        API --> QU["Query understanding<br/>rules first, LLM optional"]
        QU --> T["Title · w 3.0"] & F["Facet · w 1.5"] & D["Dense · w 1.2"] & L["Lexical · w 1.0"] & G["Graph · w 1.0"]
        T & F & D & L & G --> FU["Fuse + filter<br/>weighted RRF k = 60, top 48"]
        FU --> RR["Rerank<br/>bge-reranker-v2-m3, else fusion order"]
        RR --> BL["Score blend<br/>55% semantic, then personalise"]
        BL --> EX["Explain<br/>evidence-only, verbatim flap quote"]
        EX -- JSON response, 48 ranked books --> API
    end
```

The offline pipeline publishes every index behind a single manifest. At request time the engine runs five retrieval channels in parallel, fuses them, reranks a 48-book shortlist, blends ranking signals and returns grounded explanations.

### Runtime topology

- **One process.** `cli.py serve` starts Flask; `EngineHandle` loads records, indexes, the embedder and the reranker on a background thread so the UI can show progress.
- **In-memory indexes.** BM25, the knowledge graph, the facet, title and entity indexes live in RAM; LanceDB is opened from disk. The catalogue easily fits in memory.
- **Optional LM Studio.** A separate local process used only for enrichment, LLM query planning, RAG-Fusion and the `lmstudio` reranker. Its absence is logged and the engine carries on.

### Request lifecycle

1. The browser posts the query, filters and page to `/api/search`.
2. `web.py` validates input, checks the LRU cache, and acquires the GPU lock (2 s maximum wait).
3. Query understanding builds a `QueryPlan`; explicit UI filters override inferred ones field by field.
4. Five channels retrieve up to 60 candidates each, already respecting hard filters.
5. Weighted RRF fuses the channels; the top 48 are reranked and blended, then personalised when a profile exists.
6. Each hit gets an evidence-based explanation; the 48 ranked books are cached and the requested page of 12 is returned.

## Technology stack

The stack is pure Python 3.11+ on the server and dependency-free HTML, CSS and JavaScript in the browser. Every model runs locally; nothing calls a hosted API.

| Layer | Technology | Role and rationale |
| --- | --- | --- |
| Language | Python 3.11+ | Single language for ingestion, indexing, search, evaluation and serving |
| Data model | Pydantic v2, pydantic-settings | Typed records (`Book`, `Enrichment`, `QueryPlan`, `SearchResponse`); every knob overridable via `BOOKSEARCH_*` env vars or `.env` |
| Lexical search | `bm25s` | Fast BM25 over a custom Bengali analyser; field weighting by token repetition |
| Vector store | LanceDB + PyArrow | Embedded columnar vector DB; supports SQL-style pre-filters pushed down into the ANN search |
| Embeddings | sentence-transformers, `microsoft/harrier-oss-v1-270m` | Multilingual (Bengali-capable), MIT-licensed, 640-dim; asymmetric query/document prompts |
| Reranker | `BAAI/bge-reranker-v2-m3` (568M params) | Multilingual cross-encoder; fp16 on CUDA with automatic CPU fallback |
| Knowledge graph | NetworkX | In-memory directed graph of books, authors and concepts; serialised as readable JSON |
| Fuzzy matching | RapidFuzz | Typo repair against index vocabulary; conservative author alias merging |
| Local LLM (optional) | LM Studio via `openai` + `httpx` | OpenAI-compatible endpoint for enrichment, query planning, RAG-Fusion rewrites and a log-probability reranker |
| Deep learning runtime | PyTorch (CUDA 12.8 or CPU wheel) | Backs the embedder and cross-encoder |
| Web server | Flask | JSON API plus static single-page client; threaded, single-process |
| CLI | Typer + Rich | `doctor`, `ingest`, `enrich`, `build-index`, `search`, `serve`, `profile` |
| Data wrangling | pandas, NumPy, PyYAML | CSV ingestion, taxonomy and alias files |
| Frontend | Vanilla JS, HTML, CSS | No build step; History API routing for `/search` and `/books/<id>` |
| Testing | pytest | Unit and behaviour tests for ranking, grounding, filters, web validation and evaluation statistics |

### Design choices worth noting

- **Local-first.** The embedder and cross-encoder run in-process; the chat model is optional. Search keeps working with LM Studio switched off.
- **Graceful degradation everywhere.** A failed channel, missing vector index, CUDA OOM or dead LLM server lowers quality but never fails a request. The status endpoint reports `ready`, `degraded`, `loading` or `failed`.
- **Plain, inspectable artifacts.** Every pipeline stage writes JSONL, JSON or a LanceDB table that a developer can open and read.

## Repository structure

The live system sits in four packages — `ingest/`, `search/`, `static/` and `eval/` — plus top-level entry points. `legacy/` holds the first-generation prototype and is not imported by anything current.

```
.
├── cli.py                  Typer CLI: doctor, ingest, enrich, build-index, search, serve, profile
├── web.py                  Flask app, request validation, result cache, GPU queue
├── config.py               Settings: every tunable knob, env-overridable (BOOKSEARCH_*)
├── ingest/                 Offline pipeline: CSV -> cleaned books -> enriched books
│   ├── run.py              Orchestrates ingest and enrich; loads indexed records
│   ├── clean.py            Normalisation, boilerplate stripping, author alias resolution, de-dup
│   ├── enrich.py           Dictionary tagging + optional LLM extraction, snapped to taxonomy
│   ├── publication_year.py Year extraction from flap text with cue scoring
│   ├── rokomari_year.py    Sitemap-based year lookup, confirmed against page title/author
│   └── apply_years.py      Merges year sources by priority
├── search/
│   ├── engine.py           SearchEngine: the end-to-end pipeline
│   ├── llm.py              LM Studio client: chat, JSON-schema output, embeddings, retries
│   ├── derive.py           Load-time facts (author active periods, dictionary backfill)
│   ├── trace.py            Per-query plain-text stage traces
│   ├── core/               schemas.py, fields.py, bengali.py, store.py
│   ├── query/              query_understanding.py, taxonomy.py
│   ├── indexing/           bm25, dense (LanceDB), embedding, entity, facet, title, kg, manifest, passages
│   ├── retrieval/          retrieve.py (5 channels), fusion.py (RRF), rag_fusion.py
│   └── ranking/            rerank.py, rerank2.py, personalize.py, profile_index.py, explanation_generator.py
├── static/                 index.html, app.js, styles.css (reader SPA)
├── data/                   taxonomy.yaml, author_aliases.yaml, book_categories.{csv,json}
├── eval/                   Query sets, judgments, reranker protocol, review template
├── evaluation.py           Binary/legacy evaluation: migrate, run, score
├── reranker_evaluation.py  Paired graded evaluation of the reranker with bootstrap CIs
├── reranker_review.py      Human review helper for draft judgments
├── run_queries.py, score_ndcg.py, score_outputs.py   Batch runs and scoring
├── scripts/                build_book_categories.py (curated category export), calibrate_relevance.py (fit relevance bands)
├── tests/                  pytest suites
├── legacy/                 Superseded prototype (faiss, rank_bm25); kept for reference
└── artifacts/              Generated, git-ignored: books.jsonl, enrichment.jsonl, lexical/, vector/, graph.json, manifest, traces, profiles
```

### Module responsibilities

| Module | Responsibility | Key types / functions |
| --- | --- | --- |
| `search/engine.py` | Orchestrates understand → retrieve → fuse → rerank → personalise → explain; times each stage | `SearchEngine.load`, `SearchEngine.search` |
| `search/core/schemas.py` | Single data model for the whole pipeline | `Book`, `Enrichment`, `IndexedBook`, `QueryPlan`, `Filters`, `Candidate`, `SearchHit`, `SearchResponse`, `SearchOptions` |
| `search/core/fields.py` | Declares how each field is searched: BM25 weight, embedded or not, truncation budget | `TEXT_FIELDS`, `embedding_text`, `lexical_tokens` |
| `search/core/bengali.py` | Dependency-free normalisation, tokenisation, rule-based stemming, digit folding | `normalize`, `analyze`, `key`, `surface_forms` |
| `search/query/query_understanding.py` | Rules-first query plan with optional, grounded LLM pass | `QueryUnderstanding.analyze` |
| `search/query/taxonomy.py` | Canonicalises and expands concepts from `data/taxonomy.yaml` | `Taxonomy.canonicalize`, `expand_terms`, `period_for_year` |
| `search/retrieval/retrieve.py` | Runs the five channels in parallel; isolates channel failures | `Retriever.retrieve` |
| `search/retrieval/fusion.py` | Weighted reciprocal-rank fusion and hard-filter enforcement | `fuse`, `apply_filters` |
| `search/ranking/rerank*.py` | Cross-encoder, LM Studio and legacy LLM rerankers; final signal blend | `make_reranker`, `final_scores`, `_passage` |
| `search/ranking/personalize.py` | Bounded post-relevance personalisation | `build_affinity`, `apply` |
| `search/ranking/explanation_generator.py` | Evidence-only Bengali explanations with verbatim flap quotes | `explain`, `flap_quote` |
| `search/indexing/manifest.py` | Versioned contract binding all indexes to one catalogue generation | `IndexManifest`, `load_and_validate` |

## Data pipeline

The offline pipeline turns a crawler CSV into a versioned set of search indexes in four resumable CLI steps. Each step writes plain JSONL or JSON that a developer can inspect or hand-edit before moving on.

```powershell
python cli.py ingest books_metadata_cleaned.csv   # clean, resolve authors, de-duplicate
python cli.py enrich                             # tag with taxonomy (+ optional LLM)
python cli.py build-index                        # BM25, LanceDB vectors, knowledge graph, manifest
python cli.py doctor                             # verify artifacts and models
```

### Source data

| File | Rows | Columns | Publication year coverage |
| --- | --- | --- | --- |
| `books_metadata_cleaned.csv` | 10,170 | Book Name, Author, Author Bio, Publisher, Description (Flap), Publication Year | 76% |
| `books_cleaned.csv` | 6,101 | Same six fields | 54% |

Title, author, bio, publisher and flap are populated on every row. The flap (median 702 characters, 90th percentile 1,707) is the only field that describes what a particular book contains, so the whole ranking stack is designed to keep it in front of the models.

### Stage 1 — Ingest and clean (`ingest/clean.py`)

- **Normalisation:** Unicode NFC, zero-width removal, Assamese/Khanda-Ta folding, punctuation folding, Bengali digits mapped to ASCII so ১৯৭১ and 1971 are one token.
- **Boilerplate stripping:** removes storefront advertising from flaps (about 23% of rows were pure marketing copy).
- **Author identity resolution** in three passes, most trustworthy first: curated overrides in `data/author_aliases.yaml`; exact match on an honorific-stripped, stemmed, sorted key (so "ড. আনিসুজ্জামান" and "অধ্যাপক আনিসুজ্জামান" merge); then a conservative fuzzy merge at RapidFuzz score 97 with every decision written to `artifacts/author_merges.json` for review.
- **De-duplication and stable IDs:** existing book IDs are preserved across re-ingests, so judgments and profiles stay valid.
- **Metadata quality score:** the share of populated fields, used later as a ranking signal and tie-breaker.

### Stage 2 — Enrich (`ingest/enrich.py`, `search/derive.py`)

Enrichment produces subjects, topics, genres, periods, places, events, persons, author roles, author active periods and a one-line summary.

- **Dictionary tagging** against `data/taxonomy.yaml` (111 curated concepts: 37 subjects, 15 genres, 5 periods, 21 occupations, 33 places). Free, deterministic and high precision.
- **Optional LLM extraction** through LM Studio with a JSON-schema-constrained Bengali prompt. Output is snapped back onto the controlled vocabulary, so downstream code only sees canonical labels.
- **Provenance:** every enrichment row stores a SHA-256 fingerprint of the input fields it was produced from. Stale or legacy rows fall back to dictionary tags until regenerated.
- **Load-time derivation:** author active periods are computed from every year an author published, and dictionary tags are back-filled on each load. This costs nothing to re-run and never touches the stored LLM output.

### Stage 3 — Publication years (`ingest/rokomari_year.py`, `publication_year.py`, `apply_years.py`)

Years come from two sources in priority order. First, Rokomari book pages discovered through public sitemaps (not the robots-disallowed search endpoint), with every candidate page confirmed against its printed Bengali title and author; about 15% of top slug matches were a different book. Second, cue-scored extraction from flap text, keeping only years with a publication-shaped word nearby. Unresolvable books stay blank rather than receiving a guessed year. Provenance for every candidate is written to CSV.

### Stage 4 — Build indexes (`cli.py build-index`)

| Artifact | Built by | Contents |
| --- | --- | --- |
| `artifacts/books.jsonl`, `enrichment.jsonl` | ingest, enrich | Canonical records and enrichment rows |
| `artifacts/lexical/` | `bm25_index.py` | BM25 over analysed text; field weight by token repetition (title ×5, author ×3, flap ×3, subjects ×2, others ×1) |
| `artifacts/vector/` | `dense_index.py` | LanceDB table with one vector per book plus 256-token passages with 48-token overlap from flaps and tables of contents |
| `artifacts/graph.json` | `kg_index.py` | NetworkX graph: book → subject/topic/genre/period/place/event/person, author → occupation/active period |
| `artifacts/index_manifest.json` | `manifest.py` | Generation ID, catalogue fingerprint, record count, embedding model/revision/dimension/prompts, passage settings, artifact list |

Builds are incremental: unchanged rows are kept, changed fingerprints re-embedded and obsolete rows deleted. The manifest is published only after every requested artifact succeeds. At startup, `load_and_validate` refuses an incomplete or mismatched generation and prints the rebuild command, so a half-built or mixed index can never serve traffic.

## Search and retrieval engine

`SearchEngine.search` runs six timed stages: understand, retrieve, fuse, rerank, personalise and explain. Each stage records its inputs and outputs in the response and, when enabled, in a per-query trace file.

### 1. Query understanding (`search/query/query_understanding.py`)

The planner is **rules-first**. The local LLM is off by default (`llm_query_understanding=never`) because measurement showed it lowered quality — nDCG@10 fell from 0.836 to 0.819 — while adding about 25 seconds per query.

The rule pass produces a `QueryPlan`:

- **Normalisation and analysis:** Bengali normalisation, digit folding, tokenisation and a light rule-based stemmer (`search/core/bengali.py`).
- **Typo repair:** out-of-vocabulary tokens of 4+ characters are mapped to the nearest index term at RapidFuzz score ≥ 88, never across scripts.
- **Concept spotting:** subjects, genres, periods, places and occupations from the taxonomy; a bare year ("১৯৭১") becomes the matching historical period.
- **Entity linking** (`entity_index.py`): authors and publishers are matched against real catalogue names. A match must cover the whole name, single-token matches never become hard filters, and ambiguous surnames are discarded. Confident matches become hard filters; "books *about* X" keeps X as soft evidence.
- **Year filters:** a year constrains publication date only when the query contains a publication or authorship word ("প্রকাশিত", "published", "লেখা"). Ranges, "after", "before" and named spans ("একবিংশ শতাব্দী", "নব্বইয়ের দশক", "1990s") are supported.
- **Multi-hop detection:** an occupation plus a period or subject ("authors who were diplomats in the Pakistan era") yields `find_authors` → `find_books` graph steps.
- **Capped expansion:** each keyword adds at most 4 in-vocabulary taxonomy aliases, so a short question is not drowned by synonyms.

When the LLM is enabled (`auto` or `always`), its draft is merged under strict grounding: authors and publishers come only from the entity linker, years only when the query states a date, and topical facets are demoted to soft concepts. An LLM can therefore enrich a plan but never invent a constraint that empties the result set.

### 2. Parallel retrieval (`search/retrieval/retrieve.py`)

Five channels run concurrently on a shared 4-thread pool. A channel that raises is dropped and logged; it costs recall, not the request. Each channel returns up to `channel_top_k = 60` candidates with evidence attached.

| Channel | Index | What it finds | RRF weight |
| --- | --- | --- | --- |
| `title` | `ExactTitleIndex` | Normalised exact or quoted title matches | 3.0 |
| `facet` | `FacetIndex` (in-memory inverted index) | All books satisfying hard filters, ranked by concept overlap and metadata quality | 1.5 |
| `dense` | LanceDB + Harrier embeddings | Semantic matches on the user's original wording; filters pushed into the vector search; passage hits rolled up to books | 1.2 |
| `lexical` | BM25 (`bm25s`) | Stemmed term matches over query, keywords and expansions | 1.0 |
| `graph` | NetworkX knowledge graph | Concept and multi-hop matches, ranked by IDF specificity (author evidence ×2), minimum specificity 0.7 | 1.0 |

The facet channel exists because post-filtering is not enough. For "হুমায়ূন আহমেদের মুক্তিযুদ্ধের বই", pruning 60 BM25/vector candidates kept 2 of the author's books; enumerating the constraint first surfaces all 12.

### 3. Fusion and hard filters (`search/retrieval/fusion.py`)

Rankings merge with weighted reciprocal-rank fusion, then normalise to 0–1 by the top score. RRF needs only each channel's order, so BM25 scores, cosines and graph specificity never need a common scale.

```latex
\mathrm{RRF}(d) = \sum_{c \in \text{channels}} \frac{w_c}{k + \mathrm{rank}_c(d)}, \quad k = 60
```

Ties break on `book_id` at every ranking step. Python randomises string hashing per process, and unbroken ties had moved nDCG@10 by up to 0.027 between identical runs. `apply_filters` then removes any candidate that violates a hard constraint, and the top 48 form the reranking shortlist.

### 4. Reranking and signal blend (`search/ranking/rerank.py`, `rerank2.py`)

The reranker reads a passage built by `_passage`: title, author and year first, then up to 900 characters of flap, then model-inferred tags last. Field order matters because models truncate the tail, so a tight budget costs a genre label rather than the description.

**Semantic passage selection** (`rerank_passage_selection = "semantic"`, the default) chooses *which* part of the book fills that slot. For every book about to be reranked, whichever channel found it, the engine looks up the book's flap and contents chunks (256 tokens each, already embedded in the dense index). It picks the one closest to the query embedding and hands it to the reranker whole (up to `rerank_passage_chars`, 1,600 characters), labelled as a part of the flap. This is MaxP-style passage selection. The flap's opening can stop before the part that answers the query: for q027 ("প্রতিকূলতার মধ্যেও অনুপ্রেরণা দেয় এমন বই"), several books graded relevant keep their evidence past character 900. A semantic query may also share no word with the passage that answers it, so the choice is by embedding, not keyword. It costs one filtered vector lookup per search, and the query embedding is shared with the dense channel. Without a dense index, or if the lookup fails, every book falls back to the flap opening, which is also what `"first"` does. Keep `"first"` for the ablation that measures this change (NDCG@10, especially on the abstract queries q021–q030). The longer passages make CPU reranking slower.

| Backend | How it scores | When to use |
| --- | --- | --- |
| `crossencoder` (default) | `BAAI/bge-reranker-v2-m3`, 1,024-token pairs, fp16 on CUDA with CPU fallback | Normal operation |
| `lmstudio` | One (query, book) pair per call; score = sigmoid of the Yes/No log-odds of the first token at temperature 4 | No GPU headroom or no model download |
| `llm` (legacy) | Listwise 0–10 grading in JSON | Kept for comparison; it returned a flat 0.5 for every book |
| `none` | Keeps fusion order | Ablation |

The final relevance score blends five signals, and unavailable books are discounted by 15%:

```latex
\text{score} = 0.55\,s_{\text{semantic}} + 0.25\,s_{\text{fusion}} + 0.10\,s_{\text{graph}} + 0.05\,s_{\text{quality}} + 0.05\,s_{\text{popularity}}
```

If the reranker is absent, fails, or returns misaligned or non-finite scores, the engine keeps fusion order and reports the fallback reason. It never fabricates semantic scores.

### 4b. Relevance assessment (`search/ranking/relevance.py`)

Ranking says which book is *more* relevant. It does not say whether any book is relevant at all, and fusion scores cannot either, because they are normalised to the top candidate. The reranker score can, because it rates each (query, book) pair on its own. Each hit gets a `relevance_level` from its semantic score alone, compared with per-backend bands `[minimum, medium, high]` in `relevance_bands`:

| Level | Condition | Reader app |
| --- | --- | --- |
| `high` | score ≥ high | shown, "খুব প্রাসঙ্গিক" |
| `medium` | score ≥ medium | shown, "প্রাসঙ্গিক" |
| `low` | score ≥ minimum | shown, "আংশিক প্রাসঙ্গিক" |
| `irrelevant` | score < minimum | removed from the result list; the reader can open them as a separate "কম প্রাসঙ্গিক ফলাফল" list when `relevance_show_hidden` is on |
| `unassessed` | no reranker score | see below |

The bands are per backend because the scales differ. Defaults: `crossencoder` `[0.10, 0.30, 0.65]`, `lmstudio` and `llm` `[0.35, 0.50, 0.75]`. A book with no reranker score is never called irrelevant. If nothing was reranked, nothing is hidden and the UI says relevance could not be checked. If only the head was reranked (CPU), the unread tail is shown only when every reranked book passed the minimum. The engine labels hits but never drops them, so evaluation and the CLI still see the full ranking. Filtering happens in `web.py`, after the cache and before pagination.

Fit the bands to graded judgements with `python scripts/calibrate_relevance.py` on the serving machine. It reranks each assessed query's shortlist and picks the minimum cutoff that hides at most 5% of books graded ≥ 2 (`--max-lost`). It also picks the medium and high cutoffs by Youden's J. It prints the `.env` line to apply the fit.

**LLM relevance judge (`search/ranking/judge.py`).** A reranker answers "how close is this book to the query?". That suits ordering but not labelling: a cross-encoder rewards shared names and topics, so for "রবীন্দ্রনাথের বিজ্ঞান কল্পকাহিনি" a non-fiction book about Rabindranath and science scores as a strong match. When LM Studio is reachable (`relevance_judge="lmstudio"`, the default), the labels are decided instead by the local chat model, asked book by book whether the book meets *every* requirement of the query: author, kind of book, subject, period. It reads the same passage the reranker read and the query as typed. This is the zero-shot "LLM as relevance judge" set-up (Thomas et al., 2024; UMBRELA, Upadhyay et al., 2024): it needs no training data, and its P(Yes) is a probability on a fixed scale, so its bands `relevance_bands["judge"]` = `[0.20, 0.50, 0.80]` are not fitted. 0.5 is the model's own Yes/No boundary. It reuses the LM Studio reranker's machinery (first-token logprobs, 0–10 fallback, circuit breaker, per-query prompt prefix), and costs one call per judged book.

The judge reads the top `relevance_judge_top_k` hits (default 16, the same as `web_cpu_rerank_top_k`); hits below are left unassessed, so they follow the unread-tail rule above. It only labels: the ranking is unchanged. If LM Studio is down, or every judge call fails, the labels come from the reranker bands as before; a single failed call leaves only that book unassessed. Each hit carries `relevance_score` and `relevance_source` (`judge` or the reranker backend). When no result is labelled `high` or `medium`, `direct_match` is false and the reader app says no book meets every requirement of the query and the results shown are partial matches.

### 5. Personalisation (`search/ranking/personalize.py`)

Personalisation applies only after relevance is fixed. Affinities come from explicit preferences, clicks, saves and ratings (`profile_index.py`), with the current session weighted 0.7 against long-term history. The adjustment is a bounded multiplicative nudge, so a relevant book cannot be buried by taste:

```latex
\text{final} = \text{relevance} \times (1 + 0.15 \times \text{affinity}), \quad \text{affinity} \in [-1, 1]
```

### 6. Explanations (`search/ranking/explanation_generator.py`)

Each result carries a Bengali "why this book" line assembled only from recorded `Evidence`: the facet constraint matched, exact title, graph concepts, matched words and semantic similarity, in that order. It adds one verbatim sentence from the book's own flap that contains a matched word. Nothing is generated, so an explanation cannot claim a match that did not happen.

### Optional: RAG-Fusion (`search/retrieval/rag_fusion.py`)

When enabled, the LLM writes 4 reformulations (with a rule-based fallback). Each is retrieved and fused independently, then a second RRF combines the variants with the original query weighted 1.5. The plan and its filters always come from the user's own wording.

### Observability (`search/trace.py`)

With `trace_queries=true`, every search writes a 10–40 kB plain-text file to `artifacts/query_traces/` showing the plan, per-channel hits, pre- and post-filter fusion, the exact reranker passages and scores, the blended ranking and stage timings. Tracing failures degrade to a warning and never break a search.

## Backend API reference

The Flask app (`web.py`) exposes five JSON endpoints plus the single-page client. All inputs are validated before reaching the engine, and error messages are user-facing Bengali.

| Method | Path | Purpose | Success | Errors |
| --- | --- | --- | --- | --- |
| `POST` | `/api/search` | Ranked search with filters and pagination | 200 | 400 invalid input · 429 busy (`Retry-After: 2`) · 503 loading · 500 failure |
| `GET` | `/api/catalog` | Browse the catalogue with exact filtered counts and ordering | 200 | 400 · 503 |
| `GET` | `/api/facets` | Authors, publishers, subjects and genres with counts; year range | 200 | 503 |
| `GET` | `/api/books/<book_id>` | Full details for one book (shareable) | 200 | 404 · 503 |
| `GET` | `/api/status` | Engine state: `loading`, `ready`, `degraded` or `failed` | 200 | — |
| `GET` | `/`, `/search`, `/books/<id>` | Serve the SPA shell | 200 | — |

### `POST /api/search`

Request body:

```json
{
  "query": "হুমায়ূন আহমেদের মুক্তিযুদ্ধের বই",
  "page": 1,
  "page_size": 12,
  "rerank": true,
  "show_all": false,
  "results": "relevant",
  "filters": {
    "author": "হুমায়ূন আহমেদ",
    "publisher": ["অন্যপ্রকাশ"],
    "subject": "মুক্তিযুদ্ধ",
    "genre": "উপন্যাস",
    "year_from": 1980,
    "year_to": 1999
  }
}
```

Validation rules:

- `query`: required string, 1–300 characters after trimming.
- `page`: 1–1000; `page_size`: 1–48 (default 12).
- `filters`: only the keys above (singular or plural forms); string or list of up to 20 strings, each at most 120 characters; years between 1000 and 2200 with `year_from` ≤ `year_to`. Unknown keys are rejected.
- `rerank`: optional boolean that toggles stage 2 for this request.
- `plan_mode`, `rag_fusion`, `trace`, `trace_rerank`: accepted only when `BOOKSEARCH_WEB_DIAGNOSTICS=true`; silently ignored otherwise.

Response body (abridged):

```json
{
  "query": "…",
  "hits": [{
    "rank": 1, "book_id": "…", "title": "…", "author": "…", "publisher": "…",
    "publish_year": 1994, "description": "…", "cover_url": "", "source_url": "",
    "match_excerpt": "…", "match_source": "description",
    "inferred": {"subjects": ["মুক্তিযুদ্ধ"], "genres": ["উপন্যাস"], "periods": []},
    "explanation": "লেখক মিলেছে: হুমায়ূন আহমেদ; …"
  }],
  "ranked_count": 48, "page": 1, "page_size": 12, "pages": 4,
  "applied_filters": {"authors": ["হুমায়ূন আহমেদ"]},
  "rerank": {"fallback": ""},
  "total_ms": 812, "cache_hit": false
}
```

With diagnostics on, a `diagnostics` object adds stage timings, candidate count, the full query plan, RAG-Fusion variants, the trace path, the index generation and the reranker backend that actually ran.

### `GET /api/catalog`

Query parameters: `author`, `publisher`, `subject`, `genre`, `year_from`, `year_to`, `page` (≥ 1), `page_size` (1–48, default 12) and `order` (`title_asc`, `title_desc`, `year_asc`, `year_desc`). Returns `items`, `total`, `page`, `page_size`, `pages` and `applied_filters`.

### Runtime behaviour

- **Background start-up:** `EngineHandle` loads indexes and models on a daemon thread, so the server answers `/api/status` immediately and the UI shows progress.
- **Bounded GPU queue:** searches are serialised behind a lock. A request waits at most `web_search_wait_s` (2 s), then receives a retryable 429 instead of joining an unbounded queue.
- **Result cache:** an LRU cache of 128 entries with a 600 s TTL. The key covers query, filters, options, channel and score weights, reranker and index generation, so a rebuild or configuration change never serves stale rankings.
- **Rank once, paginate many:** each search ranks 48 books once; pages are slices of that stable list, so results do not shift between pages.
- **Privacy by default:** public responses exclude filesystem paths, raw exceptions, profile identifiers, model controls and ranking scores. The one exception is each hit's `relevance` object: its level, the score behind it (the judge's P(Yes) or the reranker score) rounded to two decimals and as a whole-number `percent`, and that score's `source`.
- **Relevance filtering:** unless `show_all` is true (or `relevance_filter` is off), hits labelled `irrelevant` are removed before pagination. The response's `relevance` object reports `assessed`, `filtered`, `total_count`, `hidden_count`, `hidden_available`, `direct_match`, `source` and a count per level. With `relevance_show_hidden` on (the default, meant for demos), `"results": "hidden"` returns the removed hits instead, paged on their own in ranked order and without a rank number; the response's `results` field says which list it holds. Set the setting to false for pure threshold blocking: removed hits then never leave the server, and `"results": "hidden"` returns the relevant list.

## Frontend application

The reader app is a framework-free single-page application in three files: `static/index.html` (53 lines), `static/app.js` (500 lines) and `static/styles.css` (167 lines). It needs no build step and is served directly by Flask. The interface is in Bengali throughout, with Bengali numerals rendered by a small `bn()` helper.

### Routes and views

| URL | View | What the reader sees |
| --- | --- | --- |
| `/` | Home | Hero search box, three example queries, a subject cloud of the 12 largest subjects with counts, and six recent books with descriptions |
| `/search?q=…` | Search results | Ranked results in grid or list view, a filter sidebar, removable filter chips, pagination, and an optional LM Studio rerank toggle |
| `/?browse=1` | Browse | The whole catalogue, filterable and sortable by title or year |
| `/books/<id>` | Book detail | Full record: description, author bio, table of contents, ISBN, inferred subjects, genres, periods and places |

Routing uses the History API (`pushState` and `popstate`). Every state lives in the URL — query, page, view, filters and rerank choice — so any result page is shareable and the back button works as expected.

### User flow

1. On load, `boot()` renders the current route immediately, then polls `/api/status` every 1.2 s and announces progress until the engine is ready.
2. Once ready, it fetches `/api/facets` once to populate subject pills, filter dropdowns and author/publisher autocomplete lists (up to 500 entries).
3. A search posts to `/api/search`. Each request carries an `AbortController` and a request number, so a newer search cancels an older one and late responses are discarded.
4. Result cards show rank, a relevance badge (a three-bar meter, a label and the relevance score as a percentage: the judge's P(Yes), or the reranker score without a judge), title, author, year and publisher, the verbatim matched excerpt as a quote, the description, inferred tags, and a link to details. Missing covers fall back to a lettered placeholder.
5. When no result meets every requirement of the query (`direct_match` false), a note above the list says so and calls the results partial matches. When results fell below the threshold, the note says how many were removed, with a "বাদ পড়া ফলাফল দেখুন" button that opens them straight away as their own paged list (`results=hidden` in the URL), with their badges, for demos and for seeing what the threshold does. A note there leads back to the relevant results. If every result was removed, the empty state says no relevant book was found and offers the same button. If the reranker did not run, the note says relevance could not be checked.
6. If the server reports a reranker fallback, the result note says fusion order was used, so the reader knows the ranking is degraded.

### Filters

The sidebar offers author and publisher (free text with autocomplete), subject and genre (dropdowns with counts) and a year range. Changes update the URL and re-run the search; active filters appear as chips that can be removed one by one. On narrow screens the sidebar becomes a toggleable panel that closes with Escape.

### Accessibility

- Skip link to main content, landmark roles (`search`, `main`, `aside`, `nav`) and labelled controls.
- A polite `aria-live` region announces engine status, result counts and errors.
- Focus moves to the content region on each navigation; toggles expose `aria-pressed` and `aria-expanded`.
- Skeleton placeholders while loading, and explicit empty-state and error-state boxes.

### Security posture

Results are rendered with `textContent` and DOM templates rather than HTML string injection for catalogue data. Only same-origin links are intercepted. Cover and source URLs are validated on the server to `http`/`https` only.

## Evaluation and testing

The project ships a reproducible, evidence-based evaluation harness and 140 automated tests. One design decision has a measured result so far: the rules-only query planner beat the LLM-assisted planner. The headline graded reranker evaluation is built and tested but its final human-reviewed scores have not yet been produced.

### Measured result: query understanding

| Planner configuration | nDCG@10 (all queries) | nDCG@10 (simple queries) | Added latency |
| --- | --- | --- | --- |
| Rules only (`never`, shipped default) | 0.836 | 0.883 | none |
| Rules + local LLM | 0.819 | 0.838 | \~25 s per query |

The LLM over-reached: on "হুমায়ূন আহমেদের মুক্তিযুদ্ধের বই" the rules resolved the author and returned `intent=filtered`, while the model returned `intent=multi_hop` with four English paraphrases that match nothing in a Bengali catalogue. The LLM is therefore reserved for `auto` mode, where the rules found no name, concept or year.

### Graded reranker evaluation (`reranker_evaluation.py`)

This is the primary experiment for isolating the reranker's contribution on the 30 Bengali queries in `queries.txt`. It is fully specified in `RERANKER_EVALUATION.md` and `eval/reranker/protocol.json`.

1. **Run** on the GPU machine: one retrieval and one rerank per query, exporting the same shortlist of up to 60 books in three orders — `fusion`, `without_reranker` (the identical score blend with the semantic term set to zero) and `reranked`. Settings, model identities, index manifest, catalogue fingerprint, git revision, timings and any reranker fallback are recorded.
2. **Pool** offline: the union of each order's top 20 per query, de-duplicated and deterministically shuffled, with ranks, system labels, scores and generated enrichment removed to keep grading blind.
3. **Assess:** assistant-drafted 0–3 grades, each with a reason and verbatim excerpts from named catalogue fields. A validator checks every excerpt really occurs in that field. Missing evidence is marked `unjudgeable`, never graded 0.
4. **Review:** an offline HTML page lets a named human reviewer confirm or correct each judgment; any edit clears its confirmation.
5. **Score:** refuses a final report while any included query has unreviewed or unjudgeable pairs. Reports NDCG@10, Precision@10, MRR@10, pooled recall, warm median/p95 latency, wins/ties/losses, and a paired 95% bootstrap interval with 10,000 resamples over queries.

Graded NDCG uses exponential gain, with the ideal ranking taken from the shared pool so every order is judged against the same ceiling:

```latex
\mathrm{DCG@10} = \sum_{i=1}^{10} \frac{2^{r_i} - 1}{\log_2(i + 1)}, \qquad \mathrm{NDCG@10} = \frac{\mathrm{DCG@10}}{\mathrm{IDCG@10}}
```

Hashes bind each assessment to its exact export and protocol, so changed evidence or intents invalidate old judgments instead of silently reusing them.

### Other evaluation tools

| Tool | Purpose |
| --- | --- |
| `evaluation.py` | Stable-ID evaluation on `eval/queries.json` (Bangla, English, exact-title, filtered and semantic categories): nDCG@10, MRR@10, candidate Recall@60, coverage and latency; migrates legacy rank judgments to book IDs without editing sources |
| `run_queries.py` | Batch-runs a query file and writes ranked outputs |
| `score_outputs.py`, `judgments.yaml` | Legacy binary rank judgments for an earlier 16-query run |
| `score_ndcg.py` | LLM-graded 0–3 relevance and NDCG@k at several cut-offs, with a mock mode for offline testing |
| `SearchOptions.compare_rerank` | In-request ablation: the same shortlist re-scored without the semantic signal |

### Automated tests

| Suite | Tests | What it covers |
| --- | --- | --- |
| `test_new_stages.py` | 43 | Entity linking, facet channel, author-period derivation, deterministic tie-breaking, boilerplate stripping, time spans, grounding of LLM-proposed filters, LLM gating modes, metric definitions, graph IDF |
| `test_reranker_evaluation.py` | 33 | Metric definitions, identical candidates, pooling, evidence validation, human-review gating, stale exports, fallbacks, bootstrap determinism |
| `test_booksearch.py` | 27 | Bengali stemming and digit folding, taxonomy, author cleaning and de-duplication, RRF, hard filters, multi-hop graph traversal, personalisation bounds, dense-channel filter pushdown and SQL escaping |
| `test_flap_grounding.py` | 19 | Flap-first reranker passages and embedding text, BM25 field weights, metadata quality, verbatim explanation quotes |
| `test_plan_features.py` | 15 | Exact titles, person-as-subject, explicit vs inferred filters, RAG-Fusion filters, passages, enrichment provenance, manifest compatibility, reranker failure handling, web input validation |
| `test_web_options.py` | 3 | Per-request rerank toggle and diagnostics-only options |

Tests use synthetic records and mocked models, so they run on a development machine without GPUs, downloads or built indexes: `pytest -q`.

## Setup, configuration and deployment

The system installs into a Python virtual environment and runs as a single process. A CUDA GPU is recommended for the embedder and reranker; every model falls back to CPU automatically.

### Prerequisites

| Requirement | Detail |
| --- | --- |
| Python | 3.11 or newer |
| PyTorch | CUDA 12.8 wheel for GPU machines, or the \~250 MB CPU wheel |
| Disk | \~2.2 GB for the first model download (Harrier embedder + bge reranker), plus the `artifacts/` indexes |
| GPU (optional) | Shared with LM Studio when used; reranker loads in fp16 to fit beside it |
| LM Studio (optional) | OpenAI-compatible server at `http://localhost:1234/v1` for LLM enrichment, planning, RAG-Fusion or the `lmstudio` reranker |

### Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Build and run

```powershell
python cli.py ingest books_metadata_cleaned.csv
python cli.py enrich              # or: python cli.py enrich --no-llm
python cli.py build-index         # --no-vector to skip embeddings
python cli.py doctor
python cli.py serve --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000`. For command-line searches with full diagnostics:

```powershell
python cli.py search "পাকিস্তান আমলে কূটনীতিক ছিলেন এমন লেখকদের মুক্তিযুদ্ধের বই" --verbose --show-rerank
```

### Key configuration (`config.py`, overridable as `BOOKSEARCH_*`)

| Setting | Default | Effect |
| --- | --- | --- |
| `EMBEDDING_MODEL` / `_REVISION` | `microsoft/harrier-oss-v1-270m` / unpinned | Dense model; pin a revision for reproducible builds |
| `EMBEDDING_DEVICE`, `RERANKER_DEVICE` | auto | `cuda` when available, else `cpu` |
| `RERANKER_BACKEND` | `crossencoder` | `crossencoder`, `lmstudio`, `llm` or `none` |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder weights |
| `RERANKER_CPU_INT8` | `true` | On CPU, quantise the reranker to int8 (about 2–3× faster; scores shift slightly). No effect on CUDA |
| `RERANK_TOP_K` | 48 | Shortlist size handed to the reranker |
| `CHANNEL_TOP_K` | 60 | Candidates per retrieval channel |
| `ENABLED_CHANNELS` | all five | Switch channels off for ablation studies |
| `LLM_QUERY_UNDERSTANDING` | `never` | `never`, `auto` or `always` |
| `RAG_FUSION` | `false` | Multi-query retrieval; costs one LLM call plus one retrieval per variant |
| `TRACE_QUERIES` | `true` | Per-query trace files in `artifacts/query_traces/` |
| `WEB_RANKED_RESULTS` / `WEB_PAGE_SIZE` | 48 / 12 | Ranked once, displayed per page |
| `WEB_SEARCH_WAIT_S` | 20 | Queue wait before a retryable 429 |
| `WEB_CPU_RERANK_TOP_K` | 16 | When the reranker is on CPU, the web app reranks only this many top candidates; the rest follow in fusion order (0 = all) |
| `WEB_WARMUP` | `true` | Run one discarded search after loading so the first visitor is not slowed by lazy initialisation |
| `WEB_DIAGNOSTICS` | `false` | Expose plans, timings and research controls in the browser API (trusted machines only) |

Ranking weights (`channel_weights`, `score_weights`, `personalization_strength`, `session_weight`) live in the same file and are documented inline.
