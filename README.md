# Temporal RAG

Bi-temporal knowledge graph and retrieval engine. Facts carry two clocks:

- **Valid time** (`valid_from`, `valid_to`) — when the fact held in the world.
- **Transaction time** (`ingested_at`, `superseded_at`) — when this system recorded or retired that belief.

Intervals are half-open: a fact holds at instant `T` when `valid_from <= T < valid_to`. An open `valid_to` means the belief is still in force. Superseded rows stay in the database, so a later correction never erases what the system used to believe.

```mermaid
flowchart LR
  subgraph ingest [Ingest]
    Doc[Timestamped episode]
    Extract[Fact extractor]
    Rules[Rule resolver]
    LLM[OpenAI JSON extractor]
    Dates[Temporal phrase resolver]
    Assert[Assert fact]
    Plan[Conflict planner]
    Doc --> Extract
    Extract --> Rules
    Extract --> LLM
    Rules --> Dates
    LLM --> Dates
    Dates --> Assert --> Plan
  end

  subgraph memory [Bi-temporal store]
    Entities[Entities]
    Facts[Versioned facts]
    Episodes[Episode chunks]
  end

  Plan --> Facts
  Assert --> Entities
  Doc --> Episodes

  subgraph query [Query]
    Q[Question plus as_of and known_at]
    Graph[1-hop and 2-hop graph]
    Rank[BM25 + hashing cosine + time decay]
    Explain[Timeline explanation]
    Q --> Graph --> Facts
    Q --> Rank --> Episodes
    Graph --> Explain
  end
```

## Point-in-time versus belief-time

The sample corpus is a company, Northwind Analytics, from founding in 2024 through a records correction in April 2026. The March 2025 board minutes say Priya Shah became CEO on 1 March 2025. A correction ingested on 12 April 2026 moves that effective date to 15 February 2025.

What was true on 20 February 2025, using everything we know now:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' -d '{
  "question": "Who is the CEO of Northwind Analytics?",
  "as_of": "2025-02-20T00:00:00Z",
  "known_at": "2026-05-01T00:00:00Z"
}'
```

Priya Shah. The correction is part of current knowledge, and 20 February is inside her revised window.

What we believed on 1 June 2025 about that same day, before the correction existed:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' -d '{
  "question": "Who is the CEO of Northwind Analytics?",
  "as_of": "2025-02-20T00:00:00Z",
  "known_at": "2025-06-01T00:00:00Z"
}'
```

Maya Chen. The March minutes had not yet closed her term, and the April 2026 correction had not been ingested.

`as_of` defaults to the server clock (valid time "now"). `known_at` defaults to the same clock (current beliefs). Passing only `as_of` answers "what do we currently think was true then?"

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn temporal_rag.api.app:app --reload
```

Open [http://localhost:8000](http://localhost:8000) for the timeline demo. The interactive page is also the API root; machine-readable routes live under `/docs`.

On an empty database the service replays `data/sample_timeline.json`, stamping transaction time with each document's own timestamp. Set `TEMPORAL_RAG_SEED_ON_STARTUP=false` to skip that.

```bash
docker compose up --build
```

SQLite is stored on the `temporal-rag-data` volume at `/data/temporal_rag.db`.

Copy `.env.example` to `.env` to point at another database file or to set `OPENAI_API_KEY`. Without a key, ingestion uses the deterministic rule extractor, which is what CI runs.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness plus entity, episode, and fact counts |
| `POST` | `/episodes` | Ingest one timestamped document |
| `GET` | `/entities` | Canonical entity list |
| `GET` | `/entities/{name}/timeline` | Audit trail and the belief chain at `known_at` |
| `POST` | `/query` | Hybrid retrieval with `as_of` and `known_at` |
| `GET` | `/graph/snapshot` | Nodes and edges that hold at `as_of` under `known_at` |

Ingest a live document. Transaction time is the server clock unless `replay` is true:

```bash
curl -s localhost:8000/episodes -H 'content-type: application/json' -d '{
  "doc_id": "price-2026-07",
  "observed_at": "2026-07-01T00:00:00Z",
  "source": "pricing_page",
  "text": "Starting July 1, 2026, the price of Lumen is $120."
}'
```

Repeating the same `doc_id` is a no-op. A contradictory price supersedes the overlapping window and leaves a residual slice for the period the old price still covers.

Timeline for the company, including superseded rows:

```bash
curl -s 'localhost:8000/entities/Northwind%20Analytics/timeline?known_at=2026-05-01T00:00:00Z'
```

The summary reports the CEO chain and the correction: Priya Shah's start date moved from 2025-03-01 to 2025-02-15 when `nw-2026-04-12-ceo-correction` was ingested.

Snapshot of the world in August 2024, using current knowledge:

```bash
curl -s 'localhost:8000/graph/snapshot?as_of=2024-08-01T00:00:00Z&known_at=2026-11-30T00:00:00Z'
```

Lumen is still private beta at price `$0`, Maya Chen is CEO, and Jordan Hale is not yet CTO.

## How a contradiction is recorded

```mermaid
sequenceDiagram
  participant Doc as New document
  participant Plan as Conflict planner
  participant DB as Fact log
  Doc->>Plan: Priya Shah, CEO, from 2025-02-15
  Plan->>DB: Close the prior Priya row and the Maya row that overlaps
  Plan->>DB: Insert Maya residual through 2025-02-15
  Plan->>DB: Insert Priya from 2025-02-15, ingested 2026-04-12
```

Residuals are new rows. Their `ingested_at` is the revision, not the original document. Copying the old transaction time would make both the closed row and the slice visible together at earlier knowledge cutoffs. `derived_from_id` points at the row that was split. Same-object windows that touch are merged. An incoming fact that is already covered is a no-op, so replaying the seed does not grow the log.

Predicates in the sample are functional: one object for a `(subject, predicate)` at a time. Pass `functional=false` on a `FactAssertion` when several objects may coexist. The HTTP extractor path treats extracted predicates as functional.

## Extraction

`RuleBasedExtractor` covers the phrases the resolver understands:

- `as of Q2 2025` opens at the quarter start
- `starting March 2026` opens on the first of that month
- `until Jan 2026` ends, exclusively, on 2026-01-01
- `from March 2024 to June 2025` includes June
- `last quarter`, `yesterday`, `next year` resolve against the document timestamp

When `OPENAI_API_KEY` is set, an OpenAI-compatible chat completion (`response_format: json_object`) extracts the same shape. A transport or parse failure falls back to the rules. The optional model is not required for tests.

## Retrieval

For a question, the engine links entity names, detects predicate hints (`ceo`, `price`, `where`, `retention`, …), and walks one and two hops through facts that are valid at `as_of` and visible at `known_at`. Literal objects such as prices are not traversed as entities. Two hops are what connect "where is the CTO based?" to the company's headquarters.

Episode search keeps chunks with `ingested_at <= known_at` and blends:

- hashing-trick cosine over a 256-d signed feature vector
- in-process BM25
- exponential time decay toward `as_of` (one-year half-life)

The answer string is grounded in the top fact. It is a citation, not a free-form completion. Timeline text is built only from rows ingested by `known_at`, so a historical cutoff cannot mention a correction that has not happened yet.

## Layout

```
src/temporal_rag/
  models.py            entities, facts, episodes
  store/               repository port, interval planner, SQLite
  extraction/          dates, rules, optional OpenAI extractor
  retrieval/           graph walk, rankers, timeline explanations
  api/                 FastAPI routes and the demo page
data/sample_timeline.json
```

`TemporalGraphStore` is the port. `SqliteTemporalStore` is the adapter that ships. A Postgres or Neo4j adapter implements the same methods: `assert_fact`, `visible_facts`, `beliefs`, `audit_facts`, and episode storage. Bi-temporal predicates are ordinary range filters on indexed text columns stored as fixed-width UTC timestamps, which sort lexicographically.

## Design trade-offs

- **SQLite, not a graph database.** The sample and the test suite need a file or `:memory:` database with no extra service. The conflict algorithm does not depend on SQL. Graph traversal is a bounded 2-hop lookup over a few thousand facts; a native graph store would matter past that, and the repository port is there for it.
- **Residuals instead of mutating valid time in place.** Updating `valid_to` on the original row would destroy the earlier belief. The cost is more rows. That is the audit trail.
- **Functional predicates by default.** Role, price, policy, and headquarters are single-valued. A multi-valued predicate must opt out or a new object will retire the old one.
- **Per-assertion transactions.** Each fact is planned and written atomically. A multi-fact document is applied in sentence order. A crash between sentences can leave a document partially asserted; the `doc_id` check will not retry it. Callers that need all-or-nothing can ingest under a new id after repair.
- **Rules in CI, model when a key is present.** The rule set will miss paraphrases. The model path will sometimes invent bounds. Both emit the same `ExtractedFact` shape, and the store rejects empty windows.
- **Hashing embeddings, not a hosted vector model.** Retrieval tests stay offline and deterministic. Quality is below a trained embedding model; the score is still useful for short business memos, and the ranker is isolated in `retrieval/rank.py`.
- **In-process BM25.** Fine for the demo corpus. The scale path is SQLite FTS5 or an external index behind the same scoring function.
- **Replay mode.** Historical loads set `ingested_at` from `observed_at`. Live API calls use the clock. A belief cannot supersede a row that was ingested later (`409` from the API). Load historical corpora in chronological order.

## Tests

```bash
ruff check src tests
ruff format --check src tests
pytest
```

The suite covers interval splits, bi-temporal CEO queries, idempotent replay, relative dates, the rule extractor, two-hop retrieval, knowledge cutoffs on episodes, and the FastAPI routes. No network and no API key.

## License

MIT.
