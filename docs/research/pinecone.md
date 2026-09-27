# Can Pinecone search exactly, and does the free tier fit?

Ticket: [Can Pinecone search exactly, and does the free tier fit?](https://github.com/LorexGitHub/retrieval-arena/issues/5) on the map [Map: retrieval-arena v2 thesis harness](https://github.com/LorexGitHub/retrieval-arena/issues/1). Researched 2026-09-26 against Pinecone's docs, Pinecone's own publications, the langchainjs source, and the npm registry. No account was created and nothing was installed or run against Pinecone.

## Question

Does Pinecone offer exact (brute-force) nearest-neighbour search, or only approximate? What are the current free-tier limits (indexes, dimensions, namespaces, storage, read/write units), and do they fit ~10 embedding models over a corpus of up to ~100k chunks? How does LangChain.js integrate with Pinecone? What recall does its approximate search reach against exact search at this corpus size? Is Pinecone Local a usable option?

## Answer

- **Approximate only.** Pinecone serverless (the only index type new customers can create) searches compacted data with SimHash, product quantization, or IVF. Only the in-memory memtable of fresh writes is scanned exactly. The query API has no exact or exhaustive switch, and Pinecone picks and silently upgrades the algorithm for each slab.
- **No recall figure exists for this corpus size.** Pinecone publishes about 0.99 recall@10 at 10M vectors and about 96% p50 recall at 2.68M vectors. Nothing is published for namespaces of 100k vectors or fewer, so recall at this corpus size can only be measured.
- **The free tier fits only part of the setup.** The limits on indexes (5), namespaces (100 per index), reads (1M RU per month) and QPS are all ample. Storage (2 GB per org) and writes (2M WU per month, which is about 2 GB upserted) are the binding limits:
  - 10 embedding models at an average of 768 dimensions fit about 65k chunks with no text in metadata.
  - With LangChain's default of storing the chunk text in each record, they fit about 44k chunks.
  - 100k chunks fit only if the average is about 496 dimensions or fewer.
  - Filling the storage cap uses up the whole month's write allowance, so a full re-ingest is possible about once per month.
- **Pinecone Local doesn't fix this.** It is an in-memory emulator that holds at most 100k records per index, and its search method is undocumented.
- **What this means for the exposé.** Pinecone cannot meet the exposé's exact-search requirement as written. Keeping Pinecone as the retrieval engine of record means amending the exposé to approximate search with recall@k measured against exact search and reported per embedding model. Either way, the harness needs its own exact brute-force search: as the retriever, or as the reference that recall is measured against.

## Findings

### 1. Search method: approximate, with no exact mode

- Pinecone's own page on its algorithms (Team Pinecone, 2026-06-14) says each slab gets an algorithm by size: "Ananas for small slabs (up to ~10k vectors), PQFS for medium (10k to 100k), and IVF with PQFS for large (over ~100k)". Ananas is SimHash: a random FJLT rotation that keeps "the sign bit of each coordinate". PQFS is "fast-scan Product Quantization". IVF "scans only the clusters most likely to hold matches". The thresholds are "guidelines, not hard limits". Source: [pinecone.io/learn/pinecone-indexing-algorithms](https://www.pinecone.io/learn/pinecone-indexing-algorithms/)
- On the same page, only fresh writes are exact: "New writes land in an in-memory memtable that is searched with an exact brute-force scan." The page also says "A great ANN algorithm is the baseline." Source: [same page](https://www.pinecone.io/learn/pinecone-indexing-algorithms/)
- Users have no control over the algorithm: "You never select or tune the algorithm." Pinecone applies improved algorithms during background compaction "with no reindexing or action from you". Source: [same page](https://www.pinecone.io/learn/pinecone-indexing-algorithms/). Slabs start small and are merged into larger slabs that "use more sophisticated methods". Source: [Architecture](https://docs.pinecone.io/guides/core-concepts/architecture)
- Pinecone's schema docs describe a `dense_vector` field as "for ANN similarity". Source: [Create an index](https://docs.pinecone.io/guides/index-data/create-an-index)
- The latest query API (2026-07) has no exact or exhaustive parameter. Its only search-quality knobs are `scanFactor` and `maxCandidates`, and both are "only supported for dedicated (DRN) dense indexes". `maxCandidates` reranks candidates by computing "exact distances". Source: [Query API 2026-07](https://docs.pinecone.io/reference/api/2026-07/data-plane/query)
- On dedicated read nodes, search runs in two stages: scanning (IVF, or "flat search" for smaller indexes), then an exact-distance rerank of by default at least 2,500 candidates, adjustable up to 100,000. The docs frame this as a trade of "recall (search quality)" against latency. Source: [Tune queries on DRN](https://docs.pinecone.io/guides/index-data/dedicated-read-nodes/tune-queries)
- On on-demand indexes (the only kind on the free tier), these parameters are "accepted but have no effect". Dedicated read nodes are billed at a "fixed hourly rate". Source: [DRN overview](https://docs.pinecone.io/guides/index-data/dedicated-read-nodes/overview)
- Pinecone's ICML 2025 paper (Ingber and Liberty, both of Pinecone) says small slabs are scored on "compressed vector approaches (e.g. PQ or random projections)". It also says Pinecone keeps more than k candidates and re-ranks them "based on a more accurate vector representation". Source: [ICML 2025 paper](https://www.pinecone.io/research/ICML_2025.pdf), §3.4
- Pod-based indexes, the older index type, are closed to new customers "as of August 2025", so no other Pinecone index type is available. Source: [Pod-based indexes](https://docs.pinecone.io/guides/indexes/pods/understanding-pod-based-indexes)
- Writes are "eventually consistent", so a query run straight after an upsert can miss records. Source: [Known limitations](https://docs.pinecone.io/reference/api/known-limitations)

### 2. Published recall

- The ICML 2025 paper tested indexes "with their default settings". It reports mean recall@10 of 0.989 on YFCC-10M (filtered search), mean recall@100 of 0.986 on a customer dataset, and "extremely high (98%)" recall overall at the 10M-vector scale. Source: [ICML 2025 paper](https://www.pinecone.io/research/ICML_2025.pdf), §4.3 and §5
- The dedicated-read-nodes benchmark (2.68M vectors, 1536 dimensions, cosine) gives about 96% p50 recall at the default `scan_factor` of 4.0, falling to about 84% at 0.5. Source: [Tune queries on DRN](https://docs.pinecone.io/guides/index-data/dedicated-read-nodes/tune-queries)
- **No recall figure exists for namespaces of 100k vectors or fewer, or for the embedding models under comparison.** No primary source covers this corpus size. The ANN error can differ per embedding model (dimension and vector distribution interact with SimHash and product quantization). That is exactly the confound the exposé wants to exclude.

### 3. Starter (free) plan limits

| Limit | Starter | Source |
|---|---|---|
| Projects per org / users per org | 1 / 2 | [Object limits](https://docs.pinecone.io/reference/api/database-limits/object-limits) |
| Serverless indexes per project | 5 (AWS `us-east-1` only) | [Object limits](https://docs.pinecone.io/reference/api/database-limits/object-limits) |
| Storage | 2 GB per org | [Object limits](https://docs.pinecone.io/reference/api/database-limits/object-limits) |
| Namespaces per index | 100 | [Object limits](https://docs.pinecone.io/reference/api/database-limits/object-limits), [Pricing](https://www.pinecone.io/pricing/) |
| Read / write units per month per org | 1,000,000 RU / 2,000,000 WU | [Rate limits](https://docs.pinecone.io/reference/api/database-limits/rate-limits) |
| Egress | 1 GB per month | [Understanding cost](https://docs.pinecone.io/guides/manage-cost/understanding-cost) |
| Query throughput | 100 QPS per namespace, 2,000 RU/s per index | [Rate limits](https://docs.pinecone.io/reference/api/database-limits/rate-limits) |
| Max dense dimension; max `top_k` | 20,000; 10,000 | [Operation limits](https://docs.pinecone.io/reference/api/database-limits/operation-limits) |
| Upsert batch | 1,000 records or 2 MB | [Operation limits](https://docs.pinecone.io/reference/api/database-limits/operation-limits) |
| Hosted embedding tokens | 5M per month per hosted embedding model | [Rate limits](https://docs.pinecone.io/reference/api/database-limits/rate-limits) |
| Backups | not available | [Object limits](https://docs.pinecone.io/reference/api/database-limits/object-limits) |

How the free tier meters and enforces usage:
- **Storage.** An index's size is records × (ID size + metadata size + dimensions × 4 bytes). Pinecone's worked examples count 1 GB as 10⁹ bytes.
- **Writes.** An upsert costs 1 WU per 1 KB (minimum 5 WU per request). Overwriting an existing record also charges for the old record's size.
- **Reads.** A query costs 1 RU per GB of namespace size (minimum 0.25 RU), and `top_k` does not affect the cost. Source for these three: [Understanding cost](https://docs.pinecone.io/guides/manage-cost/understanding-cost)
- **When a quota runs out.** Monthly quotas return `429` errors. Object limits return `403 QUOTA_EXCEEDED`. Starter never bills overage. Sources: [Rate limits](https://docs.pinecone.io/reference/api/database-limits/rate-limits), [Object limits](https://docs.pinecone.io/reference/api/database-limits/object-limits)
- **Paid options.** A Builder plan launched 2026-05-04 at a flat $20/month, with 10 GB of storage, 10 indexes, and 2M RU / 5M WU per month. Sources: [2026 changelog](https://docs.pinecone.io/release-notes/2026), [Rate limits](https://docs.pinecone.io/reference/api/database-limits/rate-limits). The Standard plan has a $50 monthly minimum. Source: [Pricing](https://www.pinecone.io/pricing/)

### 4. Fit for this setup

The figures below are computed from the documented formula, assuming 16-byte IDs and 10 embedding models. They are not taken from any source.

| Embedding model dimensions | No text in metadata | 1.5 KB chunk text in metadata (LangChain default) |
|---|---|---|
| 10 × 384 | 129k chunks fit; 100k chunks = 1.55 GB | 66k chunks fit |
| mix: 3 × 384, 4 × 768, 3 × 1024 | 68k chunks fit; 100k chunks = 2.93 GB | 45k chunks fit |
| 10 × 768 | 65k chunks fit | 44k chunks fit |
| 10 × 1024 | 49k chunks fit | 36k chunks fit |

- **Indexes.** One dense index has one dimension, set when it is created. Grouping embedding models by dimension, with one namespace per embedding model, works for up to 5 distinct dimensions. Namespaces are hard partitions, and "Queries scan the entire namespace regardless of filters". Source: [Operation limits](https://docs.pinecone.io/reference/api/database-limits/operation-limits)
- **Writes.** 2M WU is about 2 GB of upserts. Filling the storage cap uses the whole monthly write allowance, and a corrected re-ingest has to wait until the billing period resets.
- **Reads.** Reads never bind. A 100k × 1024-dimension namespace costs about 0.41 RU per query, so 500 queries × 10 embedding models comes to about 2,000 RU.
- **Egress.** Egress binds only if vectors are fetched back: `fetch` "always returns values", and 1 GB is about 2.5 namespaces of 100k × 1024 dimensions. Source: [Understanding cost](https://docs.pinecone.io/guides/manage-cost/understanding-cost). Exact top-k lists must therefore be computed from local copies of the vectors.

### 5. Pinecone Local

- Pinecone Local is an "in-memory Pinecone emulator available as a Docker image" (`ghcr.io/pinecone-io/pinecone-local`, port 5080). It needs no account, "API keys are ignored", and records "don't persist after it's stopped". It holds at most 100,000 records per index. It speaks API version `2025-01`, which is not the latest. It lacks namespace management, Pinecone Inference, import, and backups. Source: [Local development](https://docs.pinecone.io/guides/operations/local-development). It reached general availability on 2026-03-26. Source: [2026 changelog](https://docs.pinecone.io/release-notes/2026)
- **Its search method is not documented.** The page never says "exact", "approximate", or "recall", and the image is closed-source. Its results cannot be assumed to be exact, or to match the cloud service.

### 6. LangChain.js integration

- The package is `@langchain/pinecone` 1.0.3 (npm `latest`, published 2026-05-18, Node ≥20). Its published peer dependency is `@pinecone-database/pinecone` `^5.0.2`, i.e. SDK v5, which maps to API `2025-01`. Sources: [npm @langchain/pinecone](https://registry.npmjs.org/@langchain/pinecone/latest), [SDK/API version map](https://docs.pinecone.io/reference/pinecone-sdks). The main branch has moved the peer dependency to `^8.2.0`, but that change is unreleased. Source: [package.json @ 5d509ad](https://github.com/langchain-ai/langchainjs/blob/5d509ad4b8a5ed9dd4b83020b4c103ac8a69859c/libs/providers/langchain-pinecone/package.json)
- How `PineconeStore` behaves. Source: [vectorstores.ts @ 5d509ad](https://github.com/langchain-ai/langchainjs/blob/5d509ad4b8a5ed9dd4b83020b4c103ac8a69859c/libs/providers/langchain-pinecone/src/vectorstores.ts)
  - It takes any `EmbeddingsInterface`, or precomputed vectors through `addVectors`.
  - It writes `pageContent` into metadata under `textKey` (default `"text"`, lines 254 and 312). The chunk text is therefore stored once per embedding model and counts against storage.
  - It upserts in chunks of 100 records (lines 338–340).
  - It queries with `includeMetadata: true` and `topK` (lines 408–414), with no way to pass `scanFactor`/`maxCandidates` through.
  - A namespace can be set per store or per call.
  - It drops any match whose score is falsy (`if (score)`, line 437), so a match scoring exactly 0 silently disappears.
- `PineconeEmbeddings` calls Pinecone Inference and defaults to `multilingual-e5-large`. Source: [embeddings.ts @ 5d509ad](https://github.com/langchain-ai/langchainjs/blob/5d509ad4b8a5ed9dd4b83020b4c103ac8a69859c/libs/providers/langchain-pinecone/src/embeddings.ts)

### 7. TypeScript SDK and integrated inference

- `@pinecone-database/pinecone` 9.0.0 (2026-09-09) is the latest version and requires Node ≥22, which Node 26 meets. Sources: [npm](https://registry.npmjs.org/@pinecone-database/pinecone/latest), [SDK README](https://github.com/pinecone-io/pinecone-ts-client/blob/main/README.md). The SDK/API map lists Node SDK v8.x for API `2026-04` and says "Coming soon" for `2026-07`. Source: [SDK/API version map](https://docs.pinecone.io/reference/pinecone-sdks)
- Integrated inference (`upsertRecords`/`searchRecords`) embeds text server-side, but only with Pinecone's hosted embedding models. On Starter these are `llama-text-embed-v2`, `multilingual-e5-large` and `pinecone-sparse-english-v0`, each capped at 5M tokens per month and 250k passage tokens per minute. Sources: [SDK README](https://github.com/pinecone-io/pinecone-ts-client/blob/main/README.md), [Rate limits](https://docs.pinecone.io/reference/api/database-limits/rate-limits). This cannot host the ~10 open-source embedding models under comparison. By this report's estimate, 100k chunks of about 250 tokens come to about 25M tokens, far over the cap.

## Implications for the map

- **"Where does Pinecone earn its place?"**
  - Pinecone cannot be the retrieval engine of record while the exposé requires exact search.
  - Its defensible roles are these:
    - (a) A mirrored deployment path that is not part of the measurement: the same trials served from Pinecone, with recall@k against exact search reported as a side result.
    - (b) The retrieval engine of record under an explicit exposé amendment to "approximate search, recall@k against exact search reported per embedding model (target ≥ 0.99)".
    - (c) Cut. Pinecone is first in the map's cut order anyway.
  - On the free tier, the corpus decision bounds the choice. Up to about 44–65k chunks fit, depending on dimensions and whether text is stored. 100k chunks need small dimensions or the Builder plan ($20/month, 10 GB).
- **"What is the harness architecture?"**
  - Exact brute-force search must exist in the harness regardless, as the retriever or as the recall reference, working from local copies of the vectors.
  - If Pinecone stays in, it should be behind a retriever seam and fed precomputed vectors.
  - Chunk text should stay local, keyed by chunk ID, rather than in LangChain's default metadata `text` field.
  - The design should stay within one full ingest per month.
  - Pin `@pinecone-database/pinecone` 5.x, which the published LangChain peer range requires. That also matches Pinecone Local's API `2025-01`.
  - Keep Pinecone Local for tests only.
- **Fog "Reproducibility manifest".** Pinecone's per-slab algorithm changes with compaction and silent upgrades. The same trial can retrieve different chunks depending on when it runs, and no version of the algorithm can be recorded.
- **Fog "Building the corpus".** If Pinecone is kept on the free tier, the corpus size is bounded by storage, as in the table in section 4.

## Open questions and surprises

- **Unverified: exact rerank on on-demand indexes.** Nothing documents whether on-demand serverless indexes rerank candidates with exact distances, or how many candidates they rerank. This is documented only for dedicated read nodes, with a default of 2,500 candidates. If on-demand indexes behave the same, recall@10 at 100k vectors is likely close to 1.0. That is an inference and has no source.
- **Unverified: Pinecone Local's search method, and whether cloud results are deterministic across repeated identical queries.** Both could be settled only by a probe, which the map reserves for the pilot ticket.
- **Pinecone's sources contradict each other on HNSW.** The 2026 algorithms page says "Pinecone has never used HNSW", but Pinecone's own ICML 2025 paper lists "graph algorithms such as HNSW" among the algorithms for larger slabs.
- **Pinecone's sources contradict each other on namespace limits.** The 2026-05-04 Builder release note says "100 namespaces per index (up from 20)", which implies Starter had 20. The current limits and pricing pages say Starter has 100 and Builder has 1,000.
- **Pinecone now offers BM25.** Full-text search with BM25 has been in public preview since 2026-05-04 ([2026 changelog](https://docs.pinecone.io/release-notes/2026), [Full-text search](https://docs.pinecone.io/guides/search/full-text-search)). It could in principle host the BM25 condition, but it is a preview and its tokenization is Pinecone's own. This is a possible question for "Where does Pinecone earn its place?".
- **Minor code finding.** LangChain's falsy-score drop (section 6) can silently return fewer than k chunks, which would distort Hit Rate@k, MRR@k and NDCG@k.
