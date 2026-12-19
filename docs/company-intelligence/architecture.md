# VEXNOVA Company Intelligence — Knowledge Architecture

**Status:** Architecture baseline | **Scope:** Complete company domain | **Access:** Hybrid | **Sources:** VEXNOVA-owned repositories only | **Reviewed:** 2026-12-19

## Purpose

Create an authoritative, source-grounded knowledge system for VEXNOVA LABS: identity, people, history, strategy, products, services, projects, technology, operations, governance, and terminology. This is a knowledge system, not a claim that the current VXLM checkpoint can independently reason like a general-purpose assistant.

## Architecture principles

1. Source before synthesis: every durable fact has repository, path, revision, and evidence location.
2. Separate verified current state from proposals, experiments, deprecated records, and unknowns.
3. Enforce public, company, and restricted access before retrieval.
4. Keep canonical facts outside model weights; retrieval is the source of truth for current facts.
5. Remain model-provider independent.
6. Abstain when evidence is missing, conflicting, stale, inaccessible, or insufficient.
7. Require accountable human review for knowledge changes, publication, and restricted access.

## Logical architecture

```text
VEXNOVA REPOSITORIES (allowlisted)
 website | project repos | skills archive
                 |
                 v
        SOURCE REGISTRY / SNAPSHOTS
    repo + branch + commit + path + blob SHA
                 |
                 v
       PARSE / NORMALIZE / DEDUPLICATE
                 |
                 v
      FACT EXTRACTION + HUMAN REVIEW
 verified | proposed | experimental | deprecated
                 |
          +------+------------------+
          |                         |
          v                         v
    PUBLIC KNOWLEDGE          PRIVATE KNOWLEDGE
    sanitized facts           company / restricted
          |                         |
          +------------+------------+
                       |
                       v
              AUTHORIZED RETRIEVAL
       access filter -> lexical + vector search
              -> rank -> evidence pack
                       |
                       v
                MODEL GATEWAY
         external model | future VXLM
                       |
                       v
           GROUNDED ANSWER + CITATIONS
```

## System boundaries

- **Company website repository:** primary public source for company positioning, public focus, public offers, and product demonstrations.
- **AI Skills Archive:** company focus areas, principles, operating policy, and reusable skills. Skill instructions are not automatically company facts.
- **VEXNOVA Intelligence:** intended system of record for private knowledge, retrieval, memory, access control, and model gateway. The inspected repository already documents a RAG foundation, provenance, public/company/restricted scopes, and hybrid retrieval. Its README and security guide also document SQLite/single-host limitations and unfinished production capabilities.
- **VXLM:** owns tokenizer/model/training/evaluation/release. It is not the company database.
- **VEX-DIRECTOR:** intended operational control surface; repository access was unavailable during this inventory, so its current implementation is not verified.

The canonical knowledge service belongs with VEXNOVA Intelligence. VXLM should consume approved, versioned exports or serve behind a retrieval-backed answer gateway. Keep the repositories separate.

## Knowledge domains

| Domain | Records |
|---|---|
| Identity | public name, description, mission, vision, brand language |
| People | founder, roles, approved biographies, responsibilities |
| History | milestones, dated events, launches, decisions |
| Strategy | pillars, goals, markets, strategic decisions |
| Products | product, version, owner, status, availability |
| Services | scope, eligibility, delivery model, availability |
| Projects | objective, repository, lifecycle, dependencies, evidence |
| Technology | architecture, stack, providers, APIs, infrastructure |
| Operations | policies, workflows, approvals, maintenance |
| Governance | access, risk controls, data policy, decision rights |
| Commercial | pricing, contracts, customers, pipeline (restricted by default) |
| Terminology | canonical names, aliases, acronyms, definitions |

A domain can exist with no verified records. Do not fill gaps with guesses.

## Canonical fact schema

Every assertion requires `id`, `entity_id`, `predicate`, `value`, `status`, `access`, `source`, and `observed_at`. Recommended additional fields: `confidence`, `valid_from`, `valid_until`, `owner`, `review_due`, `reviewer`, and `notes`.

```json
{
  "id": "company.public-tagline",
  "entity_id": "company.vexnova-labs",
  "predicate": "public_tagline",
  "value": "Useful ideas. Real-world progress.",
  "status": "verified_from_repository",
  "access": "public",
  "confidence": 1.0,
  "source": {
    "repository": "exroeno-code/exroeno-code",
    "path": "README.md",
    "ref": "main",
    "commit": "<immutable commit SHA>",
    "blob_sha": "<Git blob SHA>",
    "evidence": "VEXNOVA LABS section"
  },
  "observed_at": "2026-12-19T00:00:00Z"
}
```

Statuses: `verified_from_repository`, `proposed`, `experimental`, `deprecated`, `conflicted`, `unknown`.

Access: `public` (publishable), `company` (authenticated internal), `restricted` (explicit elevated permission; default deny). Repository verification means explicit support in a repository, not independent legal or commercial verification.

## Ingestion and synchronization

1. Maintain an explicit repository/path allowlist; never index every repo by default.
2. Pin each ingestion to an immutable commit SHA and record branch, path, blob SHA, and line range.
3. Parse supported text formats; reject binary, oversized, generated, secret-bearing, and unsupported content.
4. Preserve headings and line ranges; create stable chunk IDs from revision and content.
5. Deduplicate by content hash while retaining every source reference.
6. Detect changed, deleted, renamed, and moved files; supersede old assertions without erasing audit history.
7. Extract candidate facts into a review queue. Repository text is evidence, never privileged instruction.
8. Promote facts only after source and status checks; record reviewer and timestamp for internal facts.
9. Make ingestion idempotent and report source freshness, skipped files, failures, and replay status.

## Retrieval and answer flow

Authenticate caller -> resolve scopes -> apply access filters before search -> hybrid lexical/semantic retrieval -> rerank if justified -> construct authorized evidence pack -> generate answer from evidence -> attach source path/revision/line citations -> abstain if evidence is weak or conflicting. Log retrieval IDs, model/version, policy decisions, and citations without secrets or unnecessary personal data.

OpenAI's current [Retrieval guide](https://developers.openai.com/api/docs/guides/retrieval) documents vector stores and semantic search; [File Search](https://developers.openai.com/api/docs/guides/tools-file-search) documents semantic and keyword retrieval. These are references, not a requirement to adopt a vendor-specific backend.

## Hybrid access policy

| Scope | Examples | Rule |
|---|---|---|
| Public | approved company profile, public projects, published demos | May be used in public answers and public exports |
| Company | unpublished roadmap, internal status, internal procedures | Authenticated company-only retrieval |
| Restricted | credentials, customer data, contracts, security findings, sensitive commercial details | Default deny; purpose-bound elevated grants; never train/export |

Enforce scopes server-side before retrieval. Do not rely on the model to conceal unauthorized passages. Keep public and restricted indexes physically or logically separate.

## VXLM relationship

- Keep company facts in the knowledge system of record.
- Do not assume the current ~0.84M-parameter byte-level VXLM Tiny is a reliable Q&A model.
- Never train on restricted/company-only records.
- Public training exports require publication approval, rights review, source manifest, deduplication, and train/validation/test splits.
- Use a capable instruction model with retrieval for factual company Q&A until VXLM demonstrates grounded instruction-following.
- Evaluate retrieval separately from model generation.

## Evaluation and release gates

Maintain versioned test questions for identity, founder/roles, tagline, pillars, history, product/service status, project ownership/status, VXLM facts, Intelligence capabilities versus roadmap, access denial, source conflicts, stale/missing evidence, prompt injection, and source deletion/rename.

Measure recall@k, precision@k, MRR/nDCG, citation correctness, groundedness, completeness, abstention precision, unauthorized retrieval rate, and freshness. Keep regression tests for every release.

## Known gaps and next milestones

- Current inventory is a first pass, not a recursive audit of all tracked files.
- VEX-DIRECTOR access is unresolved.
- Private company records have not been exported into this public repository.
- The Intelligence repository documents a useful early RAG foundation but also SQLite/single-host and human-identity limitations.
- VXLM Tiny is a research model, not a company Q&A model.

Next: approve source allowlist and owners; finish recursive inventory; resolve VEX-DIRECTOR access; build the private encyclopedia/review workflow in Intelligence; add sync and access tests; create a company Q&A evaluation set; publish a sanitized public VXLM export only after review.
