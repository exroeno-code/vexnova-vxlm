# VEXNOVA Company Intelligence

This directory documents the source-grounded company knowledge architecture and the first public encyclopedia edition.

## Documents

- [Knowledge architecture](architecture.md) — system boundaries, fact schema, ingestion, retrieval, access control, VXLM relationship, and evaluation gates.
- [Source inventory](source-inventory.md) — inspected repositories, source roles, visibility, evidence coverage, and gaps.
- [Public company encyclopedia](encyclopedia/public/company-profile.md) — readable, evidence-qualified company profile.
- [VXLM Tiny Q8_0 model card](../../model-card/vxlm-tiny-q8_0.md) — current artifact profile and runtime metadata.
- [Structured verified facts](encyclopedia/public/verified-facts.json) — machine-readable public facts with source paths and status metadata.

## Scope and access

The target scope is the complete VEXNOVA company knowledge domain with hybrid access:

- `public`: approved facts suitable for public answers and public exports.
- `company`: authenticated internal facts and project context.
- `restricted`: sensitive records requiring explicit elevated authorization.

**Important:** this directory is inside the public VXLM repository. Only public, reviewed facts belong here. Internal and restricted records must live in the private VEXNOVA Intelligence knowledge store or another approved private repository. Do not add credentials, customer data, contracts, unpublished decisions, internal operational details, or private source excerpts here.

## Evidence semantics

`verified_from_repository` means a claim is explicitly supported by the cited repository source. It does not mean independent legal, financial, or commercial verification. Proposed and experimental work must remain clearly labelled. Missing evidence must remain unknown.

The first inventory is not yet a recursive audit of every repository file. The source inventory records which repositories and documents were inspected and what remains unavailable or unreviewed.

## Change process

1. Update the source allowlist and pin source commit/blob SHAs.
2. Ingest and extract candidate facts with source line ranges.
3. Review status, access scope, freshness, and conflicting assertions.
4. Publish only approved public facts to this repository.
5. Run schema, provenance, access-control, retrieval, and answer-evaluation tests.
6. Record the corpus version and evaluation result before any VXLM training export.

This documentation is the architecture and first verified public baseline; it does not yet implement automatic ingestion or a live retrieval endpoint in VXLM.
