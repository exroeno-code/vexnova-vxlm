# VEXNOVA Company Intelligence — Source Inventory

**Reviewed:** 2026-12-19 | **Scope:** VEXNOVA-owned GitHub repositories | **Use:** source selection for the hybrid company knowledge base.

## Inventory rules

- Repository prose is evidence only for claims it explicitly makes.
- A roadmap or project plan is not evidence that a capability is live.
- Code can verify implementation details, not production deployment or commercial availability by itself.
- Private-source material must never be copied into public VXLM docs or public training exports without explicit publication review.
- Visibility and access are time-bound and must be rechecked during ingestion.

## Repositories inspected

| Repository | Visibility observed | Role | Evidence inspected | Treatment |
|---|---|---|---|---|
| `exroeno-code/exroeno-code` | Public | Founder profile and public company positioning | `README.md` | Public source |
| `exroeno-code/Vexnova-main-` | Public | Company website, public offerings and product demonstrations | `README.md`, `PRODUCT_PREVIEWS.md` | Primary public company source |
| `exroeno-code/AI-skills-vexnovalabs` | Public | Focus areas, principles, skills archive and operating policy | `README.md`, workspace instructions, AI skills policy, ChatGPT adapter, guardrails, skill index and selected skills | Public company/operating source; skills are not automatically company facts |
| `exroeno-code/vexnova-ai` | Private | VEXNOVA Intelligence knowledge, memory, retrieval, agents and governance | `README.md`, repository map, security/memory guide, knowledge/retrieval/indexer code and project decision record | Internal source; do not copy private implementation details into public encyclopedia |
| `exroeno-code/vexnova-vxlm` | Public | VXLM architecture, training, evaluation and release status | `README.md`, tiny config, model config, data loader, trainer, tests and CI workflow | Public technical source |

## Repositories discovered but not inspected as knowledge sources

| Repository | Visibility observed | Result | Treatment |
|---|---|---|---|
| `exroeno-code/VEX-DIRECTOR` | Not returned by repository lookup; direct lookup returned 404 | Access/identity could not be confirmed | Excluded pending access |
| `exroeno-code/blendy` | Private | Repository metadata visible; README fetch unavailable | Excluded pending access and scope review |
| `exroeno-code/hotel-website` | Private | Repository metadata visible; not inspected in this pass | Excluded pending scope review |

## Findings by source

### Founder profile

The profile README identifies Enosh Yeswa as Founder & Director of VEXNOVA LABS and uses “Useful ideas. Real-world progress.” It describes a founder-led venture focused on practical digital services and responsible technology.

### Company website

The website README documents a marketing site with company information, services and availability, product demonstrations, mission/vision and legal pages, direct WhatsApp enquiries, and an account/profile page.

Documented stack: TanStack Start, React 19, TypeScript, Tailwind CSS 4, Radix UI, Framer Motion, Vite, Vitest, and Supabase Auth. The README describes Google OAuth and passwordless email links. Hire Us enquiries open WhatsApp/email links and are not submitted to a VEXNOVA server.

The product-preview document describes Blendy (restaurant/café website concept) and HAVEN (smart-home dashboard concept) as static demonstrations only. Hotel management is a proposed offering with no preview build.

### AI Skills Archive

The README identifies three focus areas: AI & intelligent systems; trading, markets & financial technology; software & systems engineering. It emphasizes practical systems over hype, reusable knowledge, responsible review of skills/dependencies/licensing, and continuous improvement.

Workspace instructions and policies are operating rules. They do not prove that every described activity is a commercially available service.

### VEXNOVA Intelligence

The private README describes a planned intelligent-systems platform and an early RAG backend. Inspected sources document FastAPI endpoints, BM25 lexical retrieval, a tracked-text repository indexer, hybrid lexical + embedding retrieval, source/line/revision provenance, public/company/restricted scopes, and controlled knowledge/memory APIs.

The repository explicitly documents SQLite/single-host limitations and says the broader architecture is a target rather than a claim that all subsystems are complete or production-ready. The source is internal; public docs should not reproduce private implementation details.

### VXLM

The public README and inspected code document a 256-ID byte tokenizer, a GPT-style decoder-only Transformer, Tiny configuration (128-byte context, 128 embedding dimensions, 4 heads, 4 layers, dropout 0.1), training, validation loss, atomic checkpoint/resume, generation, GGUF export, and tests. The README explicitly characterizes Tiny as a research/pipeline test, not a capable general-purpose model.

## Authority and conflict handling

Preferred source order:
1. Current implementation/configuration for claims about implemented code.
2. Current company website/profile for public positioning and commercial status.
3. Current project README and technical docs for project scope/status.
4. Skills archive for company focus and operating principles.
5. Older decision records only when current sources do not supersede them.

Keep conflicting assertions with provenance. Mark the canonical fact `conflicted` until resolved. Never silently convert a proposal or experiment into a live offering.

## Coverage gaps

- VEX-DIRECTOR repository access and recursive inventory.
- Recursive inventory of all tracked files in the website and private Intelligence repositories.
- Complete service/product catalogue and current availability beyond inspected README evidence.
- Legal entity/registration facts, jurisdictional details, formal history, official vision, and approved department roster.
- Internal pricing, customer commitments, commercial pipeline, procedures, and restricted decisions.
- Named source owners and review cadence for each domain.

These are unknown or unreviewed, not empty categories.
