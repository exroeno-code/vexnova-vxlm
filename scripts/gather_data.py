#!/usr/bin/env python3
"""Gather English and Kiswahili training data for VXLM - with Vexnova Labs GitHub content."""

from pathlib import Path
import base64

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT = DATA_DIR / "train.txt"

VEXNOVA_CONTENT = """=== VEXNOVA LABS — Company Profile ===
VEXNOVA LABS is a technology initiative focused on artificial intelligence, software engineering, intelligent automation, trading technology, and practical systems that help people build and work more effectively.

Founded by Enosh Yeswa, building at the intersection of AI, trading technology, software, and innovation.

VEXNOVA LABS explores practical AI: AI agents, model development, machine learning, automation, intelligent workflows, and software that helps people solve real problems. The goal is to move beyond experimentation and build useful, dependable systems.

VEXNOVA LABS also explores trading and financial technology, including market research, technical and quantitative analysis, trading strategies, risk management, and automation tools. The focus is on research, disciplined decision-making, and building technology that supports analysis — not promises of guaranteed returns.

We build and study software, developer tools, web platforms, infrastructure, and connected systems that turn ideas into working products.

=== VEXNOVA LABS — AI Skills Archive ===
A structured, searchable library of reusable skills and workflows for AI agents, developers, researchers, traders, and builders. 297 skill packages: 121 Claude-oriented, 17 EurekaClaw research, 43 VEXNOVA-authored, 25 earlier external, 29 additional external, 48 curated external, 1 workspace routing.

Three pillars: AI & intelligent systems, Trading & fintech, Software & systems engineering.

VEXNOVA-authored skills include: agent-orchestration, mcp-server-development, agent-evaluation, agent-observability, agent-memory-engineering, human-in-the-loop, agent-security-audit, prompt-injection-defense, tool-permission-security, agent-memory-security, skill-supply-chain-security, agent-red-teaming, fullstack-development, automated-testing, playwright-automation, api-design, database-engineering, debugging-and-root-cause, code-quality-and-refactoring, docker-containerization, github-actions-cicd, cloud-deployment-engineering, production-monitoring, infrastructure-as-code, secrets-and-configuration, rag-engineering, vector-database-engineering, rag-evaluation, data-engineering-pipelines, knowledge-graph-engineering, product-management, prd-and-spec-writing, project-management, saas-business-operations, customer-support-automation, business-financial-modeling, deep-web-research, fact-checking-and-citation, technical-documentation, word-document-engineering, spreadsheet-engineering, presentation-engineering, pdf-document-engineering.

=== VEXNOVA MAIN — Marketing Site ===
Marketing site for VEXNOVA LABS: company positioning, a five-division solutions portfolio, mission and vision, project enquiries, legal pages, and a Supabase-backed account/profile page.

Live site: https://vexnovalabs.vercel.app

Stack: TanStack Start with React 19 and file-based routing, TypeScript, Tailwind CSS 4 with Radix UI primitives, Framer Motion for animation, Vite, Vitest for tests, Supabase Auth and row-level-secured profile table.

Accounts: /account page supports Google OAuth and passwordless email sign-in links. Signed-in visitors can edit their own display name. Migrations in drizzle/migrations/ create public.profiles, enable owner-only row-level security.

Enquiries: Hire Us page provides direct WhatsApp and email links. WhatsApp opens a prepared service enquiry; the website does not store or submit enquiries to a Vexnova server.

Archived demonstrations: Blendy (restaurant/café website concept), HAVEN (smart-home automation dashboard concept). Both are demonstrations only, not operational services.

Project layout: src/components (homepage sections, reusable UI), src/routes (file-based routes), src/lib (shared helpers, Supabase client, SEO metadata), src/assets/media (photo/video references), public/previews (static product demonstrations), drizzle/migrations (database migrations), docs (contributor and setup notes).

=== VEXNOVA AI — Intelligence Platform ===
VEXNOVA Intelligence is the planned intelligent-systems platform for VEXNOVA LABS. Its goal is to understand objectives, retrieve and retain knowledge, plan work, coordinate specialist agents, use approved tools, and execute tasks under clear human oversight.

Confirmed project decisions:
- Project identity: vexnova-intelligence / VEXNOVA Intelligence
- Product direction: Intelligence system, not chatbot-first
- Model strategy: Both: from-scratch language model research AND a hybrid intelligence platform
- First engineering priority: System-first
- Autonomy: Balanced; permissioned execution with human approval gates
- Existing code: Preserve and extend this repository's useful RAG backend
- Operations interface: Integrate with VEX-DIRECTOR; chat is one interface, not the product

Target system architecture:
VEXNOVA INTELLIGENCE - Control plane / orchestration
Cognitive engine - Memory engine - Governance
Model engine - Agent execution runtime
VEX-DIRECTOR and connected systems

Core subsystems:
1. Control Plane: accepts goals, decomposes into tasks, assigns work, manages dependencies/retries, tracks state, assembles results. Task states: queued, running, blocked, awaiting_approval, failed, completed, cancelled.
2. Model Engine: stable interface for multiple model providers. Task-based routing, structured outputs, timeouts/retries, model versioning, token/cost tracking, evaluation. Never describe an external model as a Vexnova-trained model.
3. Memory & Knowledge: approved company knowledge, temporary working memory, task history, selected long-term memory. Use PostgreSQL for authoritative records and pgvector for semantic search. Preserve source provenance, access scopes, timestamps, retention/deletion rules.
4. Agent Runtime: role-bound agents with declared tools, data access, input/output schemas, model requirements, escalation conditions. Coordinator assigns tasks and validates results. Agents cannot grant themselves permissions.
5. Governance & Observability: enforce least privilege, per-tool permissions, approvals, audit logs, rate limits, request validation, secret management in backend policy. Log model/provider, configuration versions, sources, tool calls, decisions, errors, token usage, cost without logging secrets or unnecessary personal data.

Balanced autonomy: Agents may execute work explicitly permitted by policy. Require human approval for consequential actions: public posting, external messages, purchases, payments, production deployments, destructive changes, sensitive-data access unless a narrow, reviewed policy specifically permits the action. All approvals and execution results must be auditable.

Model strategy: Keep the tracks distinct. Do not claim frontier capability before benchmarks support it. Start with a small research-scale experiment to validate the pipeline before selecting a larger model scale. VXLM is only a provisional label for the from-scratch model track; its final name and scale are undecided.

Related repositories:
- Vexnova-main-: public website/source material used by the current indexer
- VEX-DIRECTOR: intended operational control center for agents and company work
- Project conversion and decisions: docs/PROJECT_CONVERSION.md
- Word copy of the project conversion: docs/VEXNOVA_Intelligence_Project_Conversion.docx
- Repository map: docs/REPOSITORY_MAP.md

=== VEXNOVA VXLM — Language Model Research ===
VXLM — VEXNOVA Language Model: An independent language-model research and development project by VEXNOVA.

VXLM is the project to research, design, build, train, and evaluate a VEXNOVA language model. The long-term objective is to develop a model whose architecture, tokenizer, training data pipeline, training process, and evaluation process are understood and maintained as part of this project.

VXLM is separate from VEXNOVA Intelligence. VEXNOVA Intelligence is the wider platform for memory, planning, orchestration, agents, permissions, and task execution. VXLM is the language-model project that may eventually provide an intelligence layer for that platform and other applications.

Project status: early research prototype. A tiny byte-level model (VXLM Tiny, about 0.84 million parameters) trains end to end on a CPU and can be exported to GGUF. It is a pipeline test, not a capable language model: its output is not coherent text.

Vision: Build the VEXNOVA language model as a carefully engineered, reproducible project rather than simply wrapping an existing model behind a new name.

Planned development roadmap:
Stage 1 — Research and foundations: Define use cases and measurable goals, review architectures, choose initial scale, establish repo conventions and reproducibility.
Stage 2 — Tokenizer and data pipeline: Select/develop tokenizer, define languages and formats, identify lawful data sources, build filtering/deduplication/quality checks, document dataset provenance.
Stage 3 — Model implementation: Implement and test architecture, add configuration-driven model sizes, checkpoint saving/resuming/validation, document hardware/software/memory requirements.
Stage 4 — Training experiments: Small-scale experiments to verify training loop, track loss/throughput/resource use, compare runs, retain useful checkpoints, scale only when justified.
Stage 5 — Evaluation and refinement: Repeatable evaluation tests, measure language quality/instruction following/reasoning/robustness/safety, record weaknesses, compare against baselines.
Stage 6 — Release and integration: Publish model card and version info, document intended uses/limitations/training provenance/evaluation, build inference interface, consider integration with VEXNOVA Intelligence.

Engineering principles:
- Be honest about capability: distinguish research prototypes, experiments, and released models.
- Respect data rights: use data only when its licence, terms, and provenance permit the intended use.
- Reproducibility: record code versions, configurations, dataset versions, seeds, evaluation results.
- Measured progress: establish baselines and tests before scaling experiments.
- Safety and responsibility: evaluate foreseeable misuse and model limitations before making a model available.
- Resource awareness: choose experiments that match available hardware and budget.
- Clear separation: keep the model project independent from the VEXNOVA Intelligence platform.

Current status:
- Repository created: Complete
- Project README: Initial documentation
- Research and architecture decision: Prototype chosen: GPT-style decoder, byte vocabulary
- Tokenizer: Byte tokenizer only (256 IDs); no learned subword tokenizer yet
- Dataset pipeline: Minimal: one text file, fixed 90/10 split; no deduplication or provenance tooling
- Model architecture: Implemented and tested (VXLM Tiny, 842,496 parameters)
- Training pipeline: Implemented; run on CPU for 1000 steps
- Evaluation suite: Validation loss only; no benchmarks
- GGUF export: Implemented (f32, f16, q8_0); checked against numpy reference; q8_0 loads and generates in llama.cpp web server
- Trained VXLM weights: A 1000-step research checkpoint exists locally; not published and not a usable model
- Native VXLM inference/chat API: Not implemented; scripts/generate.py samples text from a checkpoint only
- Local assistant runtime: Experimental Ollama client for upstream Qwen3 1.7B; not a VXLM-trained model

First implementation — VXLM Tiny:
- Reversible UTF-8 byte tokenizer (256 token IDs)
- Decoder-only, GPT-style Transformer with causal self-attention, tanh GELU, GPT-style weight initialization and tied input/output embeddings
- Configurable tiny-model preset in configs/tiny.json
- Basic next-byte training loop with validation-loss reporting and checkpoint saving
- scripts/generate.py to sample text from a checkpoint
- scripts/export_gguf.py to convert a checkpoint to GGUF
- Unit tests for tokenization, model, weight initialization, GGUF export

Verified results (CPU, 1000 steps, Tiny Shakespeare corpus, 1,115,394 bytes, seed 42):
- Before initialization fix: starting loss ~81, validation loss at step 1000: 2.565
- Current code: starting loss 5.2, validation loss at step 1000: 2.207
- Loss is in nats per byte; guessing uniformly over 256 bytes gives 5.55
- After 1000 steps the model produces Shakespeare-like letter patterns and some real words ("the", "hath", "our"), but not coherent sentences

Configurations:
- configs/tiny.json: 4 layers, 4 heads, 128 embedding, 128 block size, ~842K params
- configs/small.json: 6 layers, 8 heads, 256 embedding, 256 block size, ~4.8M params
- configs/base-900k.json: 4 layers, 4 heads, 136 embedding, 256 block size, ~920K params

GGUF export: Supports f32 (~3.3 MiB), f16 (~1.7 MiB), q8_0 (~0.9 MiB). Uses llama.cpp's gpt2 architecture. Vocabulary is 256 bytes written in GPT-2's byte-to-unicode alphabet.

=== KISWAHILI LANGUAGE CONTENT ===
Habari za asubuhi. Jina langu ni VXLM. Ninafundisha lugha.
Kiswahili ni lugha ya watu wengi nchini Tanzania, Kenya, Uganda, na nchi zingine za Afrika Mashariki.
Ni lugha rasmi ya Shirikisho la Afrika Mashariki na Chama cha Mataifa.
Mtu anayejua Kiswahili anaweza kuongea na watu wengi katika eneo hili.

Asubuhi hii niliamka mapema. Nilipiga chai na nilikula mkate.
Baadaye nikaenda kazini. Barabara ilikuwa na watu wengi.
Gari lilianzisha kelele kubwa. Nilikosa basi kwa sababu imekuwa mzito.
Niliamka kwa basi la pili. Nilifika kazini kwa wakati.

Shule ya msingi ina wanafunzi wengi. Walimu wanafanya kazi bidii.
Watoto wanapenda kusoma vitabu. Vitabu vina picha nyingi na rangi.
Mwalimu anafundisha hesabu, sayansi, na lugha.
Wanafunzi wanauliza maswali mengi. Wana hamu ya kujifunza.

Jijini Dar es Salaam kuna watu wengi sana. Magari mengi yanapita barabarani.
Duka la vitabu lina vitabu vya Kiswahili na Kiingereza.
Watu wanakula chakula cha jioni kwa pamoja. Ugali na samaki ni chakula kitamu.
Usiku unakuwa mweupe kwa sababu ya mwezi na nyota.

Krismasi na Sikukuu ya Pasaka ni sikukuu muhimu.
Watu hukujiana na kutoa zawadi. Watoto wanafuraha sana.
Kanisa na msikiti huwa wamejazwa na watu.
Amani na upendo huongoza shughuli zote.

Teknolojia inabadilika kila siku. Simu za rununu zinaweza kufanya mambo mengi.
Intaneti imehamasisha uwanja wa elimu na biashara.
Watu wanaweza kusoma habari kutoka duniani kote.
VXLM inajaribu kujifunza lugha hizi zote.

Afya ni mali. Tupatie maji safi na chakula cha afya.
Hospitali zinahitaji dawa na madaktari wengi.
Wagonjwa wanalazimika kupata matibabu haraka.
Uzazi salama ni haki ya kila mama na mtoto.

Mazingira yanatuhitaji. Tunapaswa kutunza miti na maji.
Uchafuzi unavuruga afya yetu. Tunapaswa kupiga kazi pamoja.
Mali ya umwagiliaji inapaswa kuhifadhiwa.
Generations ijayo itahitaji ardhi safu na hewa safi.

Elimu ni ufunguo wa maisha. Kila mtoto anastahili kusoma.
Serikali inafanya juhudi kuwa na shule nyingi.
Wazazi wanalazimika kuwasilisha watoto wao shuleni.
Ujuzi na ufundi ni muhimu kama elimu ya kitaalamu.

Utalii unaleta pesa nchi. Wageni wanafurahia kufanya safari.
Ngorongoro, Serengeti, na Kilimanjaro ni maeneo maarufu.
Wanyamapori wanaishi salama kwa ulinzi wa serikali.
Watu wanahitaji kuwa na ustahiki kwa mazingira.

Historia yetu ina hadithi nyingi. Wazee wetu walipigania uhuru.
Siku ya Uhuru ni tarehe 9 Desemba kila mwaka.
Tunasikitika kwa waliokufa na kushukuru walioishi.
Amani ni mkulima wa maendeleo.

Methali za Kiswahili:
Haraka haraka haina baraka. Pole pole ndio mwendo.
Asiyefunzwa na mamae hufunzwa na ulimwengu.
Akili ni mali. Mwenye akili haachi.
Mcheza kwao hutunzwana na jirani.
Samaki mkunje angali mbichi.
Usipoziba ufa utajenga ukuta.
Mwenda pole hajikwai.
Kidole kimoja hakivunji chawa.
Umoja ni nguvu, utengano ni udhaifu.
Penye nia pana njia.

=== ENGLISH LITERATURE CORPUS ===
From fairest creatures we desire increase, That thereby beauty's rose might never die...
[Shakespeare Sonnets, Alice in Wonderland, Frankenstein, Pride and Prejudice, Tom Sawyer, Moby Dick, Sherlock Holmes, Picture of Dorian Gray]

=== TECHNICAL DOCUMENTATION ===
The VXLM model is a decoder-only Transformer language model with a byte-level tokenizer.
It uses GPT-style architecture with causal self-attention, tanh GELU activation, and tied embeddings.
The model predicts the next byte from previous bytes using cross-entropy loss.
Training uses AdamW optimizer with cosine learning rate schedule and gradient clipping.
Checkpoints are saved atomically with optimizer state and RNG state for resumption.
GGUF export supports f32, f16, and q8_0 quantization for llama.cpp compatibility.
The byte tokenizer has 256 tokens, mapping each byte value to a token ID.
Context length is configurable, default 128 for tiny model, 256 for small model.
Weight initialization uses GPT-2 style with residual stream scaling by depth.
The model can be trained on CPU or GPU with automatic device detection.

=== PROGRAMMING CONCEPTS ===
Python is a high-level interpreted programming language with dynamic typing.
It supports multiple paradigms: procedural, object-oriented, and functional.
Key features include automatic memory management, extensive standard library, and readable syntax.
Common data structures: lists, dictionaries, sets, tuples, and strings.
Control flow: if/elif/else, for loops, while loops, try/except/finally.
Functions are first-class objects supporting closures and decorators.
Modules and packages organize code into reusable components.
Virtual environments isolate project dependencies.
Package management with pip and requirements files or pyproject.toml.
Testing with pytest, unittest, or doctest frameworks.
Type hints with mypy for static analysis.
Async programming with asyncio and await syntax.
Context managers with with statements for resource management.
Generators and iterators for memory-efficient sequences.
Decorators for cross-cutting concerns like logging, timing, caching.
"""

ENGLISH_TEXT = """=== Shakespeare Sonnets ===
From fairest creatures we desire increase,
That thereby beauty's rose might never die,
But as the riper should by time decease,
His tender heir might bear his memory:
But thou, contracted to thine own bright eyes,
Feed'st thy light's flame with self-substantial fuel,
Making a famine where abundance lies,
Thy self thy foe, to thy sweet self too cruel.
Thou that art now the world's fresh ornament,
And only herald to the gaudy spring,
Within thine own bud buriest thy content,
And, tender churl, mak'st waste in niggarding.
Pity the world, or else this glutton be,
To eat the world's due, by the grave and thee.

When forty winters shall besiege thy brow,
And dig deep trenches in thy beauty's field,
Thy youth's proud livery, so gazed on now,
Will be a tottered weed of small worth held:
Then being asked, where all thy beauty lies,
Where all the treasure of thy lusty days;
To say, within thine own deep-sunken eyes,
Were an all-eating shame, and thriftless praise.
How much more praise deserved thy beauty's use,
If thou couldst answer 'This fair child of mine
Shall sum my count, and make my old excuse,'
Proving his beauty by succession thine!
This were to be new made when thou art old,
And see thy blood warm when thou feel'st it cold.

=== Alice in Wonderland ===
Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, 'and what is the use of a book,' thought Alice 'without pictures or conversations?'

So she was considering in her own mind (as well as she could, for the hot day made her feel very sleepy and stupid), whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies, when suddenly a White Rabbit with pink eyes ran close by her.

There was nothing so very remarkable in that; nor did Alice think it so very much out of the way to hear the Rabbit say to itself, 'Oh dear! Oh dear! I shall be late!' (when she thought it over afterwards, it occurred to her that she ought to have wondered at this, but at the time it all seemed quite natural); but when the Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then hurried on, Alice started to her feet, for it flashed across her mind that she had never before seen a rabbit with either a waistcoat-pocket, or a watch to take out of it, and burning with curiosity, she ran across the field after it, and fortunately was just in time to see it pop down a large rabbit-hole under the hedge.

In another moment down went Alice after it, never once considering how in the world she was to get out again.

The rabbit-hole went straight on like a tunnel for some way, and then dipped suddenly down, so suddenly that Alice had not a moment to think about stopping herself before she found herself falling down a very deep well.

Either the well was very deep, or she fell very slowly, for she had plenty of time as she went down to look about her and to wonder what was going to happen next. First, she tried to look down and make out what she was coming to, but it was too dark to see anything; then she looked at the sides of the well, and noticed that they were filled with cupboards and book-shelves; here and there she saw maps and pictures hung upon pegs. She took down a jar from one of the shelves as she passed; it was labelled 'ORANGE MARMALADE', but to her great disappointment it was empty: she did not like to drop the jar for fear of killing somebody, so managed to put it into one of the cupboards as she fell past it.

'Well!' thought Alice to herself, 'after such a fall as this, I shall think nothing of tumbling down stairs! How brave they'll all think me at home! Why, I wouldn't say anything about it, even if I fell off the top of the house!' (Which was very likely true.)

=== Frankenstein ===
You will rejoice to hear that no disaster has accompanied the commencement of an enterprise which you have regarded with such evil forebodings. I arrived here yesterday, and my first task is to assure my dear sister of my welfare and increasing confidence in the success of my undertaking.

I am already far north of London, and as I walk in the streets of Petersburgh, I feel a cold northern breeze play upon my cheeks, which braces my nerves and fills me with delight. Do you understand this feeling? This breeze, which has travelled from the regions towards which I am advancing, gives me a foretaste of those icy climes. Inspirited by this wind of promise, my daydreams become more fervent and vivid. I try in vain to be persuaded that the pole is the seat of frost and desolation; it ever presents itself to my imagination as the region of beauty and delight. There, Margaret, the sun is forever visible, its broad disk just skimming the horizon and diffusing a perpetual splendour. There--for with your leave, my sister, I will put some trust in preceding navigators--there snow and frost are banished; and, sailing over a calm sea, we may be wafted to a land surpassing in wonders and in beauty every region hitherto discovered on the habitable globe. Its productions and features may be without example, as the phenomena of the heavenly bodies undoubtedly are in those unexplored solitudes. What may not be expected in a country of eternal light? I may there discover the wondrous power which attracts the needle and may regulate a thousand celestial observations that require only this new perfection to make them practically useful. I shall satiate my ardent curiosity with the sight of a part of the world never before visited by human foot. These are my enticements, and they are sufficient to conquer all fear of danger or death and to induce me to commence this laborious voyage with the joy a child feels when he embarks in a little boat, with his holiday mates, on an expedition of discovery up his native river.

=== Pride and Prejudice ===
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.

However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters.

"My dear Mr. Bennet," said his lady to him one day, "have you heard that Netherfield Park is let at last?"

Mr. Bennet replied that he had not.

"But it is," returned she; "for Mrs. Long has just been here, and she told me all about it."

Mr. Bennet made no answer.

"Do you not want to know who has taken it?" cried his wife impatiently.

"You want to tell me, and I have no objection to hearing it."

This was invitation enough.

"Why, my dear, you must know, Mrs. Long says that Netherfield is taken by a young man of large fortune from the north of England; that he came down on Monday in a chaise and four to see the place, and was so much pleased with it, that he agreed with Mr. Morris immediately; that he will move in before Michaelmas, and some of his servants are to be in the house by the end of next week."

"What is his name?"

"Bingley."

"Is he married or single?"

"Oh! single, my dear, to be sure! A single man of large fortune; four or five thousand a year. What a fine thing for our girls!"

=== Moby Dick ===
Call me Ishmael. Some years ago--never mind how long precisely--having little or no money in my purse, and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of the world. It is a way I have of driving off the spleen and regulating the circulation. Whenever I find myself growing grim about the mouth; whenever it is a damp, drizzly November in my soul; whenever I find myself involuntarily pausing before coffin warehouses, and bringing up the rear of every funeral I meet; and especially whenever my hypos get such an upper hand of me, that it requires a strong moral principle to prevent me from deliberately stepping into the street, and methodically knocking people's hats off--then, I account it high time to get to sea as soon as I can.

=== Sherlock Holmes ===
In the year 1878 I took my degree of Doctor of Medicine of the University of London, and proceeded to Netley to go through the course prescribed for surgeons in the Army. Having completed my studies there, I was duly attached to the Fifth Northumberland Fusiliers as Assistant Surgeon. The regiment was stationed in India at the time, and before I could join it, the second Afghan war had broken out. On landing at Bombay, I learned that my regiment had advanced through the passes to the frontier, and I was compelled to follow it. The campaign brought me great honour and advancement, but with a wound in my shoulder, I was invalided out of the Army, and found myself back in London, with my health somewhat shattered and my capital increased by the gratuity which the Government had given me.

=== Picture of Dorian Gray ===
The studio was filled with the rich odor of roses, and when the light summer wind stirred amidst the trees of the garden, there came through the open window the heavy scent of the lilac, or the more delicate perfume of the pink-flowering thorn.

From the corner of the divan of Persian saddle-bags on which he was lying, smoking, as was his custom, after dinner, he could see the gleam of the honey-sweet and honey-coloured blossoms of the laburnum, whose branches seemed to struggle with the weight of their beauty. He could hear the dull murmur of the bees pushing through the unmown grass, or hear, with that sudden intensity of sound that the wind gives to the movements of the insects, the low hum of a bee, or the flutter of a moth's wings.

=== Technical Documentation ===
The VXLM model is a decoder-only Transformer language model with a byte-level tokenizer.
It uses GPT-style architecture with causal self-attention, tanh GELU activation, and tied embeddings.
The model predicts the next byte from previous bytes using cross-entropy loss.
Training uses AdamW optimizer with cosine learning rate schedule and gradient clipping.
Checkpoints are saved atomically with optimizer state and RNG state for resumption.
GGUF export supports f32, f16, and q8_0 quantization for llama.cpp compatibility.
The byte tokenizer has 256 tokens, mapping each byte value to a token ID.
Context length is configurable, default 128 for tiny model, 256 for small model.
Weight initialization uses GPT-2 style with residual stream scaling by depth.
The model can be trained on CPU or GPU with automatic device detection.

=== Programming Concepts ===
Python is a high-level interpreted programming language with dynamic typing.
It supports multiple paradigms: procedural, object-oriented, and functional.
Key features include automatic memory management, extensive standard library, and readable syntax.
Common data structures: lists, dictionaries, sets, tuples, and strings.
Control flow: if/elif/else, for loops, while loops, try/except/finally.
Functions are first-class objects supporting closures and decorators.
Modules and packages organize code into reusable components.
Virtual environments isolate project dependencies.
Package management with pip and requirements files or pyproject.toml.
Testing with pytest, unittest, or doctest frameworks.
Type hints with mypy for static analysis.
Async programming with asyncio and await syntax.
Context managers with with statements for resource management.
Generators and iterators for memory-efficient sequences.
Decorators for cross-cutting concerns like logging, timing, caching.
"""

KISWAHILI_TEXT = """=== Kiswahili Text - Comprehensive ===
Habari za asubuhi. Jina langu ni VXLM. Ninafundisha lugha.
Kiswahili ni lugha ya watu wengi nchini Tanzania, Kenya, Uganda, na nchi zingine za Afrika Mashariki.
Ni lugha rasmi ya Shirikisho la Afrika Mashariki na Chama cha Mataifa.
Mtu anayejua Kiswahili anaweza kuongea na watu wengi katika eneo hili.

Asubuhi hii niliamka mapema. Nilipiga chai na nilikula mkate.
Baadaye nikaenda kazini. Barabara ilikuwa na watu wengi.
Gari lilianzisha kelele kubwa. Nilikosa basi kwa sababu imekuwa mzito.
Niliamka kwa basi la pili. Nilifika kazini kwa wakati.

Shule ya msingi ina wanafunzi wengi. Walimu wanafanya kazi bidii.
Watoto wanapenda kusoma vitabu. Vitabu vina picha nyingi na rangi.
Mwalimu anafundisha hesabu, sayansi, na lugha.
Wanafunzi wanauliza maswali mengi. Wana hamu ya kujifunza.

Jijini Dar es Salaam kuna watu wengi sana. Magari mengi yanapita barabarani.
Duka la vitabu lina vitabu vya Kiswahili na Kiingereza.
Watu wanakula chakula cha jioni kwa pamoja. Ugali na samaki ni chakula kitamu.
Usiku unakuwa mweupe kwa sababu ya mwezi na nyota.

Krismasi na Sikukuu ya Pasaka ni sikukuu muhimu.
Watu hukujiana na kutoa zawadi. Watoto wanafuraha sana.
Kanisa na msikiti huwa wamejazwa na watu.
Amani na upendo huongoza shughuli zote.

Teknolojia inabadilika kila siku. Simu za rununu zinaweza kufanya mambo mengi.
Intaneti imehamasisha uwanja wa elimu na biashara.
Watu wanaweza kusoma habari kutoka duniani kote.
VXLM inajaribu kujifunza lugha hizi zote.

Afya ni mali. Tupatie maji safi na chakula cha afya.
Hospitali zinahitaji dawa na madaktari wengi.
Wagonjwa wanalazimika kupata matibabu haraka.
Uzazi salama ni haki ya kila mama na mtoto.

Mazingira yanatuhitaji. Tunapaswa kutunza miti na maji.
Uchafuzi unavuruga afya yetu. Tunapaswa kupiga kazi pamoja.
Mali ya umwagiliaji inapaswa kuhifadhiwa.
Generations ijayo itahitaji ardhi safu na hewa safi.

Elimu ni ufunguo wa maisha. Kila mtoto anastahili kusoma.
Serikali inafanya juhudi kuwa na shule nyingi.
Wazazi wanalazimika kuwasilisha watoto wao shuleni.
Ujuzi na ufundi ni muhimu kama elimu ya kitaalamu.

Utalii unaleta pesa nchi. Wageni wanafurahia kufanya safari.
Ngorongoro, Serengeti, na Kilimanjaro ni maeneo maarufu.
Wanyamapori wanaishi salama kwa ulinzi wa serikali.
Watu wanahitaji kuwa na ustahiki kwa mazingira.

Historia yetu ina hadithi nyingi. Wazee wetu walipigania uhuru.
Siku ya Uhuru ni tarehe 9 Desemba kila mwaka.
Tunasikitika kwa waliokufa na kushukuru walioishi.
Amani ni mkulima wa maendeleo.

Sasa ninaelewa Kiswahili kidogo. Nitakusudia kuendelea kusoma.
Nitapenda kuongea na watu wote bila lugha kuwa kizuizi.
Luiga ni nguzo ya utamaduni na utambulisho.
Tuzidane na elimu kila siku.

=== Methali za Kiswahili ===
Haraka haraka haina baraka. Pole pole ndio mwendo.
Asiyefunzwa na mamae hufunzwa na ulimwengu.
Akili ni mali. Mwenye akili haachi.
Mcheza kwao hutunzwana na jirani.
Samaki mkunje angali mbichi.
Usipoziba ufa utajenga ukuta.
Mwenda pole hajikwai.
Kidole kimoja hakivunji chawa.
Umoja ni nguvu, utengano ni udhaifu.
Penye nia pana njia.

=== Hadithi Fupi za Kiswahili ===
Pale zamani kuna mtu mmoja aliyetajwa Simba. Simba alikuwa mfalme wa pori.
Siku moja Simba alilala chini ya mti mrefu. Panya mdogo akamwendea na akamwendea juu yake.
Simba akamwamkia na akamshika kwenye mkono wake. Panya alilia msikitika.
"Naomba uninondoe, na nitakusaidia siku nyingine," panya alisema.
Simba akacheka na akamwacha panya. Panya akatoroka akishukuru.

Siku nyingine Simba alipigwa na wavu wa wadudu. Alikuwa uliowekwa kwenye mtambo.
Alilia msikitika. Panya alisikia kielekezo na akawapo.
Panya akakata wavu kwa meno yake. Simba akawacha huru.
Simba akamshukuru panya. "Ulinidhirisha, rafiki mdogo," Simba alisema.
Mara baada ya hapo wakaawa rafiki. Waliishi pamoja kwa amani.

=== Kiswahili Grammar Examples ===
Nina: I have. Nina kitabu. I have a book.
Una: You have. Una kalamu. You have a pen.
Ana: He/She has. Ana gari. He has a car.
Tuna: We have. Tuna nyumba. We have a house.
Mna: You (plural) have. Mna simu. You have phones.
Wana: They have. Wana watoto. They have children.

Ninaenda: I go. Ninaenda shuleni. I go to school.
Unaenda: You go. Unaenda sokoni. You go to market.
Anaenda: He/She goes. Anaenda kazini. He goes to work.
Tunaenda: We go. Tunaenda uwanjani. We go to the field.
Mnaenda: You (plural) go. Mnaenda bibiliani. You go to church.
Wanaenda: They go. Wanaenda bustanini. They go to the garden.

Nilikuwa: I was. Nilikuwa nyumbani. I was at home.
Ulikuwa: You were. Ulikuwa hapa. You were here.
Alikuwa: He/She was. Alikuwa kazini. He was at work.
Tulikuwa: We were. Tulikuwa pamoja. We were together.
Mlikuwa: You (plural) were. Mlikuwa wengi. You were many.
Walikua: They were. Walikua wanafuraha. They were happy.

Nitakuwa: I will be. Nitakuwa hapa kesho. I will be here tomorrow.
Utakuwa: You will be. Utakuwa tayari. You will be ready.
Atakuwa: He/She will be. Atakuwa mwalimu. He will be a teacher.
Tutakuwa: We will be. Tutakuwa wazazi. We will be parents.
Mtatakuwa: You (plural) will be. Mtatakuwa maafisa. You will be officers.
Watatakuwa: They will be. Watatakuwa wafanyabiashara. They will be traders.

=== Kiswahili Vocabulary - Numbers ===
Moja - one. Mbili - two. Tatu - three. Nne - four. Tano - five.
Sita - six. Saba - seven. Nane - eight. Tisa - nine. Kumi - ten.
Kumi na moja - eleven. Kumi na mbili - twelve. Ishirini - twenty.
Thelathini - thirty. Arobaini - forty. Hamsini - fifty.
Sitini - sixty. Sabini - seventy. Themanini - eighty. Tisini - ninety.
Mia - one hundred. Elf - one thousand.

=== Kiswahili Vocabulary - Family ===
Baba - father. Mama - mother. Kaka - brother. Dada - sister.
Mzee - old man/grandfather. Bibi - grandmother.
Mtoto - child. Watoto - children.
Mke - wife. Mume - husband.
Rafiki - friend. Jirani - neighbor.

=== Kiswahili Vocabulary - Common Verbs ===
Kula - to eat. Kunywa - to drink. Kulala - to sleep.
Kuamka - to wake up. Kuenda - to go. Kurudi - to return.
Kusoma - to read/study. Kuandika - to write. Kuongea - to speak.
Kucheza - to play. Kufanya kazi - to work. Kujifunza - to learn.
Kupenda - to love/like. Kuchukua - to take. Kutoa - to give.
Kuweka - to put. Kuona - to see. Kusikia - to hear.
Kufikiri - to think. Kujua - to know. Kukumbuka - to remember.
"""

def main():
    all_text = []
    
    # Add Vexnova Labs content (high priority - repeat more)
    for i in range(5):
        all_text.append(f"=== VEXNOVA LABS Corpus Pass {i+1} ===\n{VEXNOVA_CONTENT}")
    
    # Add English text (repeated for more data)
    english = ENGLISH_TEXT
    for i in range(8):  # Repeat 8x for more training data
        all_text.append(f"=== English Corpus Pass {i+1} ===\n{english}")
    
    # Add Kiswahili text (repeated for more data)
    kiswahili = KISWAHILI_TEXT
    for i in range(8):  # Repeat 8x
        all_text.append(f"=== Kiswahili Corpus Pass {i+1} ===\n{kiswahili}")
    
    # Combine all
    combined = "\n\n".join(all_text)
    
    # Write
    OUTPUT.write_text(combined, encoding='utf-8')
    total_bytes = len(combined.encode('utf-8'))
    print(f"\nWritten {len(combined):,} chars ({total_bytes/1024/1024:.1f} MB) to {OUTPUT}")
    print(f"Estimated tokens (bytes): ~{total_bytes:,}")

if __name__ == "__main__":
    main()