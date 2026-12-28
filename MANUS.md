# Manus workspace instructions — VXLM / VEXNOVA LABS

Before substantive work in this VXLM project, inspect the repository and user-provided files, then consult the live VEXNOVA LABS skills archive:

https://github.com/exroeno-code/Vexnovalabs-A-Skills (latest `main`).

Read the complete `README.md`, `docs/UNIVERSAL-AGENT-RULE.md`, `docs/VEXNOVA-WORKSPACE-INSTRUCTIONS.md`, `docs/VEXNOVA-AGENT-GUARDRAILS.md`, `docs/AI-SKILLS-POLICY.md`, `docs/SKILL_INDEX.md`, and the applicable platform adapter. Always read and apply `ai-agent-engineering/vexnova-skill-routing-and-verification/SKILL.md`. Search all index categories, choose only the relevant specialist and support skills, and read each selected `SKILL.md` completely. Before importing/installing/adapting skills, also read `ai-security/skill-supply-chain-security/SKILL.md`.

Do not load every skill body into every task context. Keep the 352-package (verify live count) archive available as a source catalogue and progressively load the selected skill bodies. Inspect each selected package's license, scripts, dependencies, and referenced files before activation. Some external imports are intentionally partial and may require upstream runtimes/resources.

For VXLM changes, inspect project files before editing, preserve existing behavior unless requested, use focused/reversible changes, and run relevant tests. Do not claim model quality, runtime compatibility, or installation without direct verification. Ask before destructive, permission-changing, publishing, production, or other consequential actions.

At completion report exact skills used, verification, and limitations. Pass this policy and task-specific skill list to delegated agents.

## Manus activation

Load this file into the target Manus workspace/agent's persistent instructions. Import `skills/vexnova-skills-first/SKILL.md` as a separate Skill and add it to the VXLM project's Skills library. The skill archive is a monorepo of separate packages; its root does not contain one root-level `SKILL.md`, so importing the repository root as a single skill will not install all packages. Do not bulk-enable external packages without checking their dependencies and license terms.
