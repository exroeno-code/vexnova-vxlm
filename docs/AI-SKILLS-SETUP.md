# VEXNOVA skills setup for VXLM

## Source of truth

The canonical skills archive is https://github.com/exroeno-code/AI-skills-vexnovalabs on `main`. At the time these project instructions were added, the live index contained 284 `SKILL.md` links and the complete recursive Git tree contained 284 `SKILL.md` files (`truncated=false`); re-count before quoting this in future work.

Keep the archive connected or otherwise accessible to the target AI environment. Use it as a searchable catalogue and read the selected skill bodies when needed. Do not load all skill bodies into every conversation.

## Project instruction files

- `AGENTS.md`: repository-wide agent instructions.
- `CHATGPT.md`: ChatGPT Project adapter. Add its contents to this VXLM Project's Project instructions to apply to chats in that Project.
- `MANUS.md`: Manus workspace adapter.
- `skills/vexnova-skills-first/SKILL.md`: reusable portable workflow skill.

## Manus setup

The VEXNOVA archive is a monorepo: each of its skill packages is in a separate directory containing a `SKILL.md`. The monorepo root does not contain a root-level `SKILL.md`; do not try to import the repo root as one giant Skill.

1. Connect the VEXNOVA skills archive to the Manus workspace so it can read the current policy, index, and skill files.
2. In Manus, open **Skills → + Add → Upload a skill** and upload the standalone `vexnova-skills-first.skill` package, or use **Import from GitHub** for a separate public repository that has a root-level `SKILL.md`.
3. Add the imported `vexnova-skills-first` Skill to the VXLM project's Skills library.
4. Load this repository's `MANUS.md` into the target Manus workspace/agent's persistent instructions.
5. Import any other archive skill packages individually only when they are needed and after checking their supporting files, provenance, license, and dependencies. The archive's external-import notes document incomplete upstream packages and special license restrictions.

Official Manus guide: https://help.manus.im/en/articles/14753565-how-to-share-and-use-skills-in-manus

## ChatGPT setup

Add the contents of `CHATGPT.md` to the **Project instructions** for the ChatGPT Project used for VXLM. This applies the workflow to chats in that Project when the instructions are loaded. It does not change account-wide instructions or unrelated projects/chats. A global rule requires the user to update ChatGPT's account-level custom instructions separately; this repository cannot do that.

## Why not install all 284 as active skills?

The archive should remain available as a source catalogue, but agents should activate only task-relevant skills. The policy explicitly requires selective loading of full skill bodies. Some imported skills are reference-only, depend on missing upstream runtimes or assets, or carry license restrictions. Review each package before importing or enabling it; never assume a present `SKILL.md` means the workflow is fully installed or safe to execute.

## Verification and truthful status

A file committed to GitHub is not proof that a platform has imported it. Confirm the Skill appears in the Manus Skills library and in the VXLM Project Skills list before reporting installation. Confirm the ChatGPT Project instructions were saved before reporting activation. Never claim either step was completed from repository changes alone.
