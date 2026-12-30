# Agentic

A good test before you write anything down for Claude:

- Could it find this by reading the code?
- Would it actually go and look?

If both are yes, leave it out.

## CLAUDE.md

Keep `CLAUDE.md` short.

Claude Code loads `CLAUDE.md` into every session, which means every line in it takes a little of Claude’s attention on every task, whether it’s relevant or not. That’s why the file works best when it only holds what Claude couldn’t work out from the code itself.

To confirm the file loaded, run `/context all` in a new session with **Remote Control** off. Look for `CLAUDE.md` in the Memory files list.

You don’t have to write the file from scratch: `/init` generates a starting version from your codebase. From there the work is mostly removing lines. The memory guide recommends staying under 200.

Your personal preferences go in `CLAUDE.local.md` instead of `CLAUDE.md`, and you add that file to .gitignore so it stays out of the repo.

Create this file and add instructions that apply to anyone working on the project: 
- build and test commands
- coding standards
- architectural decisions
- naming conventions, and common workflows

Practical:
- Bad: Describe your architecture and file layout in `CLAUDE.md`
- Good: Claude reads the repo itself. Only write down what isn’t in there.

## Skills

A more capable model knows more about engineering, but not how your team does a release, what your incident runbook says, or how you want API docs written. That kind of knowledge goes in a skill: a procedure or a piece of team knowledge saved at `.claude/skills/<name>/SKILL.md`.

For a workflow with side effects, like actually cutting that release, add `disable-model-invocation: true`. 

## SPEC.md

When you don’t know exactly what you want yet, you don’t have to work it all out before you prompt. Ask Claude to interview you instead.

Once SPEC.md exists, start a fresh session to build from it, so the build begins with a clean context and a written definition of done. 

## Rules

If a rule only matters in one part of the codebase, put it in .claude/rules/ with a paths: filter so it only loads when Claude is actually working there.

```
---
paths:
  - "src/api/**/*.ts"
---
- Validate request bodies with the zod schemas in src/api/schemas/, don't hand-roll checks
- Every new endpoint needs an entry in openapi.yaml, CI fails without it
```

## MCP

Connect the tools Claude needs

```
claude mcp add --transport http notion https://mcp.notion.com/mcp
```

## Hooks

Hooks run something of yours at fixed points in Claude’s loop: before or after a tool call, when Claude tries to stop, when a session starts, and so on. That something can be:

The Stop hook version of the typecheck rule is a few lines in `.claude/settings.json`. 

```
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          { "type": "command", "command": "pnpm tsc --noEmit 1>&2 || exit 2" }
        ]
      }
    ]
  }
}
```

Here’s the formatter rule as a PostToolUse hook. It runs after every Edit or Write, and whether Claude remembers the rule no longer matters, because Claude isn’t the one running it:
```
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [
          { "type": "command", "command": "f=$(jq -r '.tool_input.file_path') && npx prettier --write --ignore-unknown \"$f\"" }
        ]
      }
    ]
  }
}
```

## Rule

Permission rules decide what Claude is allowed to run, read, and fetch.


`.claude/settings.local.json` and `~/.claude/settings.json` are yours alone. When you select Yes, and don’t ask again for a command, Claude Code saves that rule to the local file.
`.claude/settings.json` and the hooks in it belong to the repo.


An example in `.claude/settings.json`:
```
{
  "permissions": {
    "allow": ["Bash(pnpm tsc --noEmit)"],
    "ask": ["Bash(git push *)"],
    "deny": ["Read(./.env)", "Read(./.env.local)", "Read(./secrets/**)"]
  }
}
```

## Subagents

Reviewer is one short file, .claude/agents/reviewer.md:

```
---
name: reviewer
description: Reviews changed files against the spec they were built from. Use after implementing a feature, before opening the PR.
tools: Read, Grep, Glob
---
You're reviewing code you didn't write. Compare the changed files against the spec you're given,
check that every requirement is implemented and the listed edge cases have tests,
and report only the gaps that affect correctness. Skip style.
```

## Keep cost and context down

- `/usage`
- `/clear <session-name>`
- `/compact <keep the API changes and the test commands>`

## Start runs on a schedule or an event

```
/loop 15m check CI on this branch, and if it's red pull the failing job's log, fix it and push
```

For anything that should happen while your laptop is closed, `/schedule` in the CLI sets up a cloud scheduled task that runs on a timer. It needs a claude.ai login rather than an API key. You can add a GitHub-event trigger by asking Claude, or an API trigger at claude.ai/code/routines.


## Run sessions in parallel

```
 claude -w feature-auth starts a session in a new worktree
 ```

 A worktree is a fresh checkout, which means gitignored files like `.env` aren’t there and dependencies aren’t installed. For the first, list the gitignored files you need in a `.worktreeinclude` at the repo root (same syntax as .gitignore) and Claude Code copies them into every worktree it creates:

 ```
.env
.env.local
config/dev-credentials.json
 ```

For one big mechanical change across many files, `/batch migrate every handler to the v2 response` helpers splits the work into 5 to 30 units and shows you the plan. Once you approve it, each unit gets its own worktree and opens a PR or reports what happened. From your shell, `claude agents` (still a research preview) gives you one screen for your background sessions.


## Dynamic workflows

Dynamic workflows orchestrate many subagents from a script Claude writes and you can rerun. Use them for codebase audits, large migrations, and cross-checked research.

`.claude/workflows/` in your project.

Here is the shape of a small one so you can recognize what Claude generated:

```
export const meta = {
  name: 'audit-routes',
  description: 'Audit every route handler for missing auth checks',
}

const found = await agent('List every .ts file under src/routes/.', {
  schema: { type: 'object', required: ['files'], properties: { files: { type: 'array', items: { type: 'string' } } } },
})

const audits = await pipeline(found.files, file =>
  agent(`Audit ${file} for missing authentication checks.`, { label: file }),
)

return audits.filter(Boolean)
```

## Refeneces

- https://code.claude.com/docs/en/best-practices#let-claude-run-without-you
- https://code.claude.com/docs/en/features-overview