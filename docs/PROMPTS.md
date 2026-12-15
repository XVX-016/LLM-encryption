# PROMPTS (paste one per session; start each session with /new to reset context)

## P0 Skeleton (first session)
Read AGENTS.md. Create the folder layout from the "Layout" line in docs/SPEC.md as empty directories, a .gitignore that excludes keys, .env, checkpoints, build/ and results/raw/*.tmp, and a Makefile with TODO targets (build, test, bench, reproduce). Install nothing. List what you created in at most 5 lines.

## P1 Related work (M0.1)
Task T0.1 only. Use web search and fetch, not memory. For each seed row in docs/related_work.md, fetch the paper page and fill the columns. Copy numbers exactly with units. If a field is not on the page, write "not stated". Put the URL you fetched in the last column. If you cannot fetch a source, write "could not fetch". Do not add rows without telling me.

## P2 Generic task prompt
Read docs/STATUS.md and the block for <task id> in docs/TASKS.md only. Write the reference test first, then implement, then run it. Stop when the acceptance check passes. Show only the changed code and the real test output. Update docs/STATUS.md and commit.

## P3 Verification prompt (use after any answer that makes factual claims)
List every claim in your last answer that you did not verify with a tool call this session. Mark each UNVERIFIED and say how it could be checked.

## P4 Review prompt (every few commits)
Audit the last 5 commits against AGENTS.md. Report: any result number not produced by a logged run, any new dependency, any edit to eval/ or tests/reference/, any hand-written crypto. Do not fix anything; just list findings.

## P5 Resume
Read docs/STATUS.md and continue with the Next line. One task only.

## Free-tier habits
- /new for every task (fresh context is the biggest token saver); /history only if you need an old thread.
- Attach only needed files with @path instead of letting the agent explore.
- Ask for a plan in 5 lines before code on anything touching more than 2 files.
- Freebuff is ad-supported and its privacy policy allows advertising-related processing, so never paste keys, secrets, or private data.
