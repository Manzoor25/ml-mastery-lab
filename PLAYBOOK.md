# Daily AI project playbook

## Choose

- Read BACKLOG.md, LOG.md and the project table first. Don't repeat a problem or build the same type two days in a row.
- Pick something that can be finished well in one session. Small and complete beats big and broken.
- Start from a decision a real person has to make, not from a tool. Skip tutorial staples such as Titanic, Iris or a generic chatbot.

## Build

- Write clean, typed, modular code with pinned dependencies and automated tests.
- Use public data whose license allows it, or synthetic data clearly labeled as synthetic.
- It must run locally with no paid keys. If it uses an LLM, include a free local or mock mode, and label any results produced in mock mode.
- Add Docker, an API or a simple interface only when it helps the user.

## Evaluate

- Compare against a simple baseline on held-out data or labeled test cases.
- Report real numbers from code you actually ran, and save the raw output in results/.
- Show at least one failure and explain it. Never hide misses or tune on the test set.

## Document

Each project's README.md covers:

- The problem, who has it and why it matters
- How it works, with a Mermaid diagram
- Setup and run commands, tested from a clean environment
- Results against the baseline
- Limitations, and what production use would require
- Other real-world situations where the same approach applies

## Also create

- A site page telling the story in plain English for a non-technical reader
- linkedin.md: a draft post under 200 words, for me to review and post myself
- resume.md: two bullets using only verified results

## Check before publishing

- Fresh install works, tests pass and the documented commands run.
- Every number in the text matches the saved results.
- No secrets, personal data or broken links. Run a secret scan.
- If a check fails, fix it. If you can't fix it in this session, mark the project "In progress", record why in LOG.md, and finish it on the next run before starting a new one.

## Publish

- Make meaningful commits to the default branch using my existing commit identity.
- Update the project table, site, BACKLOG.md and LOG.md. Add new ideas when the backlog drops below 10.
- Confirm that the push, the workflow and the live page all succeeded.

## Never

- Invent results, users, customers or deployments. Call these prototypes.
- Backdate commits or make empty ones to fill the contribution graph.
- Use anything from my employer or clients, or anything related to classified or government work I've done.
- Go over the spend limit, change my other repos, or post to social media.

## Quality example

Match this level of specificity and honesty, not its topic: a Python/FastAPI service that reviews airline disruption decisions. It was tested on 42 labeled synthetic cases, got 41 exactly right, handled all 17 required abstentions correctly and passed 30 automated tests. The one miss was left visible, and it was described as a prototype evaluation, not a live deployment.

## Repository conventions for dated projects

- Use the current date in America/Los_Angeles and the folder `projects/YYYY-MM-DD-short-name/`.
- Keep each project self-contained. Provide `requirements.txt`, `tests/` runnable by `python -m unittest discover -s tests -v`, and raw outputs in `results/`.
- Prefer Python, FastAPI and Docker, but use an API or container only when it helps someone use the prototype. No paid API or cloud spend.
- Keep the curriculum separate. Add a row to the dated-project table in [README.md](README.md), a story and index link in [docs/](docs/), and a run record in [LOG.md](LOG.md). Mark the chosen idea in [BACKLOG.md](BACKLOG.md).
- Verify the new links and live Pages deployment against the pushed revision. Treat validation failures and site deployment delays as unverified, not as success.
