# Contributing

How we work together on **Trend-Conditioned Fashion Retrieval** (DD2430). Read this once, then follow it for every change.

## The short version

1. Every piece of work starts as an **issue**.
2. Create a branch named `<type>/<issue>-<short-description>` from an up-to-date `main`.
3. Commit with clear messages (`feat: ...`, `fix: ...`).
4. Open a **pull request** that says `Closes #<number>`.
5. Get **one approval** from a teammate, then merge.
6. Nobody pushes directly to `main`.

---

## 1. Issues

Create an issue before starting any work that takes more than a few minutes. Issues are how we know who is doing what, and they make the report easier to write later.

**Title:** short and action-oriented, starting with a verb.
- ✅ `Set up shared data storage on GCP (Cloud Storage + BigQuery)`
- ✅ `Fix Baseline trend ID in annotation output`
- ❌ `data stuff`

**Description:** use this template.

```markdown
## Goal
What should be true when this is done, and why it matters.

## Tasks
- [ ] Step 1
- [ ] Step 2

## Blocked by
- #<issue> (if any)

## Definition of done
How a reviewer can tell the issue is finished.
```

**Assignee:** assign yourself when you start. One owner per issue. If an issue is too big for one person, split it.

## 2. Branches

- `main` is always working. Code on `main` should run and the tests should pass.
- Each issue gets its own branch, named `<type>/<issue>-<short-description>`. The type is the same as for commits (see below), and the issue number makes it easy to find the related issue:

```bash
git checkout main
git pull
git checkout -b feat/12-gcp-data-storage
```

More examples: `fix/21-baseline-trend-id`, `docs/22-contributing-guide`.

- Keep branches short-lived. Aim to merge within a few days, so branches don't drift far from `main`.
- If `main` moves while you work, bring the changes in before opening the PR:

```bash
git fetch origin
git merge origin/main     # or: git rebase origin/main, if you're comfortable with it
```

## 3. Commits

We use [Conventional Commits](https://www.conventionalcommits.org/): `type(scope): description`.

| Type | When |
|---|---|
| `feat` | New functionality |
| `fix` | Bug fix |
| `refactor` | Code change that doesn't change behaviour |
| `test` | Adding or updating tests |
| `docs` | Documentation only |
| `chore` | Dependencies, config, cleanup |

Scope is optional and names the area, e.g. `pipeline`, `annotation`, `model`, `eval`, `sql`.

```
feat(annotation): add Gemini batch labelling script
fix(pipeline): fill Baseline trend ID for unmatched articles
docs: add BigQuery setup to README
```

Commit small, logical steps rather than one giant commit at the end.

## 4. Pull requests

**Title:** same format as a commit message, e.g. `feat(sql): add shared train/val/test split`.

**Description:**

```markdown
Closes #<issue>

## What
Short summary of the change.

## How to test
Commands a reviewer can run to check it works.

## Notes
Anything the reviewer should know: open questions, follow-ups, trade-offs.
```

`Closes #12` automatically closes the issue when the PR is merged.

**Before requesting review, check that:**
- [ ] The code runs from a fresh clone, following the README
- [ ] New dependencies are added to `requirements.txt`
- [ ] Tests pass (`pytest`)
- [ ] No data files, credentials or large outputs are committed (see below)
- [ ] The README is updated if setup or usage changed

## 5. Reviews

- Every PR needs **one approval** from someone other than the author before merging.
- Try to review within **one/two working day**. If you can't, say so in the PR.
- Use **Request changes** only for things that must be fixed before merging (bugs, broken setup, wrong results). Mark smaller points as suggestions or non-blocking.
- Prefer GitHub's suggestion feature for small fixes, so the author can apply them with one click.
- Be specific.
- The **author** merges once approved, using **Squash and merge**, and deletes the branch afterwards.

## 6. Data, secrets and large files

- **Never commit data.** CSVs, images, embeddings (`.npy`), model checkpoints and Parquet files go in the shared GCP bucket, not Git. Keep them in `.gitignore`.
- **Never commit credentials.** That includes `kaggle.json`, GCP service account keys and `.env` files.


## 7. GCP etiquette

- **Stop your VM when you're done.** A GPU left running overnight wastes credits for the whole group.
- Name resources with your name or the issue number, e.g. `vm-erik-issue12`, so we know whose they are.
- Post in Slack (`#development`) before starting anything expensive (a large Gemini batch job, a long training run).


## Questions

Ask in Slack (`#development`). If something here doesn't work for us, open an issue labelled `docs` and propose a change.
