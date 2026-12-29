# Maintaining StemSight

| Maintainer | Looks after |
|---|---|
| [@GITHUB_USERNAME](https://github.com/GITHUB_USERNAME) | Everything |

Do you want to be on this list? Two or three good pull requests and some kind reviews are enough to ask.

## What we promise

- **Every pull request gets an answer from a person within 24 hours.** That is not always a full review. "Great, I'll look on Saturday" is an answer.
- **Every new issue gets a label or a question within two days.**
- **Whoever can't keep this says so.** If you are away, write it at the top of the pinned issue, with the date you are back.

## How to review

1. **Start with something true and good about the change.** Then say what must happen before it can be merged.
2. **Run it.** `gh pr checkout NUMBER`, then the command from the description.
3. **Mark what matters.** Write "must" or "optional" in front of each remark. Optional remarks never block a merge.
4. **Fix small things yourself.** For a typo, a missing line in the docs or a lint error, push to the branch and say thank you.
5. **Ask before you refuse.** "What did you want to reach with this?" often finds a way that fits.
6. **If the answer is no, give the reason and a next step,** within the same day.

A change can be merged when these hold:

- CI is green, and a test fails without the change
- The rules in [CLAUDE.md](CLAUDE.md#rules-that-must-hold) hold, above all that nothing is dropped silently
- New libraries and models are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- The pull request has one of the labels `bug`, `enhancement`, `plugin`, `documentation` or `breaking`, because the release notes are sorted by them

For somebody's first pull request, add them to `.all-contributorsrc` and the README, and suggest a next issue.

CI runs on the code of strangers. For a first pull request, look at changes to `.github/`, `.devcontainer/`, `conftest.py` and dependencies before you approve the run.

## Making a release

1. Set the version in `pyproject.toml`, run `uv lock`, and merge that.
2. Tag it and push the tag, for example `v0.1.0`. The tag must match the version, or the release stops.
3. GitHub builds both archives, checks them, and prepares a **draft** with notes that name every contributor.
4. Read the draft, add two sentences on top about what is new, and publish it.
