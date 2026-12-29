## What does this change, and why?

<!-- One or two sentences. Closes #123 -->

## How do you know that it works?

<!-- The command you ran and what it said, or a picture for the studio. -->

## Checklist

- [ ] There is a test that fails without this change
- [ ] `uv run pytest tests/unit plugins -n auto` and `uv run ruff check src tests plugins tools scripts conftest.py` pass
- [ ] Nothing in the audio is dropped silently: what can't be explained is still listed as unexplained
- [ ] New libraries and models are listed in `THIRD_PARTY_LICENSES.md` with their license
- [ ] If I changed `ui/`, I ran `npm run build` there and committed `src/stemsight/studio/static`

Not sure about one of these? Open the pull request anyway and ask.
