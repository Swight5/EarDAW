# agent_packet

Writes the same description of a recording that an agent gets from `get_context_packet`, to paste into a chat or to keep.

```bash
stemsight export song.stemsight --format agent_packet -o packet --set max_tokens=2000
```

- `context.md` is the text. `context.json` has the same text with the budget, the estimated tokens and what was included.
- **`max_tokens`** is the budget, 4000 if you say nothing. It can be between 600 and 200000.
- The number of tokens is an estimate on the high side, because there is no public tokenizer for current Claude models.
- What was said stands between two marks that tell the agent to treat it as data. Leave them in when you paste the text.
