# Public synthetic continuation prompts — frozen v1

Both sets were independently authored and frozen before any model runs on these prompts. No tuning or selection based on model outputs. These are original synthetic prefixes, not sampled benchmark or private text. There are no solutions or reference completions.

Each UTF-8 JSONL file contains 30 records with string fields `id` and `prompt`. Feed the decoded prompt verbatim as a raw continuation prefix, preserving trailing newlines; do not add chat formatting. The design target was roughly 10–40 tokens, not a tokenizer-specific guarantee. Keep this version unchanged for comparisons.

- `code.jsonl`: English comments and unfinished code across programming, query, shell and stylesheet languages.
- `multilingual.jsonl`: one unfinished passage per language. In ID order: Spanish, French, German, Portuguese, Italian, Dutch, Swedish, Finnish, Polish, Czech, Hungarian, Romanian, Greek, Russian, Ukrainian, Turkish, Arabic, Hebrew, Persian, Hindi, Bengali, Japanese, Korean, Mandarin Chinese (simplified), Vietnamese, Indonesian, Thai, Swahili, Filipino, Welsh.

Frozen SHA-256 digests:

```text
7c45086b2cee1bbf255657e2c71ab615890e838ab3e5dbcdf508e68bd9c1cdfd  code.jsonl
c0e3ca75b1c1ca7e2a3cf383c71635d40bf673d3a86d82757c0951f1b6fb053c  multilingual.jsonl
```
