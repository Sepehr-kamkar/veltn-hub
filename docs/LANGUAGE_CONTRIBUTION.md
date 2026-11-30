# Adding a New Language to Veltn-Core

Adding a new UI language requires **only one JSON file**:

1. Create `locales/<bcp47>.json` (e.g. `locales/sw.json` or `locales/es-MX.json`) with `meta` (`code`, `name`, `native_name`, `script`, `dir`, `plural_rule`, `number_format`, `date_format`, `calendar`, `fallbacks`) and `strings`.
2. Missing keys automatically fall back along `fallbacks -> en` so the UI never breaks.
3. Optionally auto-fill missing keys via a local model: `python3 scripts/translate_locales.py --locale <bcp47> --endpoint http://127.0.0.1:8787/v1/chat/completions`.
4. Verify with `python3 benchmarks/multilingual/run_eval.py`.
