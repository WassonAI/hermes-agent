# Tool routing: ScaleDown tool-call model vs a Jev router

Asks two cheap models to pick the first Hermes tool for 30 everyday requests.

- **ScaleDown** (`scaledown/toolcall`, Vercel AI Gateway) gets the real Hermes tool
  schemas and writes a full tool call: name and arguments. It never returns text.
- **Jev** (`~typesafe/jev-latest`, OpenRouter Decisions API) can't write arguments.
  It answers one yes/no question per tool and the most likely tool wins. In Hermes
  this would mean Jev picks the tool and another model fills in the arguments.

They are not like-for-like, so the score is split: "right tool" for both, and
"arguments usable" (parses, has the schema's required fields) for ScaleDown only.
Add `--reference-model <gateway id>` to run a normal model the same way as ScaleDown.

## Run it

Needs a key for each service, set by whoever runs it:

```bash
export AI_GATEWAY_API_KEY=...   # Vercel AI Gateway, for scaledown and --reference-model
export OPENROUTER_API_KEY=...   # OpenRouter, for jev
python -m evals.tool_routing.runner --out evals/tool_routing/results/run.json
```

`--arms scaledown` or `--arms jev` runs one side. `--fake` checks the plumbing with no
keys or network.

## What goes out

Only the made-up requests in `cases.py` and the Hermes tool schemas. No company data.
Vercel lists ScaleDown with no zero-data-retention and no promise against training on
prompts, and Jev's retention isn't stated, so keep real customer text out of both
until that's settled.

## Cost

ScaleDown toolcall is listed free. Jev is listed at about $0.04 per million input
tokens. A full run is roughly 30 requests per arm.
