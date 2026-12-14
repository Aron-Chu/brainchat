Hosted-model JSON format reminder:
- Reply with strict JSON only (no prose or markdown outside the JSON object).
- Top-level keys must be exact question keys ("doing", "aimed_at", "feeling", "tone").
- Each key maps to {"value": <value_or_null>, "not_sure": [<reasons>]}.
- "doing".value is a non-empty list of allowed strings or null; every other question's value is one allowed string or null. Never set both value and not_sure on the same question.
