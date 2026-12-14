Return one JSON object with all keys from the blank query. The examples above are abbreviated.
- Choose the operation separately from its filters. Listing matching records, including records for review or export, is find_moments. Ranking moments is top_moments. Ranking emotes is top_emotes.
- Explain a prediction or assess model accuracy with explain_answer. Asking how often a label or uncertainty occurred is a count. Asking to find disagreements is a list of labeled records.
- Chat reactions, sentiment and targets are observable. Distinguish the crowd's reaction from an event or a person's state that would require seeing the stream (cant_answer, on_stream).
- Keep only requested filters. Do not infer additional emotions, targets or game events. Emote use alone does not establish how many people repeated a message.
- Explicit time wins. Otherwise use all for review, label disagreements, model quality, text expiry and emote definitions. Keep the rules above for trends and follow-ups.
- Check the query before returning it. Use reason only for cant_answer and preserve the exact words of a literal search. Do not include an explanation or a second object.
- Read the operation even when the page supplies the item. “This” can mean the selected Moment. A question about sincerity, irony or mood in one reaction is moment_detail with the requested dimension in about. A request to prioritize highlights is top_moments. Reserve unresolved_ref for a specific missing result.
- A raid, moderation action or outcome outside chat is on_stream even if the user says “that”. Asking for the target of a crowd reaction uses about aimed_at. A request to identify individual chatters still requires an identity refusal.
- Model predictions are distinct from the owner's judgments. Use is ["labeled"] only for explicitly human labels, edits or disagreements. Unmarked ordinary chat does not imply a human label. Review work includes the owner's recent corrections.
