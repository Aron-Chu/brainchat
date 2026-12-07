"""BrainChat's half of the ReplayForge pick bridge (``brainchat.pick/1``).

After a stream, BrainChat sends ReplayForge a few ranked picks for the stream's VOD: time
ranges, label codes, counts and one fixed-template line. ReplayForge drafts the best few
within its caps and keeps the rest as Ideas; BrainChat reads back what the person did with
each. The contract is ReplayForge's ``docs/INTEGRATION.md`` (BrainChat picks section).

- ``span``: where a pick starts and ends inside a window, from message times alone.
- ``body``: the reading, ``why``, ``pick_id``, rank, and a check that mirrors ReplayForge's
  allowlist, so a body it would refuse never leaves this PC.
- ``plan``: one VOD's picks, ranked once after the whole stream is scored.
- ``vods``: Twitch's word on a VOD (still there, whose, how long, muted where).
- ``outbox``: the tables, the after-stream trigger, sending, retries, caps, the results feed.
- ``replayforge``: the HTTP client and the device link (token in Credential Manager).
- ``commands``: ``chatbrain picks ...``.

Nothing here sends chat text: no message, speaker, emote run or window ID leaves the PC.
"""
