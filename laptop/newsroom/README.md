# Newsroom poller (laptop)

A small poller for the Ubuntu laptop. It finds outside coverage of StreamPulse Moments
(chat spikes) and links it to the exact minute. It runs every 5 minutes as a user systemd
timer. It uses stock Python 3.12 and the standard library only: copy the folder and it runs.
No pip, no uv.

## What it does

1. Reads the top Moments the StreamPulse hub shows for each 6-minute bucket of its 24 h
   chart (at most 10 a bucket, across all channels) and keeps the streamers in your config.
   It reads each bucket once, 12 minutes after it ends, at most 8 a run: the newest first,
   with 2 kept for the oldest, so it fills in up to 12 hours the laptop missed. A hub Moment has no id, so its key is
   `streamId:minute`.
2. About 15 min, 2 h, 8 h and 24 h after each Moment, it reads the stream's VOD clock and
   the Twitch clips near it. A clip links only when it sits on the same VOD and overlaps the
   Moment's minute. The VOD itself links at that second. With no verified clock after 24 h,
   the Moment is closed as `no_clock`. A run checks at most 30 Moments, oldest first, and
   reads each stream's clock once.
3. Every hour, it reads the newest uploads of the YouTube channels in your config. A video
   published 0–36 h after a Moment links on its own only when its description has a Twitch
   clip or VOD link that proves the minute. Everything else goes to your review queue,
   against the 3 strongest Moments (by hub score) in its window.
   Names never link on their own.
4. Writes two files to `out_dir`:
   - `brainchat-import.jsonl`: one line per Moment with linked items, for BrainChat.
   - `newsroom-preview.html`: a page you open in a browser. It loads nothing remote.

## What it reads

All plain GET requests, one at a time, 0.5 s apart, 10 s timeout, User-Agent
`streampulse-newsroom/0.1`:

- `https://api.streampulse.stream/v1/public/hub/moments?bucketT=…&activityWindow=24h&limit=10`
- `https://api.streampulse.stream/v1/portal/analytics/streams/{streamId}` (the VOD clock)
- `https://api.streampulse.stream/v1/channels/{login}/clips?startedAt=…&endedAt=…`
- `https://www.googleapis.com/youtube/v3/channels`, `/playlistItems` and `/videos`, with
  your API key, only when `YOUTUBE_API_KEY` is set.

## What it never does

- Never calls YouTube `search.list`, never scrapes pages, never uses proxies or extra keys.
- Never retries in a loop. On HTTP 429, 403 or 5xx it stops that source for the run, keeps
  any `Retry-After` time, and tries again on a later run.
- Never stores clip creators, commenters, display names, viewer IDs or view counts. It keeps
  the parsed Twitch links from a YouTube description, not the description itself.
- Never logs the API key. Logged URLs show `key=REDACTED`.
- Keeps nothing past 30 days. YouTube videos you linked are refreshed before 25 days; videos
  YouTube no longer returns are deleted with their links.

## Quota math

Each YouTube call costs 1 unit. About 150 channels polled hourly is 150 × 24 = 3,600 units a
day, plus about 100 for `videos.list` (up to 50 videos a call) and the channel lookups (each
channel once every 24 days, since stored YouTube data must be refreshed within 30). The poller stops for the day at `youtube_daily_unit_cap` (6,000 of YouTube's 10,000).
The YouTube day resets at midnight Pacific time.

## Install (your steps)

Installing it, creating the key and starting the timer are yours to do.

1. Copy the folder. From a BrainChat checkout:

   ```sh
   mkdir -p ~/.local/share/streampulse-newsroom/app ~/.config/streampulse-newsroom
   cp -r laptop/run_newsroom.py laptop/newsroom ~/.local/share/streampulse-newsroom/app/
   ```

2. Write the config. Start from the example and list your streamers and channels:

   ```sh
   cp laptop/newsroom/newsroom.example.toml ~/.config/streampulse-newsroom/newsroom.toml
   ```

3. Create a YouTube Data API v3 key in Google Cloud and restrict it to that API. Write the
   env file with mode 600:

   ```sh
   install -m 600 /dev/null ~/.config/streampulse-newsroom/env
   nano ~/.config/streampulse-newsroom/env   # one line: YOUTUBE_API_KEY=<your key>
   ```

   An editor keeps the key out of your shell history. The env file is optional: without a
   key, YouTube is skipped and the rest runs.

4. Start the timer, and let it run while you are logged out:

   ```sh
   mkdir -p ~/.config/systemd/user
   cp laptop/newsroom/deploy/streampulse-newsroom.service laptop/newsroom/deploy/streampulse-newsroom.timer ~/.config/systemd/user/
   systemctl --user daemon-reload && systemctl --user enable --now streampulse-newsroom.timer
   loginctl enable-linger $USER
   ```

## Daily use

```sh
cd ~/.local/share/streampulse-newsroom/app
CFG=~/.config/streampulse-newsroom/newsroom.toml
python3 -I run_newsroom.py --config $CFG status          # counts, quota, next due times
python3 -I run_newsroom.py --config $CFG review list     # videos waiting for you
python3 -I run_newsroom.py --config $CFG review set 12 checked    # or: rejected
journalctl --user -u streampulse-newsroom -n 20          # the last runs, one line per source
xdg-open ~/.local/share/streampulse-newsroom/out/newsroom-preview.html
```

Only `exact` and `checked` items count as linked. `review set` rewrites the preview at once.
A run can move an item out of the queue (a stronger Moment or a proving link); `review set`
then says "No match", and `review list` shows what replaced it.
