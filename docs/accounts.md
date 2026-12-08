# Sign-ins: Twitch, Kick and the StreamPulse link

Off by default. Nothing below runs, and the page has none of these routes, unless
`CHATBRAIN_ACCOUNTS=1`. It exists so Studio Home can order channels by the ones the viewer
follows (`GET /api/v1/me/channels`).

## Settings

| Setting | What it turns on |
| --- | --- |
| `CHATBRAIN_ACCOUNTS=1` | the account routes on the page and `chatbrain account` |
| `CHATBRAIN_TWITCH_CLIENT_ID` | Twitch sign-in: a Twitch app registered as a **Public** client (no secret) |
| `CHATBRAIN_KICK_CLIENT_ID` | Kick sign-in: a Kick app whose redirect URL is `http://localhost:14612/auth/kick/callback` |
| `CHATBRAIN_KICK_BROKER_URL` | where Kick's code goes to be swapped for a token (`POST <url>/kick/token`); unset means the owner's own secret |
| `chatbrain account kick-secret set` | the owner's Kick client secret, typed hidden into Windows Credential Manager (`chatbrain/kick-client-secret`); for the owner's own PC only |
| `CHATBRAIN_STREAMPULSE_API`, `CHATBRAIN_STREAMPULSE_SITE` | the StreamPulse link: the account API's origin and the site's origin |

`CHATBRAIN_TWITCH_CLIENT_ID` is separate from `TWITCH_CLIENT_ID`, which `export-vod` uses for
public GQL reads.

## Flows

- **Twitch**: the device code grant, as a public client. `chatbrain account signin twitch` (or
  `POST /api/v1/account/twitch/start`, then `.../poll`) shows a code, opens Twitch's activate page
  and waits. One scope: `user:read:follows`. Then BrainChat reads
  `GET helix/channels/followed`: the followed channels' logins, in Twitch's order (newest follow
  first), at most 2,000. The token is validated at page start and hourly, as Twitch asks; a dead
  one is renewed once with its single-use refresh token, then dropped.
- **Kick**: authorization code with PKCE (S256). `chatbrain account signin kick` asks the running
  page for Kick's authorize URL and opens it; Kick redirects to the page's
  `/auth/kick/callback`, which checks the `state` against one started there in the last 10
  minutes before it asks Kick anything. Kick needs a client secret at the token step, so the code
  goes to the broker (which adds the secret) or, on the owner's PC, straight to Kick with the
  owner's secret. Scope `channel:read`: Kick lists no followed channels, so a Kick sign-in gives
  only the viewer's own channel ("mine").
- **StreamPulse**: StreamPulse's existing device link. `chatbrain account link` asks for a code,
  opens `<site>/account/link-device#code=…`, and waits for approval; BrainChat keeps the device
  token pair and drops the account and device IDs. At page start and hourly, BrainChat renews an
  expired device token, then checks the link with the device token alone
  (`POST /v1/account/history/settings` with `{}`, a read that changes nothing). A 401 means the
  link was ended on StreamPulse's site, so BrainChat drops the token and shows Not linked. An
  outage keeps the link. So does a 404: that route exists only where StreamPulse has history
  sync on, and elsewhere a revoke still shows only when the 30-day device token runs out.
- `chatbrain account signout <twitch|kick|streampulse>` ends the token at the provider (best
  effort), forgets it, and deletes that sign-in's channels. `chatbrain account sync` re-reads now.

## What is kept, and what crosses

- Tokens: Windows Credential Manager only (`chatbrain/<twitch|kick|streampulse>-signin`), never
  a file, the store, a URL, a log line or a reply.
- The store's `account_channels`: provider, channel login or slug, its position, whether it is
  the viewer's own, and when it was read. Never the viewer's own Twitch login, display name or
  user ID (the user ID is used for one request and dropped).
- To Twitch: the client ID, the device code, the token. To Kick (or the broker): the client ID,
  the code, the PKCE verifier, the token (and the owner's secret only when there is no broker).
  To StreamPulse: the label `BrainChat on this PC`, the polling secret, the device tokens. The
  hourly check's reply (history sync on or off, retention days) is not read.
- Never sent anywhere: chat, the followed channels (they stay on this PC; StreamPulse never sees
  them), any Twitch token to StreamPulse.

## Page routes (only with the flag)

`GET /api/v1/account`, `GET /api/v1/me/channels`, `POST /api/v1/account/{twitch,streampulse}/{start,poll}`,
`POST /api/v1/account/kick/start`, `GET /auth/kick/callback`, `POST /api/v1/account/sync`,
`POST /api/v1/account/<twitch|kick|streampulse>/sign-out`. Every POST takes `application/json`
only and sits behind the page's Host check and its refusal of posts from another site. No reply
carries a token, a code to finish a sign-in, a login of the viewer or an ID.

`/api/v1/me/channels` answers `{version, order, signed_in, synced_at, channels: [{channel,
provider, rank, mine, followed, streams, last_started_at}]}`: the viewer's own channel first,
then follows in Twitch's order, with BrainChat's own stream count and newest stream start for
each Twitch channel. Home decides its final order from that.
