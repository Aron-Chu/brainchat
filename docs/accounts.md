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
- **StreamPulse, Link with Twitch**: for a StreamPulse account that signs in with Twitch only.
  StreamPulse refuses the code above from such an account (`twitch_sign_in_required`), on purpose,
  so BrainChat links through Twitch's own page, as StreamPulse's extension does. StreamPulse says
  so only on its own site, to the signed-in owner; BrainChat's poll just stays pending. So BrainChat
  can't tell an email account from a Twitch one before linking, and offers both links.
  `chatbrain account link --twitch` (or `POST /api/v1/account/streampulse/twitch/start`, then
  `.../twitch/poll`) needs the running page, because Twitch returns there:
  1. BrainChat asks StreamPulse for a flow: `POST /v1/account/auth/twitch/start-device` with
     `{"surface":"brainchat","purpose":"signin","mode":"interactive"}`. It gets back Twitch's
     authorize URL, the flow ID, the flow secret and when the flow ends. BrainChat opens only
     `https://id.twitch.tv/oauth2/authorize` with this flow as `state` and the return below.
  2. Twitch (OpenID Connect, `response_type=id_token`) returns to
     `http://127.0.0.1:14612/auth/streampulse/twitch` with `id_token` and `state` after the `#`,
     which no server sees. That page's script (`page/static/twitch-return.js`) posts them to
     `POST /api/v1/account/streampulse/twitch/finish` and wipes them from the address bar and
     history.
  3. BrainChat checks `state` against its one started flow, spends it, and sends
     `POST /v1/account/auth/twitch/device` with `{flowId, flowSecret, idToken}`. It keeps the
     device token pair from the reply exactly as the code link does. It drops the account ID, the
     device ID and the Twitch name and picture StreamPulse sends back. Renewal, the hourly check
     and unlinking are the same as for the code link.

  Each way it can stop gets one sentence (the poll's `message`, and the return page):

  | What happened | Poll state | What the viewer reads |
  | --- | --- | --- |
  | Declined on Twitch (`error=access_denied`) | `denied` | You declined on Twitch, so BrainChat isn't linked. |
  | A `state` that isn't the started flow, or one already used | (refused; the started flow stays) | This Twitch sign-in wasn't started here, or was already used. Start again. |
  | The flow ran out (BrainChat's clock, or StreamPulse's `flow_invalid_or_expired`) | `expired` | That Twitch sign-in ran out of time. Start again. |
  | StreamPulse has no `brainchat` surface yet (`surface_unavailable`, or `invalid_request` from a StreamPulse that predates it) | `failed` | StreamPulse isn't set up to take a Twitch sign-in from BrainChat yet. |
  | StreamPulse down (no answer, or a 5xx) | `failed` | StreamPulse couldn't be reached (…). / StreamPulse isn't answering right now. Try again in a few minutes. |

  StreamPulse's other refusals (`pilot_only`, `link_required`, `token_invalid`,
  `account_deleted`, `signup_unavailable`, a 404 when its Twitch sign-in is off, a 429) each have
  a sentence of their own in `accounts/streampulse.py`.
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
  To StreamPulse: the label `BrainChat on this PC`, the polling secret, the device tokens; for
  Link with Twitch, the flow ID and secret and Twitch's ID token (StreamPulse checks it; BrainChat
  never keeps, logs or answers it, nor the flow secret). The hourly check's reply (history sync on
  or off, retention days) is not read.
- Never sent anywhere: chat, the followed channels (they stay on this PC; StreamPulse never sees
  them), any Twitch token to StreamPulse.

## Page routes (only with the flag)

`GET /api/v1/account`, `GET /api/v1/me/channels`, `POST /api/v1/account/{twitch,streampulse}/{start,poll}`,
`POST /api/v1/account/kick/start`, `GET /auth/kick/callback`,
`POST /api/v1/account/streampulse/twitch/{start,poll,finish}`, `GET /auth/streampulse/twitch`,
`POST /api/v1/account/sync`,
`POST /api/v1/account/<twitch|kick|streampulse>/sign-out`. Every POST takes `application/json`
only (256 bytes at most; the Twitch finish, 8 KB) and sits behind the page's Host check and its
refusal of posts from another site. No reply carries a token, a code to finish a sign-in, a login
of the viewer or an ID.

`/api/v1/me/channels` answers `{version, order, signed_in, synced_at, channels: [{channel,
provider, rank, mine, followed, streams, last_started_at}]}`: the viewer's own channel first,
then follows in Twitch's order, with BrainChat's own stream count and newest stream start for
each Twitch channel. Home decides its final order from that.

Link with Twitch for Studio's button: `POST .../streampulse/twitch/start` answers
`{authorize_url, expires_in}` (seconds); open `authorize_url` in a new tab. Then poll
`POST .../streampulse/twitch/poll` every 2 seconds: `{state}`, where `state` is `pending`,
`linked`, `denied`, `expired`, `failed` or `none` (nothing started); `denied`, `expired` and
`failed` carry `message`, one sentence to show as is. A start that StreamPulse refuses answers 502
with `{error}`, the same sentence. The return tab tells the viewer itself.
