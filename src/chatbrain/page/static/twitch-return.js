// Twitch's return for Link with Twitch (/auth/streampulse/twitch, docs/accounts.md).
// Twitch puts the sign-in after "#" (and a refusal in the query): read both, wipe them from the
// address bar and history at once, then hand them to BrainChat on this PC. Nothing is kept or logged.
(function () {
  "use strict";
  var title = document.getElementById("tr-title");
  var msg = document.getElementById("tr-msg");
  var hash = new URLSearchParams(location.hash.slice(1));
  var query = new URLSearchParams(location.search);
  var body = {
    state: hash.get("state") || query.get("state") || "",
    id_token: hash.get("id_token") || "",
    error: hash.get("error") || query.get("error") || "",
  };
  history.replaceState(null, "", location.pathname);

  function show(head, text) {
    title.textContent = head;
    msg.textContent = text;
  }

  if (!body.state && !body.id_token && !body.error) {
    show("Not linked", "Nothing came back from Twitch. Start the link again in BrainChat.");
    return;
  }
  fetch("/api/v1/account/streampulse/twitch/finish", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    credentials: "same-origin",
    cache: "no-store",
  }).then(
    function (r) {
      return r.json().then(
        function (j) { return j; },
        function () { return {}; }
      ).then(function (j) {
        if (r.ok) show("Linked", "BrainChat is linked to your StreamPulse account. You can close this tab.");
        else show("Not linked", j.error || "BrainChat couldn't finish the link. Start again.");
      });
    },
    function () {
      show("Not linked", "BrainChat isn't running on this PC. Start it, then link again.");
    }
  );
})();
