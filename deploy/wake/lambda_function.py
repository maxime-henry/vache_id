"""Wake page for the Vache ID server: a password-protected button that starts the stopped EC2 instance.

Runs as an AWS Lambda function behind a public function URL (deploy/aws.ps1 wake). The server stops itself
when idle (deploy/autostop.sh); this page, or the app's own offline page through `?api`, is how a phone
switches it back on.
"""
import base64
import hashlib
import hmac
import html
import json
import os
import time
import urllib.request
from urllib.parse import parse_qs

import boto3

INSTANCE = os.environ["INSTANCE_ID"]
APP_URL = os.environ["APP_URL"]
DIGEST = os.environ["PASSWORD_SHA256"]
COOKIE = "vache_id_wake"
TOKEN = hmac.new(bytes.fromhex(DIGEST), b"vache-id wake", hashlib.sha256).hexdigest()
ec2 = boto3.client("ec2")

STYLE = """
body { margin: 0; font: 17px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #1d1d1f; }
main { max-width: 360px; margin: 16vh auto 0; padding: 0 20px; text-align: center; display: grid; gap: 16px; }
h1 { margin: 0; font-size: 28px; letter-spacing: -0.015em; }
p { margin: 0; color: #6e6e73; }
form { background: #f5f5f7; border-radius: 22px; padding: 24px; display: grid; gap: 12px; }
input { font: inherit; padding: 12px 14px; border: 1px solid #d2d2d7; border-radius: 12px; }
button { font: inherit; font-weight: 600; padding: 12px; border: 0; border-radius: 980px; background: #0071e3; color: #fff; }
.error { color: #e30000; }
"""

POLL = """
<script>
  const status = document.querySelector("#status");
  async function poll() {
    try {
      const response = await fetch("?status=1", { cache: "no-store" });
      const { state, ready } = await response.json();
      if (ready) { location.href = APP_URL; return; }
      if (state === "stopped" || state === "stopping") {
        status.textContent = "Le serveur s'est arrêté. Rechargez la page pour le redémarrer.";
        return;
      }
      status.textContent = state === "running" ? "Le serveur est allumé, l'application démarre…" : "Le serveur s'allume…";
    } catch {}
    setTimeout(poll, 4000);
  }
  poll();
</script>
"""


def page(body: str, status: int = 200, cookies: list[str] | None = None) -> dict:
    document = ('<!doctype html><html lang="fr"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<meta name="apple-mobile-web-app-capable" content="yes">'
                '<meta name="apple-mobile-web-app-title" content="Vache ID">'
                f'<title>Vache ID · Réveil</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>')
    return {"statusCode": status, "body": document, "cookies": cookies or [],
            "headers": {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store",
                        "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"}}


def state() -> str:
    reservation = ec2.describe_instances(InstanceIds=[INSTANCE])["Reservations"][0]
    return reservation["Instances"][0]["State"]["Name"]


def ready() -> bool:
    try:
        with urllib.request.urlopen(f"{APP_URL}/login", timeout=3) as response:
            return response.status == 200
    except OSError:
        return False


def start_form(signed: bool, error: str = "") -> dict:
    field = "" if signed else ('<input type="password" name="password" placeholder="Mot de passe" '
                               'autocomplete="current-password" required>')
    message = f'<p class="error">{html.escape(error)}</p>' if error else ""
    return page(f'<h1>Vache ID</h1><p>Le serveur est éteint.</p>'
                f'<form method="post">{field}{message}<button type="submit">Démarrer le serveur</button></form>',
                401 if error else 200)


def starting(cookies: list[str] | None = None) -> dict:
    script = POLL.replace("APP_URL", json.dumps(APP_URL))
    return page(f'<h1>Vache ID</h1><p id="status">Le serveur s\'allume…</p>'
                f'<p>Comptez environ une minute.</p>{script}', cookies=cookies)


def form(event: dict) -> dict[str, str]:
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode()
    return {key: values[0] for key, values in parse_qs(body).items()}


def api(event: dict) -> dict:
    """Start for the app's offline page (vache_id/web/offline.html), which runs on the app's own address.

    A form-encoded POST is a CORS "simple" request: no preflight, only the Allow-Origin header is needed.
    The page keeps the token it gets back, since Safari does not send this site's cookie from another one.
    """
    def reply(status: int, content: dict) -> dict:
        return {"statusCode": status, "body": json.dumps(content),
                "headers": {"Content-Type": "application/json", "Cache-Control": "no-store",
                            "Access-Control-Allow-Origin": APP_URL}}

    if event["requestContext"]["http"]["method"] != "POST":
        return reply(405, {"error": "POST attendu."})
    fields = form(event)
    if not (hmac.compare_digest(fields.get("token", ""), TOKEN) or hmac.compare_digest(
            hashlib.sha256(fields.get("password", "").encode()).hexdigest(), DIGEST)):
        time.sleep(1)
        return reply(401, {"error": "Mot de passe incorrect."})
    current = state()
    if current == "stopped":
        ec2.start_instances(InstanceIds=[INSTANCE])
        current = "pending"
    return reply(200, {"state": current, "token": TOKEN})


def handler(event: dict, _context) -> dict:
    method = event["requestContext"]["http"]["method"]
    signed = any(hmac.compare_digest(cookie, f"{COOKIE}={TOKEN}") for cookie in event.get("cookies") or [])

    if "api" in (event.get("queryStringParameters") or {}):
        return api(event)

    if "status" in (event.get("queryStringParameters") or {}):
        if not signed:
            return {"statusCode": 401, "body": "{}", "headers": {"Content-Type": "application/json"}}
        current = state()
        return {"statusCode": 200, "headers": {"Content-Type": "application/json", "Cache-Control": "no-store"},
                "body": json.dumps({"state": current, "ready": current == "running" and ready()})}

    current = state()
    if method == "POST":
        cookies = []
        if not signed:
            given = form(event).get("password", "")
            if not hmac.compare_digest(hashlib.sha256(given.encode()).hexdigest(), DIGEST):
                time.sleep(1)
                return start_form(False, "Mot de passe incorrect.")
            cookies = [f"{COOKIE}={TOKEN}; Max-Age=31536000; Path=/; Secure; HttpOnly; SameSite=Lax"]
        if current == "stopping":
            return page("<h1>Vache ID</h1><p>Le serveur est en train de s'arrêter. "
                        "Réessayez dans une minute.</p>", cookies=cookies)
        if current == "stopped":
            ec2.start_instances(InstanceIds=[INSTANCE])
        return starting(cookies)

    # Already up: go straight to the app, which has its own login.
    if current == "running" and ready():
        return {"statusCode": 303, "headers": {"Location": APP_URL, "Cache-Control": "no-store"}}
    if current in ("pending", "running") and signed:
        return starting()
    return start_form(signed)
