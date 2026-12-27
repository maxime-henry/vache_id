"""Wake page for the Vache ID server: a password-protected button that starts the stopped EC2 instance.

Runs as an AWS Lambda function behind a public function URL (deploy/aws.ps1 wake). The server stops itself
when idle (deploy/autostop.sh); this page, or the app's own pages through `?api`, is how a phone switches it
back on: as the usual small server, or as a powerful one for training (boost mode).
"""
import base64
import hashlib
import hmac
import html
import json
import logging
import os
import socket
import time
import urllib.request
from urllib.parse import parse_qs, urlsplit

import boto3

INSTANCE = os.environ["INSTANCE_ID"]
APP_URL = os.environ["APP_URL"]
DIGEST = os.environ["PASSWORD_SHA256"]
# Every start sets the instance type of its mode, so a normal start also reverts a boosted server.
TYPES = {"normal": os.environ["NORMAL_TYPE"], "boost": os.environ["BOOST_TYPE"]}
COOKIE = "vache_id_wake"
TOKEN = hmac.new(bytes.fromhex(DIGEST), b"vache-id wake", hashlib.sha256).hexdigest()
# A restart waits for the server to stop (about a minute): deploy/aws.ps1 gives the function the time for it.
STOPPED = {"Delay": 5, "MaxAttempts": 50}
ec2 = boto3.client("ec2")

BOOST = ("Le mode puissant (8 processeurs au lieu de 2) sert à entraîner un modèle : environ 0,35 $ de l'heure "
         "au lieu de 0,02 $, et il s'éteint après 15 minutes sans utilisation au lieu de 30.")

STYLE = """
body { margin: 0; font: 17px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #1d1d1f; }
main { max-width: 360px; margin: 16vh auto 0; padding: 0 20px; text-align: center; display: grid; gap: 16px; }
h1 { margin: 0; font-size: 28px; letter-spacing: -0.015em; }
p { margin: 0; color: #6e6e73; }
form { background: #f5f5f7; border-radius: 22px; padding: 24px; display: grid; gap: 12px; }
input { font: inherit; padding: 12px 14px; border: 1px solid #d2d2d7; border-radius: 12px; }
button { font: inherit; font-weight: 600; padding: 12px; border: 0; border-radius: 980px; background: #0071e3; color: #fff; }
button.secondary { background: #e8e8ed; color: #1d1d1f; }
.hint { font-size: 14px; }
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


def describe() -> dict:
    return ec2.describe_instances(InstanceIds=[INSTANCE])["Reservations"][0]["Instances"][0]


def ready(instance: dict) -> bool:
    """Whether the app answers. Its name follows the server's address, which changes at every start (DuckDNS is
    updated at boot): until the name gives the new address, the check could reach the previous one."""
    if instance["State"]["Name"] != "running":
        return False
    try:
        if socket.gethostbyname(urlsplit(APP_URL).hostname) != instance.get("PublicIpAddress"):
            return False
        with urllib.request.urlopen(f"{APP_URL}/login", timeout=3) as response:
            return response.status == 200
    except OSError:
        return False


def start(kind: str, mode: str) -> str:
    """Starts the stopped server, now of instance type `kind`, as the type of `mode`, and returns that type."""
    if kind != TYPES[mode]:
        ec2.modify_instance_attribute(InstanceId=INSTANCE, InstanceType={"Value": TYPES[mode]})
    ec2.start_instances(InstanceIds=[INSTANCE])
    return TYPES[mode]


def failure(error: Exception, mode: str) -> str:
    logging.warning("Start failed: %r", error)
    if (getattr(error, "response", None) or {}).get("Error", {}).get("Code") == "InsufficientInstanceCapacity":
        return ("AWS n'a pas de machine puissante libre pour le moment : réessayez plus tard ou en mode normal."
                if mode == "boost" else "AWS n'a pas de machine libre pour le moment : réessayez plus tard.")
    return "Le démarrage a échoué. Réessayez dans une minute."


def start_form(signed: bool, error: str = "", status: int = 200) -> dict:
    field = "" if signed else ('<input type="password" name="password" placeholder="Mot de passe" '
                               'autocomplete="current-password" required>')
    message = f'<p class="error">{html.escape(error)}</p>' if error else ""
    return page(f'<h1>Vache ID</h1><p>Le serveur est éteint.</p>'
                f'<form method="post">{field}{message}'
                '<button type="submit" name="mode" value="normal">Démarrer le serveur</button>'
                '<button type="submit" name="mode" value="boost" class="secondary">Démarrer en mode puissant</button>'
                f'<p class="hint">{BOOST}</p></form>', status)


def starting(kind: str, cookies: list[str] | None = None) -> dict:
    script = POLL.replace("APP_URL", json.dumps(APP_URL))
    mode = "Mode puissant. " if kind == TYPES["boost"] else ""
    return page(f'<h1>Vache ID</h1><p id="status">Le serveur s\'allume…</p>'
                f'<p>{mode}Comptez environ une minute.</p>{script}', cookies=cookies)


def form(event: dict) -> dict[str, str]:
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode()
    return {key: values[0] for key, values in parse_qs(body).items()}


def api(event: dict) -> dict:
    """Start for the app's own pages, such as its offline page (vache_id/web/offline.html), on the app's address.

    A form-encoded POST is a CORS "simple" request: no preflight, only the Allow-Origin header is needed.
    The page keeps the token it gets back, since Safari does not send this site's cookie from another one.
    Fields: `password` or `token`, `mode` (normal, the default, or boost) and `restart=1`, which lets a server
    running in the other mode restart in this one: the reply then comes once it has stopped, after about a minute.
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
    mode = fields.get("mode") or "normal"
    if mode not in TYPES:
        return reply(400, {"error": "Mode inconnu."})
    instance = describe()
    current, kind = instance["State"]["Name"], instance["InstanceType"]
    try:
        if current == "running" and kind != TYPES[mode] and fields.get("restart") == "1":
            ec2.stop_instances(InstanceIds=[INSTANCE])
            ec2.get_waiter("instance_stopped").wait(InstanceIds=[INSTANCE], WaiterConfig=STOPPED)
            current = "stopped"
        if current == "stopped":
            kind, current = start(kind, mode), "pending"
    except Exception as error:  # Refused (no capacity for this type...) or too slow to stop.
        return reply(503, {"error": failure(error, mode)})
    return reply(200, {"state": current, "type": kind, "mode": "boost" if kind == TYPES["boost"] else "normal",
                       "token": TOKEN})


def handler(event: dict, _context) -> dict:
    method = event["requestContext"]["http"]["method"]
    signed = any(hmac.compare_digest(cookie, f"{COOKIE}={TOKEN}") for cookie in event.get("cookies") or [])

    if "api" in (event.get("queryStringParameters") or {}):
        return api(event)

    if "status" in (event.get("queryStringParameters") or {}):
        if not signed:
            return {"statusCode": 401, "body": "{}", "headers": {"Content-Type": "application/json"}}
        instance = describe()
        return {"statusCode": 200, "headers": {"Content-Type": "application/json", "Cache-Control": "no-store"},
                "body": json.dumps({"state": instance["State"]["Name"], "type": instance["InstanceType"],
                                    "ready": ready(instance)})}

    instance = describe()
    current, kind = instance["State"]["Name"], instance["InstanceType"]
    if method == "POST":
        cookies = []
        fields = form(event)
        if not signed:
            if not hmac.compare_digest(hashlib.sha256(fields.get("password", "").encode()).hexdigest(), DIGEST):
                time.sleep(1)
                return start_form(False, "Mot de passe incorrect.", 401)
            cookies = [f"{COOKIE}={TOKEN}; Max-Age=31536000; Path=/; Secure; HttpOnly; SameSite=Lax"]
        if current == "stopping":
            return page("<h1>Vache ID</h1><p>Le serveur est en train de s'arrêter. "
                        "Réessayez dans une minute.</p>", cookies=cookies)
        if current == "stopped":
            mode = fields.get("mode") if fields.get("mode") in TYPES else "normal"
            try:
                kind = start(kind, mode)
            except Exception as error:
                return page(f'<h1>Vache ID</h1><p class="error">{html.escape(failure(error, mode))}</p>'
                            '<p><a href="">Réessayer</a></p>', 503, cookies)
        return starting(kind, cookies)

    # Already up: go straight to the app, which has its own login.
    if ready(instance):
        return {"statusCode": 303, "headers": {"Location": APP_URL, "Cache-Control": "no-store"}}
    if current in ("pending", "running") and signed:
        return starting(kind)
    return start_form(signed)
