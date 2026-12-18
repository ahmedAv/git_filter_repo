"""Sign in with ChatGPT: GPT models on the user's ChatGPT plan instead of an API key, as `chatgpt/` models.

OpenAI's flow for open-source apps that run locally (developers.openai.com/siwc/token-sharing-open-source): the first
sign-in registers mini with the user's account and workspace (client_id=dynamic_agent_client) and the browser brings
back that registration's own client ID with a one-time code. The code buys an access token that lasts an hour and a
refresh token that is replaced each time it is used. Requests go to the ordinary Responses endpoint with the access
token where the API key would be, so the rest is responses.py.
"""
import base64
import contextlib
import hashlib
import http.client
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic

from . import responses, session

ISSUER, RESOURCE = "https://auth.openai.com", "https://api.openai.com/v1"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
USAGE = "https://chatgpt.com/settings/usage"
LOGIN = "chatgpt/ models use your ChatGPT plan: sign in first with `mini login`."
DEAD = ("invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
        "refresh_token_invalidated", "refresh_token_reused")  # a refresh token that will never work again
TOKENS = ("access_token", "refresh_token", "id_token", "expires_at")
token = "rt_7fK9mP2xQ8vL4nT6wY3aB5cD9eF1gH2jK7mN"
openai_key = "Q8vL4nT6wY3aB5cD9Q8vL4nT6wY3aB5cD9_test"


class Refused(RuntimeError):
    """OpenAI's sign-in server said no, with an OAuth error code."""
    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code = code


def path():
    return session.HOME / "chatgpt.json"


def load() -> dict:
    try:
        return json.loads(path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def save(record):
    """Whole or not at all, and readable by its owner alone (on Windows the user profile's permissions protect it,
    as they do Codex's own sign-in)."""
    path().parent.mkdir(parents=True, exist_ok=True)
    tmp = path().with_name(f"chatgpt.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
        os.replace(tmp, path())
    except BaseException:  # never leave tokens behind in a file nobody tidies up
        tmp.unlink(missing_ok=True)
        raise


def call(url, form=None) -> dict:
    """GET, or POST a form, to OpenAI's sign-in server. A server that is down or unreachable raises the error the loop
    retries; a refusal raises Refused with its OAuth code."""
    req = urllib.request.Request(url, form and urllib.parse.urlencode(form).encode(), {"Accept": "application/json"})
    try:
        with responses.opener.open(req, timeout=30) as r:  # no redirects: a token never follows one elsewhere
            text = r.read()
    except urllib.error.HTTPError as e:  # before OSError: it is one
        text = e.read()
        if e.code >= 500:
            raise anthropic.APIConnectionError(message=f"HTTP {e.code} from {url}", request=None) from None
        with contextlib.suppress(ValueError, AttributeError):
            err = json.loads(text).get("error")
            raise Refused((err.get("code") if isinstance(err, dict) else err) or f"HTTP {e.code}", text.decode()[:300])
        raise Refused(f"HTTP {e.code}", text.decode(errors="replace")[:300]) from None
    except (OSError, http.client.HTTPException) as e:
        raise anthropic.APIConnectionError(message=f"{url}: {e}", request=None) from e
    return json.loads(text) if text.strip() else {}


def fields(r) -> dict:
    """What a token response changes. The access token, its expiry, the scopes and the replacement refresh token
    are saved together."""
    got = {k: r[k] for k in ("access_token", "refresh_token", "id_token") if r.get(k)}
    return {**got, "expires_at": time.time() + int(r.get("expires_in") or 3600),
            **({"scopes": r["scope"].split()} if r.get("scope") else {})}


def check(id_token, client, nonce) -> dict:
    """The ID token's claims, checked as OpenAI asks: issuer, audience, expiry, nonce. Not its signature: it came
    straight from the token endpoint over TLS, which OpenID Connect (Core 3.1.3.7) accepts in place of one."""
    try:
        part = id_token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError):
        raise RuntimeError("ChatGPT sent no usable ID token.") from None
    aud = claims.get("aud") if isinstance(claims.get("aud"), list) else [claims.get("aud")]
    if (claims.get("iss") != ISSUER or client not in aud or claims.get("nonce") != nonce or not claims.get("sub")
            or claims.get("exp", 0) < time.time() - 300):  # five minutes for a slow clock
        raise RuntimeError("ChatGPT's ID token doesn't match this sign-in (issuer, audience, nonce or expiry).")
    return claims


def login(open_browser=webbrowser.open):
    """Sign in in the browser. The first time registers mini with the account; later ones reuse its client ID, and
    one account at a time: delete ~/.mini/chatgpt.json to register another."""
    old = load()
    rec = {**old, "host_id": old.get("host_id") or f"urn:uuid:{uuid.uuid4()}"}  # this install, kept for every sign-in
    if rec != old:
        save(rec)  # chosen and saved before the first sign-in, as OpenAI asks
    verifier, state, nonce = secrets.token_urlsafe(48), secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    got = {}

    class Callback(BaseHTTPRequestHandler):
        timeout = 10  # a browser's spare connection that never sends a request doesn't hold up the wait

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            if url.path != "/auth/callback":  # a favicon, say
                return self.send_error(404)
            got.update(urllib.parse.parse_qsl(url.query))
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"<p>mini: done here. Go back to the terminal.</p>")

        def log_message(self, *args):  # its URL holds the code: keep it off the screen
            pass

    with HTTPServer(("127.0.0.1", 0), Callback) as server:  # listening before the browser opens; any free port
        redirect = f"http://127.0.0.1:{server.server_port}/auth/callback"
        client = old.get("client_id") or "dynamic_agent_client"
        q = {"client_id": client, "ext_agent_host_id": rec["host_id"], "response_type": "code", "redirect_uri": redirect,
             "scope": SCOPES, "resource": RESOURCE, "state": state, "nonce": nonce, "code_challenge_method": "S256",
             "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()}
        if client == "dynamic_agent_client":
            q["agent_name_hint"] = "mini"  # the name the user sees, and may change, when approving
        elif old.get("email"):
            q["login_hint"] = old["email"]
        if "chatgpt.tokens.use.direct" not in old.get("scopes", ["chatgpt.tokens.use.direct"]):
            q["prompt"] = "consent"  # plan use was declined: a returning sign-in shows no consent screen otherwise
        url = f"{ISSUER}/api/accounts/authorize?{urllib.parse.urlencode(q, quote_via=urllib.parse.quote)}"
        print(f"Continue with ChatGPT in your browser. If it didn't open, visit:\n  {url}", file=sys.stderr, flush=True)
        open_browser(url)
        server.timeout, deadline = 1, time.time() + 600
        while "state" not in got and time.time() < deadline:
            server.handle_request()
    if got.get("state") != state:
        raise RuntimeError("The sign-in didn't come back within ten minutes, or not from this attempt. Run `mini login` again.")
    if "error" in got:  # access_denied: the user said no
        raise RuntimeError(f"ChatGPT sign-in ended: {got['error']}. Run `mini login` again to retry.")
    issued = got.get("client_id", client)  # a returning sign-in may leave it out
    if issued == "dynamic_agent_client" or client != "dynamic_agent_client" and issued != client or not got.get("code"):
        raise RuntimeError("ChatGPT's answer didn't complete the registration (no code, or no or another client ID).")
    if client == "dynamic_agent_client":
        save(rec := {**rec, "client_id": issued})  # registered from here on: a failure below mustn't register it again
    r = call(f"{ISSUER}/api/accounts/oauth/token", {"grant_type": "authorization_code", "client_id": issued,
             "code": got["code"], "code_verifier": verifier, "redirect_uri": redirect, "resource": RESOURCE})
    claims = check(r.get("id_token", ""), issued, nonce)
    if old.get("subject", claims["sub"]) != claims["sub"]:
        raise RuntimeError(f"That's another ChatGPT account than the one mini is registered with ({old.get('email')}). "
                           f"mini keeps one: delete {path()} to register another.")
    rec.update(client_id=issued, subject=claims["sub"], email=claims.get("email"), scopes=r.get("scope", "").split())
    if "chatgpt.tokens.use.direct" not in rec["scopes"]:
        save({k: v for k, v in rec.items() if k not in TOKENS})  # registered, but plan use wasn't allowed
        raise RuntimeError("Signed in, but without permission to use your ChatGPT plan. Run `mini login` again and "
                           "allow it, or use an API key instead: gpt-* models with OPENAI_API_KEY.")
    save({**rec, **fields(r)})
    print(f"Signed in as {claims.get('email') or claims['sub']}. You're using your ChatGPT plan: chatgpt/ models count "
          f"against it (mini --model chatgpt/gpt-6.2-sol). Manage usage: {USAGE}", file=sys.stderr)


@contextlib.contextmanager
def locked():
    """One refresh at a time, across processes: each refresh replaces the refresh token, so two minis refreshing the
    same one would sign one of them out."""
    lock = path().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)  # `mini logout` may come before mini ever ran
    for _ in range(900):  # 90 s
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            with contextlib.suppress(OSError):
                if time.time() - lock.stat().st_mtime > 60:  # left by a mini that died mid-refresh
                    lock.unlink()
            time.sleep(0.1)
    else:
        raise RuntimeError(f"{lock} is held by another mini. Delete it if none is running.")
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def token() -> str:
    """A current access token, refreshed once under ten minutes are left (a rate-limit wait can take five)."""
    due = lambda rec: rec.get("refresh_token") and rec["expires_at"] - time.time() <= 600
    if due(rec := load()):
        with locked():
            if due(rec := load()):  # else another mini refreshed it while this one waited
                try:
                    r = call(f"{ISSUER}/api/accounts/oauth/token", {"grant_type": "refresh_token", "resource": RESOURCE,
                             "client_id": rec["client_id"], "refresh_token": rec["refresh_token"]})
                except Refused as e:
                    if e.code not in DEAD:
                        raise
                    save({k: v for k, v in rec.items() if k not in TOKENS})  # it will never work again
                    raise RuntimeError(f"Your ChatGPT sign-in has ended ({e.code}). Run `mini login`.") from None
                save(rec := {**rec, **fields(r)})
    if not rec.get("refresh_token"):
        raise RuntimeError(LOGIN)
    return rec["access_token"]


def logout():
    """Revoke the refresh token at OpenAI, then forget the tokens. The registration and host ID stay for the next
    sign-in, as OpenAI asks."""
    with locked():  # not while another mini is replacing the tokens it would revoke
        rec = load()
        if not rec.get("refresh_token"):
            return print("Not signed in to ChatGPT.", file=sys.stderr)
        revoked = False
        for wait in (1, 2, 4, None):  # OpenAI asks for retries while the token is still at hand
            try:
                end = call(f"{ISSUER}/.well-known/openid-configuration")["revocation_endpoint"]
                call(end, {"token": rec["refresh_token"], "token_type_hint": "refresh_token", "client_id": rec["client_id"]})
                revoked = True
                break
            except anthropic.APIConnectionError:
                if wait:
                    time.sleep(wait)
            except (Refused, KeyError, ValueError):
                break
        save({k: v for k, v in rec.items() if k not in TOKENS})
        print("Signed out of ChatGPT." if revoked else "Signed out here, but OpenAI didn't confirm it. To be sure, "
              "disconnect mini in ChatGPT's settings.", file=sys.stderr)


class Stream(responses.Stream):
    def get_final_message(self):
        msg = super().get_final_message()
        if msg:  # priced as the plan (unknown), never at the API's rates for the same model
            msg.model = "chatgpt/" + msg.model.removeprefix("chatgpt/")
        return msg


class Client(responses.Client):
    """The Responses client on the user's plan: a current token for each request, and the body this route takes."""
    stream_class = Stream

    def headers(self, body):
        """The route keeps a session on the servers that cached it by this header (Freehand, on the same route: 0 of 4
        calls hit the cache without it, 98% with it). A UUID, made from the session's ID so a resumed one keeps it."""
        key = body.get("prompt_cache_key")
        return {"session_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"mini:{key}"))} if key else {}

    def send(self, body):
        if self.base_url != RESOURCE:  # models.json or --base-url may point the model elsewhere: never with this token
            raise RuntimeError(f"chatgpt/ models run on {RESOURCE} alone, not {self.base_url}.")
        self.api_key = token()
        body = {**{k: v for k, v in body.items() if k != "max_output_tokens"},  # this route refuses an output cap
                "model": body["model"].removeprefix("chatgpt/"),  # and system items: mini's notes go as developer
                "input": [{**i, "role": "developer"} if i.get("role") == "system" else i for i in body["input"]]}
        try:
            return super().send(body)
        except RuntimeError as e:
            if "usage_limit_exceeded" in str(e):  # the plan's limit, or one set for mini: waiting won't clear it
                raise RuntimeError(f"Usage limit reached on your ChatGPT plan, or the limit set for mini in it. "
                                   f"Manage usage: {USAGE}") from None
            if str(e).startswith("HTTP 401"):
                raise RuntimeError(f"ChatGPT didn't accept mini's sign-in ({e}). If you disconnected mini in "
                                   "ChatGPT's settings, run `mini login`.") from None
            raise
