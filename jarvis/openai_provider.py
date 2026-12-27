"""An online brain: any OpenAI-compatible server, such as FreeLLMAPI on this PC (which passes the
request on to cloud providers). Brain keeps its history in Ollama's shape; this translates it."""

import http.client
import json
import os
import urllib.error
import urllib.request

from . import config

TIMEOUT = 45  # seconds: past this, fall back to the local model
KEY_FILE = "freellmapi.key"  # in profile/: private, never in git or in a setup export
KEY_VARIABLE = "FREELLMAPI_API_KEY"


class ProviderError(Exception):
    pass


def api_key():
    """The key from the environment, else from profile/freellmapi.key, else ''."""
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if key:
        return key
    try:
        return (config.PROFILE_DIR / KEY_FILE).read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def to_openai(messages):
    """Ollama-style history to OpenAI's: tool calls get ids, and every call gets exactly one answer."""
    out, waiting, count = [], [], 0

    def answer_the_rest():
        while waiting:
            out.append({"role": "tool", "tool_call_id": waiting.pop(0), "content": "No result."})

    for message in messages:
        role, content = message["role"], message.get("content") or ""
        if role == "tool":
            if waiting:
                out.append({"role": "tool", "tool_call_id": waiting.pop(0), "content": content})
            continue
        answer_the_rest()
        entry = {"role": role, "content": content}
        if message.get("tool_calls"):
            entry["tool_calls"] = []
            for call in message["tool_calls"]:
                count += 1
                fn, call_id = call.get("function", {}), f"call_{count}"
                args = fn.get("arguments") or {}
                entry["tool_calls"].append({"id": call_id, "type": "function", "function": {
                    "name": fn.get("name", ""),
                    "arguments": args if isinstance(args, str) else json.dumps(args)}})
                waiting.append(call_id)
        out.append(entry)
    answer_the_rest()
    return out


def from_openai(reply):
    """OpenAI's reply to the shape Ollama gives: {"message": {content, tool_calls}}."""
    message = reply["choices"][0]["message"]
    result = {"role": "assistant", "content": message.get("content") or ""}
    calls = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        calls.append({"function": {"name": fn.get("name", ""), "arguments": args if isinstance(args, dict) else {}}})
    if calls:
        result["tool_calls"] = calls
    elif not result["content"].strip():
        raise ProviderError("empty reply")
    return {"message": result}


class Client:
    def __init__(self, cfg):
        self.url = cfg["openai_url"].rstrip("/") + "/chat/completions"
        self.model = cfg["openai_model"]

    def chat(self, messages, tools, max_tokens=None):
        body = {"model": self.model, "messages": to_openai(messages), "temperature": 0.6}
        if tools:
            body["tools"] = tools
        if max_tokens:
            body["max_tokens"] = max_tokens
        request = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {api_key()}"})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return from_openai(json.loads(response.read().decode("utf-8")))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise ProviderError(f"the server said {e.code}: {detail}") from None
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
            raise ProviderError(str(e) or type(e).__name__) from None
