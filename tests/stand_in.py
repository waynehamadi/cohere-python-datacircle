"""A stand-in on 127.0.0.1 for Cohere's v2 chat (POST /v2/chat), as cohere's ClientV2 and AsyncClientV2 reach one
through base_url, plain and streamed, and for Datacircle's API when asked.

Its wire is Cohere's own: snake_case keys (tool_calls, tool_plan, tool_call_id), a plain answer's message with
tool_plan and tool_calls or content blocks and finish_reason TOOL_CALL or COMPLETE, a stream of server-sent events
(message-start, tool-plan-delta, tool-call-start, tool-call-delta in pieces, tool-call-end, content-start,
content-delta, content-end, message-end), each with its event: line. The chat runs a script: the first user text holds
one or more lines `CALL <tool> <json arguments>`, and the model asks for those tools at once; once every call has its
result, it answers `DONE <each result's first 300 characters>`. As Cohere's API does, a request is refused with a 400
when a tool's schema holds a key Cohere's tools take no part of (minimum, maximum...), when a tool message's
tool_call_id is no call of the assistant message before it, when a reply's calls are not each answered, or when a tool
message's content is neither text nor a list of blocks; with a 401 when it holds no bearer key. Every request is kept in
REQUESTS: its path, its body, what was refused in it (None when nothing) and its authorization. Datacircle's answers
are sent gzipped when the request asks for it.
"""

import gzip
import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

REQUESTS: List[Dict[str, Any]] = []
UNSUPPORTED = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength", "minItems",
               "maxItems", "allOf", "oneOf", "not"}
PLAN = "I will call the tools the user asks for."
USAGE = {"billed_units": {"input_tokens": 1, "output_tokens": 1}, "tokens": {"input_tokens": 1, "output_tokens": 1}}


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "document":
                data = (block.get("document") or {}).get("data")
                parts.append(data if isinstance(data, str) else json.dumps(data))
            elif isinstance(block, dict):
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return ""


def keys_in(schema: Any):
    if isinstance(schema, dict):
        for key, value in schema.items():
            yield key
            if key != "properties" or not isinstance(value, dict):
                yield from keys_in(value)
            else:
                for prop in value.values():
                    yield from keys_in(prop)
    elif isinstance(schema, list):
        for item in schema:
            yield from keys_in(item)


def script(texts: List[str]) -> List[Tuple[str, str]]:
    for text in texts:
        found = re.findall(r"CALL (\w+) (\{.*?\})\s*$", text, re.M)
        if found:
            return found
    return []


def chat_view(body: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]], Optional[str]]:
    """The user's texts, the tool messages, and what Cohere's API would refuse in the request."""
    users, results, ids, answered, wrong = [], [], [], [], None
    for tool in body.get("tools") or []:
        function = tool.get("function") or {}
        if tool.get("type") != "function" or not function.get("name"):
            wrong = wrong or f"invalid tool: {json.dumps(tool)[:200]}"
        bad = sorted(UNSUPPORTED & set(keys_in(function.get("parameters"))))
        if bad:
            wrong = wrong or f"invalid tool {function.get('name')}: unsupported schema keys {bad}"
    for number, message in enumerate(body.get("messages", [])):
        role = message.get("role")
        if role != "tool" and ids and len(answered) != len(ids) and wrong is None:
            wrong = f"invalid request: {len(ids)} tool calls but {len(answered)} tool results"
        if role == "assistant":
            calls = message.get("tool_calls") or []
            for tool_call in calls:
                arguments = (tool_call.get("function") or {}).get("arguments")
                if wrong is None and not isinstance(arguments, str):
                    wrong = f"messages[{number}].tool_calls: arguments must be a string, not {arguments!r}"
            ids, answered = [tool_call.get("id") for tool_call in calls], []
        elif role == "tool":
            given, content = message.get("tool_call_id"), message.get("content")
            results.append({"tool_call_id": given, "content": text_of(content), "kind": type(content).__name__})
            answered.append(given)
            if wrong is None and given not in ids:
                wrong = f"invalid request: tool_call_id {given} is no tool call of the assistant message before it"
            elif wrong is None and not isinstance(content, (str, list)):
                wrong = "invalid request: a tool message's content must be a string or a list of content blocks"
        elif role == "user":
            users.append(text_of(message.get("content")))
    if ids and len(answered) != len(ids) and wrong is None:
        wrong = f"invalid request: {len(ids)} tool calls but {len(answered)} tool results"
    return users, results, wrong


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    api: Optional[Callable[[str, Dict[str, str], Dict[str, str]], Tuple[int, Any, Dict[str, str]]]] = None

    def log_message(self, *args: Any) -> None:
        pass

    def send(self, status: int, body: Any, content_type: str = "application/json", headers: Optional[Dict[str, str]] = None,
             squeeze: bool = False) -> None:
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        headers = dict(headers or {})
        if squeeze:
            data, headers["Content-Encoding"] = gzip.compress(data), "gzip"
        self.send_response(status)
        for key, value in {"Content-Type": content_type, "Content-Length": str(len(data)), **headers}.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if type(self).api is None or not url.path.startswith("/v1/"):
            return self.send(404, {"error": "no such path"})
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        status, body, headers = type(self).api(url.path, query, dict(self.headers))
        self.send(status, body, headers=headers, squeeze="gzip" in (self.headers.get("Accept-Encoding") or ""))

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        seen = {"path": self.path, "body": body, "wrong": None, "authorization": self.headers.get("Authorization")}
        REQUESTS.append(seen)
        if self.path.split("?")[0] != "/v2/chat":
            return self.send(404, {"message": f"unknown path {self.path}"})
        if len(self.headers.get("Authorization") or "") < 9:
            seen["wrong"] = "no api key supplied"
            return self.send(401, {"id": str(uuid.uuid4()), "message": "no api key supplied"})
        self.chat(body, seen)

    def chat(self, body: Dict[str, Any], seen: Dict[str, Any]) -> None:
        users, results, wrong = chat_view(body)
        if wrong is not None:
            seen["wrong"] = wrong
            return self.send(400, {"id": str(uuid.uuid4()), "message": wrong})
        found = script(users)
        answer = "DONE " + " | ".join(result["content"][:300] for result in results) if len(results) >= len(found) else None
        calls = [] if answer else [{"id": f"{name}_{uuid.uuid4().hex[:12]}", "type": "function",
                                    "function": {"name": name, "arguments": arguments}} for name, arguments in found]
        rid, finish = str(uuid.uuid4()), "TOOL_CALL" if calls else "COMPLETE"
        if not body.get("stream"):
            message = {"role": "assistant", "tool_plan": PLAN, "tool_calls": calls} if calls else \
                {"role": "assistant", "content": [{"type": "text", "text": answer}]}
            return self.send(200, {"id": rid, "message": message, "finish_reason": finish, "usage": USAGE})

        def event(data: Dict[str, Any]) -> str:
            return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n"

        def pieces(text: str, size: int) -> List[str]:
            return [text[i:i + size] for i in range(0, len(text), size)] or [""]

        events = [event({"id": rid, "type": "message-start", "delta": {"message": {
            "role": "assistant", "content": [], "tool_plan": "", "tool_calls": [], "citations": []}}})]
        if calls:
            events += [event({"type": "tool-plan-delta", "delta": {"message": {"tool_plan": part}}}) for part in pieces(PLAN, 12)]
            for index, tool_call in enumerate(calls):
                events.append(event({"type": "tool-call-start", "index": index, "delta": {"message": {"tool_calls": {
                    "id": tool_call["id"], "type": "function",
                    "function": {"name": tool_call["function"]["name"], "arguments": ""}}}}}))
                events += [event({"type": "tool-call-delta", "index": index, "delta": {"message": {"tool_calls": {
                    "function": {"arguments": part}}}}}) for part in pieces(tool_call["function"]["arguments"], 7)]
                events.append(event({"type": "tool-call-end", "index": index}))
        else:
            events.append(event({"type": "content-start", "index": 0, "delta": {"message": {"content": {"type": "text", "text": ""}}}}))
            events += [event({"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": part}}}})
                       for part in pieces(answer, 20)]
            events.append(event({"type": "content-end", "index": 0}))
        events.append(event({"type": "message-end", "delta": {"finish_reason": finish, "usage": USAGE}}))
        self.send(200, "".join(events), "text/event-stream")


def start(api: Optional[Callable[..., Tuple[int, Any, Dict[str, str]]]] = None) -> ThreadingHTTPServer:
    """The stand-in, serving on a free port of 127.0.0.1 in a thread; api answers GET /v1/... when given."""
    handler = type("StandIn", (Handler,), {"api": staticmethod(api) if api else None})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
