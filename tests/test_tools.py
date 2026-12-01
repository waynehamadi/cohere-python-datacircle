"""Offline tests: the tools against a stand-in for Datacircle's API on 127.0.0.1, by run(), call() and call_all() on
cohere's own tool calls, sent by ClientV2's chat and chat_stream and AsyncClientV2's to a stand-in for Cohere's v2 chat
through base_url."""

import asyncio
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import stand_in  # noqa: E402

import cohere  # noqa: E402

from cohere_datacircle import (  # noqa: E402
    TOOL_NAMES,
    acall,
    acall_all,
    call,
    call_all,
    collect_tool_calls,
    datacircle_tools,
    run,
)
from cohere_datacircle import _api  # noqa: E402

PLAN = {"api": "Employee email", "rank": 1, "provider": "Hunter", "plan": "Starter", "score": 80.1, "perThousand": 4.9,
        "page": "https://datacircle.dev/x", "terms": "long", "aggregators": ["a"]}
SEEN = []
BUSY = []
MODEL = "command-a-03-2025"


def api(path, query, headers):
    SEEN.append((path, query, headers.get("User-Agent"), headers.get("Accept-Encoding")))
    if path == "/v1/plans" and query.get("query") == "busy" and not BUSY:
        BUSY.append(1)
        return 429, {"error": "slow down"}, {"Retry-After": "1"}
    if path == "/v1/apis":
        return 200, [{"api": "Employee email", "slug": "email-finder", "plans": 9, "providers": 3, "extra": 1},
                     {"api": "Employee profile", "slug": "linkedin-profile", "plans": 4, "providers": 2}], {}
    if path == "/v1/apis/email-finder/best":
        return 200, {"api": "Employee email", "slug": "email-finder", "total": 1, "plans": [PLAN]}, {}
    if path.startswith("/v1/apis/"):
        return 404, {"error": "no API has the slug nope", "slugs": ["email-finder", "linkedin-profile"]}, {}
    if path == "/v1/plans" and query.get("query") == "down":
        return 503, {"error": "down for a minute"}, {}
    if path == "/v1/plans":
        return 200, {"total": 1, "offset": 0, "plans": [PLAN]}, {}
    if path == "/v1/providers/bright-data":
        # plans=best: each API's best plan alone and planCount, as the API gives them once asked
        return 200, {"provider": "Bright Data", "slug": "bright-data", "website": "https://brightdata.com",
                     "apis": [{"api": "Employee email", "slug": "email-finder", "rank": 7, "sheetPage": "s",
                               "plans": [dict(PLAN, rank=7, plan="A")], "planCount": 2}]}, {}
    if path == "/v1/providers/hunter":
        # an API that leaves plans=best out gives every plan and no planCount
        return 200, {"provider": "Hunter", "slug": "hunter", "website": "https://hunter.io",
                     "apis": [{"api": "Employee email", "slug": "email-finder", "rank": 1, "sheetPage": "s",
                               "plans": [dict(PLAN, rank=9, plan="B"), dict(PLAN, rank=1, plan="A"), dict(PLAN, rank=None)]}]}, {}
    return 404, {"error": "no provider has this slug"}, {}


@pytest.fixture(scope="module", autouse=True)
def server():
    made = stand_in.start(api)
    before = _api.BASE_URL
    _api.BASE_URL = f"http://127.0.0.1:{made.server_address[1]}/v1"
    yield f"http://127.0.0.1:{made.server_address[1]}"
    _api.BASE_URL = before
    made.shutdown()


@pytest.fixture
def client(server):
    return cohere.ClientV2(base_url=server, api_key="test")


def calls_made(name, arguments):
    SEEN.clear()
    return json.loads(run(name, arguments)), list(SEEN)


def field(item, key):
    return item.get(key) if isinstance(item, dict) else getattr(item, key)


def add_two_numbers(a, b):
    return int(a) + int(b)


ADD = {"type": "function", "function": {"name": "add_two_numbers", "description": "Adds two numbers.", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}


def test_definitions():
    tools = datacircle_tools()
    assert [tool["function"]["name"] for tool in tools] == TOOL_NAMES == [
        "datacircle_list_apis", "datacircle_best_plans", "datacircle_search_plans", "datacircle_provider"]
    for tool in tools:
        assert tool["type"] == "function" and "https://datacircle.dev" in tool["function"]["description"]
        assert tool["function"]["parameters"]["type"] == "object"
        assert not stand_in.UNSUPPORTED & set(stand_in.keys_in(tool["function"]["parameters"]))
    search = tools[2]["function"]["parameters"]["properties"]
    assert search["sort"]["enum"] == ["score", "provider", "price"] and "1 to 50" in search["limit"]["description"]
    assert tools[1]["function"]["parameters"]["required"] == ["slug"]
    assert [tool["function"]["name"] for tool in datacircle_tools(["datacircle_provider"])] == ["datacircle_provider"]
    tools[0]["function"]["description"] = "changed"
    assert datacircle_tools()[0]["function"]["description"] != "changed"
    with pytest.raises(ValueError):
        datacircle_tools(["nope"])
    with pytest.raises(TypeError):
        datacircle_tools("datacircle_provider")


def test_each_tool_calls_the_api_gzipped():
    answer, seen = calls_made("datacircle_list_apis", {"query": "profile", "limit": 1})
    assert answer == {"total": 1, "apis": [{"api": "Employee profile", "slug": "linkedin-profile", "plans": 4, "providers": 2}]}
    assert seen == [("/v1/apis", {}, "cohere-datacircle/0.1.0", "gzip")]
    answer, seen = calls_made("datacircle_best_plans", '{"slug": "Email Finder", "limit": 3}')
    assert seen[0][:2] == ("/v1/apis/email-finder/best", {"limit": "3"})
    assert answer["plans"] == [{key: PLAN[key] for key in ("api", "rank", "provider", "plan", "score", "perThousand", "page")}]
    answer, seen = calls_made("datacircle_search_plans", {"api": "email-finder", "query": "hunter", "sort": "price",
                                                          "limit": "2", "offset": 1, "unknown": 1})
    assert seen[0][:2] == ("/v1/plans", {"api": "email-finder", "query": "hunter", "sort": "price", "limit": "2", "offset": "1"})
    best = {"plan": "A", "score": 80.1, "perThousand": 4.9, "page": "https://datacircle.dev/x"}
    answer, seen = calls_made("datacircle_provider", {"slug": "Bright Data"})
    assert seen[0][:2] == ("/v1/providers/bright-data", {"plans": "best"})
    assert answer["apis"] == [{"api": "Employee email", "slug": "email-finder", "rank": 7, "plans": 2, "best": best}]
    assert answer["total"] == 1
    answer, _ = calls_made("datacircle_provider", {"slug": "hunter"})
    assert answer["apis"] == [{"api": "Employee email", "slug": "email-finder", "rank": 1, "plans": 3, "best": best}]


def test_refusals_in_the_apis_words():
    answer, _ = calls_made("datacircle_best_plans", {"slug": "nope"})
    assert "404" in answer["error"] and "email-finder, linkedin-profile" in answer["error"]
    assert "datacircle_search_plans with its name as query" in answer["error"]
    answer, _ = calls_made("datacircle_provider", {"slug": "email-finder"})
    assert "404" in answer["error"] and "datacircle_best_plans with the API's slug" in answer["error"]
    answer, _ = calls_made("datacircle_search_plans", {"query": "down"})
    assert "503" in answer["error"] and "down for a minute" in answer["error"]
    answer, seen = calls_made("datacircle_best_plans", {"slug": "email-finder", "limit": 51})
    assert answer == {"error": "limit must be from 1 to 50, not 51"} and seen == []
    answer, seen = calls_made("datacircle_search_plans", {"offset": -1})
    assert answer == {"error": "offset must be 0 or more, not -1"} and seen == []
    answer, seen = calls_made("datacircle_search_plans", '{"sort": "cheapest"}')
    assert "sort must be score, provider or price" in answer["error"] and seen == []
    assert "no JSON object" in json.loads(run("datacircle_provider", "{oops"))["error"]
    assert "Give a provider's slug" in json.loads(run("datacircle_provider", None))["error"]
    with pytest.raises(ValueError):
        run("nope", {})
    started = time.monotonic()
    answer, seen = calls_made("datacircle_search_plans", {"query": "busy"})
    assert answer["total"] == 1 and len(seen) == 2 and time.monotonic() - started >= 1


def test_call_on_coheres_tool_calls(client):
    response = client.chat(model=MODEL, messages=[{"role": "user", "content": (
        'CALL datacircle_best_plans {"slug": "email-finder"}\nCALL add_two_numbers {"a": 1, "b": 2}\n'
        'CALL datacircle_provider {"slug": "bright-data"}')}], tools=[*datacircle_tools(), ADD])
    tool_calls = response.message.tool_calls
    assert type(tool_calls[0]).__name__ == "ToolCallV2" and response.finish_reason == "TOOL_CALL"
    first = call(tool_calls[0])
    assert first == {"role": "tool", "tool_call_id": tool_calls[0].id, "content": first["content"]}
    assert json.loads(first["content"])["plans"][0]["provider"] == "Hunter"
    assert call(tool_calls[1]) is None
    ids = [tool_calls[0].id, tool_calls[2].id]
    assert [m["tool_call_id"] for m in call_all(response)] == ids
    assert [m["tool_call_id"] for m in call_all(response.message)] == ids
    assert json.loads(call_all(tool_calls)[1]["content"])["slug"] == "bright-data"
    assert [m["tool_call_id"] for m in call_all(tool_calls[2:])] == [ids[1]] and call_all(None) == []
    assert call_all({"role": "assistant", "tool_calls": [{"id": "x_1", "type": "function", "function": {
        "name": "datacircle_list_apis", "arguments": "{}"}}]})[0]["tool_call_id"] == "x_1"
    assert asyncio.run(acall(tool_calls[1])) is None
    assert [m["tool_call_id"] for m in asyncio.run(acall_all(response))] == ids


def stream_turn(events):
    text, plan, calls = "", "", []
    for event in events:
        if event.type == "content-delta":
            text += event.delta.message.content.text or ""
        if event.type == "tool-plan-delta":
            plan += event.delta.message.tool_plan or ""
        collect_tool_calls(calls, event)
    return text, plan, calls


def chat_loop(client, question, tools, stream=False):
    """The README's loop: ask, run each call (ours with call(), the app's own itself), ask again, till an answer."""
    messages = [{"role": "user", "content": question}]
    for _ in range(4):
        if stream:
            text, plan, calls = stream_turn(client.chat_stream(model=MODEL, messages=messages, tools=tools))
        else:
            message = client.chat(model=MODEL, messages=messages, tools=tools).message
            text = "".join(item.text for item in message.content or [] if item.type == "text")
            plan, calls = message.tool_plan, message.tool_calls or []
        if not calls:
            return text
        messages.append({"role": "assistant", "tool_plan": plan, "tool_calls": calls})
        for tool_call in calls:
            result = call(tool_call)
            if result is None:
                function = field(tool_call, "function")
                result = {"role": "tool", "tool_call_id": field(tool_call, "id"),
                          "content": [{"type": "document", "document": {"data": json.dumps(
                              {"sum": add_two_numbers(**json.loads(field(function, "arguments")))})}}]}
            messages.append(result)
    raise AssertionError("no answer after 4 turns")


QUESTION = ('CALL datacircle_best_plans {"slug": "email-finder", "limit": 1}\nCALL add_two_numbers {"a": 1, "b": 2}\n'
            'CALL datacircle_list_apis {"query": "profile"}')


@pytest.mark.parametrize("stream", [False, True])
def test_chat_beside_an_apps_own_tool(client, stream):
    stand_in.REQUESTS.clear()
    answer = chat_loop(client, QUESTION, [*datacircle_tools(), ADD], stream)
    assert answer.startswith("DONE ") and '"Hunter"' in answer and '{"sum": 3}' in answer and "linkedin-profile" in answer
    sent = stand_in.REQUESTS
    assert [r["wrong"] for r in sent] == [None, None] and all(bool(r["body"].get("stream")) == stream for r in sent)
    assert all(r["path"] == "/v2/chat" and r["authorization"] == "Bearer test" for r in sent)
    assert [tool["function"]["name"] for tool in sent[0]["body"]["tools"]] == TOOL_NAMES + ["add_two_numbers"]
    assert sent[0]["body"]["tools"][2]["function"]["parameters"] == datacircle_tools()[2]["function"]["parameters"]
    assistant = [m for m in sent[1]["body"]["messages"] if m["role"] == "assistant"][0]
    assert assistant["tool_plan"] == stand_in.PLAN and all(set(c) == {"id", "type", "function"} for c in assistant["tool_calls"])
    tool_messages = [m for m in sent[1]["body"]["messages"] if m["role"] == "tool"]
    assert len(tool_messages) == 3 and isinstance(tool_messages[0]["content"], str)
    assert json.loads(tool_messages[0]["content"])["plans"][0]["provider"] == "Hunter"


def test_an_unanswered_call_is_refused(client):
    """Cohere's API takes no turn while a call has no tool message: call_all() leaves the app's own calls to it."""
    stand_in.REQUESTS.clear()
    messages = [{"role": "user", "content": QUESTION}]
    message = client.chat(model=MODEL, messages=messages, tools=[*datacircle_tools(), ADD]).message
    messages += [{"role": "assistant", "tool_plan": message.tool_plan, "tool_calls": message.tool_calls}, *call_all(message)]
    with pytest.raises(cohere.core.api_error.ApiError) as refused:
        client.chat(model=MODEL, messages=messages, tools=[*datacircle_tools(), ADD])
    assert refused.value.status_code == 400 and "3 tool calls but 2 tool results" in stand_in.REQUESTS[-1]["wrong"]


def test_a_refusal_goes_back_to_the_model(client):
    stand_in.REQUESTS.clear()
    answer = chat_loop(client, 'CALL datacircle_best_plans {"slug": "nope"}', datacircle_tools())
    assert "no API has the slug nope" in answer and "email-finder, linkedin-profile" in answer


@pytest.mark.parametrize("stream", [False, True])
def test_async_client_runs_the_calls_at_once(server, stream):
    stand_in.REQUESTS.clear()

    async def main():
        client = cohere.AsyncClientV2(base_url=server, api_key="test")

        async def turn(messages):
            if not stream:
                message = (await client.chat(model=MODEL, messages=messages, tools=datacircle_tools())).message
                return "".join(item.text for item in message.content or []), message.tool_plan, message.tool_calls or []
            text, plan, calls = "", "", []
            async for event in client.chat_stream(model=MODEL, messages=messages, tools=datacircle_tools()):
                if event.type == "content-delta":
                    text += event.delta.message.content.text or ""
                if event.type == "tool-plan-delta":
                    plan += event.delta.message.tool_plan or ""
                collect_tool_calls(calls, event)
            return text, plan, calls

        messages = [{"role": "user", "content": 'CALL datacircle_best_plans {"slug": "email-finder"}\n'
                                                'CALL datacircle_provider {"slug": "Bright Data"}'}]
        text, plan, calls = await turn(messages)
        if calls:
            messages.append({"role": "assistant", "tool_plan": plan, "tool_calls": calls})
            messages.extend(await acall_all(calls))
            text, plan, calls = await turn(messages)
        return text
    answer = asyncio.run(main())
    assert answer.startswith("DONE ") and "Hunter" in answer and "bright-data" in answer
    assert [r["wrong"] for r in stand_in.REQUESTS] == [None, None]


def test_collect_tool_calls_from_pieces():
    calls = []
    for event in [
            {"type": "message-start", "delta": {"message": {"role": "assistant"}}},
            {"type": "tool-plan-delta", "delta": {"message": {"tool_plan": "I will"}}},
            {"type": "tool-call-start", "index": 0, "delta": {"message": {"tool_calls": {
                "id": "datacircle_provider_1", "type": "function", "function": {"name": "datacircle_provider", "arguments": ""}}}}},
            {"type": "tool-call-delta", "index": 0, "delta": {"message": {"tool_calls": {"function": {"arguments": '{"sl'}}}}},
            {"type": "tool-call-delta", "index": 0, "delta": {"message": {"tool_calls": {"function": {"arguments": 'ug": "bright-data"}'}}}}},
            {"type": "tool-call-end", "index": 0},
            {"type": "tool-call-start", "index": 1, "delta": {"message": {"tool_calls": {
                "id": "add_two_numbers_2", "type": "function", "function": {"name": "add_two_numbers", "arguments": '{"a": 1}'}}}}},
            {"type": "tool-call-end", "index": 1},
            {"type": "message-end", "delta": {"finish_reason": "TOOL_CALL"}}, None]:
        assert collect_tool_calls(calls, event) is calls
    assert json.loads(json.dumps(calls)) == calls == [
        {"id": "datacircle_provider_1", "type": "function", "function": {"name": "datacircle_provider", "arguments": '{"slug": "bright-data"}'}},
        {"id": "add_two_numbers_2", "type": "function", "function": {"name": "add_two_numbers", "arguments": '{"a": 1}'}}]
    assert [json.loads(m["content"])["slug"] for m in call_all(calls)] == ["bright-data"]
