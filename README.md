# cohere-datacircle

Find the best GTM APIs. We benchmark all the GTM APIs and we put the results on our website.

Our website: https://datacircle.dev

This package gives [Cohere's Python SDK](https://github.com/cohere-ai/cohere-python) four tools that call Datacircle's open API, https://api.datacircle.dev/v1. You pass the four Datacircle tools to `co.chat()` or `co.chat_stream()`. The package then runs each tool call the model returns. Our API needs no key and no account.

| Tool | What the tool gives | Call |
| --- | --- | --- |
| `datacircle_list_apis` | Every GTM API on Datacircle, with the API's slug, number of plans, number of providers and best plan | `GET /apis` |
| `datacircle_best_plans` | One API's plans, sorted by score out of 100, best first. Each plan comes with a rank and a price per 1,000 calls | `GET /apis/{slug}/best` |
| `datacircle_search_plans` | Plans that match a provider or plan name, on all APIs or on one API. You can sort them by score, provider or price | `GET /plans` |
| `datacircle_provider` | The APIs a provider sells, with the provider's rank and best plan on each API | `GET /providers/{slug}` |

## Install

```bash
pip install cohere-datacircle
```

cohere-datacircle works with the `ClientV2` and `AsyncClientV2` clients of `cohere` 5.13.5 and later, on Python 3.9 and later.

## Use the tools

Pass the tools to `co.chat()`. If the model calls a tool, add the model's message to `messages`. `call_all()` gives you the tool messages. Add the tool messages after the model's message. Call the model again. Repeat until the model stops calling tools:

```python
import cohere
from cohere_datacircle import call_all, datacircle_tools

co = cohere.ClientV2()
messages = [{"role": "user", "content": "Who are the 3 best providers for the email-finder API?"}]
response = co.chat(model="command-a-plus-05-2026", messages=messages, tools=datacircle_tools())

while response.message.tool_calls:
    messages.append({"role": "assistant", "tool_plan": response.message.tool_plan, "tool_calls": response.message.tool_calls})
    messages.extend(call_all(response))
    response = co.chat(model="command-a-plus-05-2026", messages=messages, tools=datacircle_tools())

print("".join(item.text for item in response.message.content if item.type == "text"))
```

Each tool message has `role: "tool"`, the call's id in `tool_call_id`, and the answer as JSON text in `content`.

## Use the tools with a stream

With `co.chat_stream()`, the model sends each tool call in several events. Pass every event to `collect_tool_calls()`. `collect_tool_calls()` puts the pieces of each call together:

```python
import cohere
from cohere_datacircle import call_all, collect_tool_calls, datacircle_tools

co = cohere.ClientV2()
messages = [{"role": "user", "content": "Which provider has the cheapest plan of the email-finder API?"}]

while True:
    text, tool_plan, calls = "", "", []
    for event in co.chat_stream(model="command-a-plus-05-2026", messages=messages, tools=datacircle_tools()):
        if event.type == "content-delta":
            text += event.delta.message.content.text or ""
        if event.type == "tool-plan-delta":
            tool_plan += event.delta.message.tool_plan or ""
        collect_tool_calls(calls, event)
    if not calls:
        break
    messages.append({"role": "assistant", "tool_plan": tool_plan, "tool_calls": calls})
    messages.extend(call_all(calls))

print(text)
```

## Use the tools with AsyncClientV2

With `AsyncClientV2`, use `await acall_all(response)`. `acall_all()` runs the calls at the same time. Your event loop keeps running.

```python
import asyncio

import cohere
from cohere_datacircle import acall_all, datacircle_tools


async def main():
    co = cohere.AsyncClientV2()
    messages = [{"role": "user", "content": "Which APIs does Bright Data sell?"}]
    response = await co.chat(model="command-a-plus-05-2026", messages=messages, tools=datacircle_tools())
    while response.message.tool_calls:
        messages.append({"role": "assistant", "tool_plan": response.message.tool_plan, "tool_calls": response.message.tool_calls})
        messages.extend(await acall_all(response))
        response = await co.chat(model="command-a-plus-05-2026", messages=messages, tools=datacircle_tools())
    print("".join(item.text for item in response.message.content if item.type == "text"))


asyncio.run(main())
```

## Use the Datacircle tools beside your own tools

You can put the Datacircle tools in the same list as yours: `tools=[*datacircle_tools(), my_tool]`.

`call()` runs one tool call. For your own tools, `call()` returns `None`. Your code then runs the tool itself:

```python
from cohere_datacircle import call

for tool_call in response.message.tool_calls or []:
    messages.append(call(tool_call) or my_tool_message(tool_call))
```

Cohere's API needs one tool message for each call. Answer every call before you call the model again.

To give the model fewer Datacircle tools, list the tool names: `datacircle_tools(["datacircle_best_plans"])`.

## Call a tool yourself

You can call each tool without a model. You get the JSON text of the tool's answer:

```python
import json

from cohere_datacircle import run

answer = json.loads(run("datacircle_best_plans", {"slug": "email-finder", "limit": 3}))
print(answer["plans"])
```

## What the model reads

Each tool gives the model a JSON object as text. Each plan comes with a rank, provider, plan, score, price per 1,000 (`perThousand`, in dollars) and a page on datacircle.dev. That page lists every field.

You can give a provider's name in place of a slug. The tool turns `Bright Data` into `bright-data`.

The tool returns `{"error": "..."}` with the API's message when the API gives no data, such as for an unknown slug. The error for an unknown API slug lists every valid slug. The tool checks each number from the model first. For a number out of range, the tool returns `{"error": "..."}` and makes no API call. If the network fails, the tool returns `{"error": "..."}` with the network error's message. The model can then call the tool again.

Cohere's API takes no `minimum` or `maximum` in a tool's schema. Each tool's description gives the range of each number instead. The tool checks each number against the range.

## Network

Each tool call makes one HTTPS GET request to https://api.datacircle.dev/v1 and nothing else. The request holds only the tool's own arguments: no key and nothing from your chats. The API takes up to 60 calls a minute from one IP address. The API can ask the tool to wait. The tool then waits once, for a minute at most. Each call uses only Python's standard library. Nothing goes to disk.

## Links

- Datacircle: https://datacircle.dev
- The API: https://datacircle.dev/api
- The API's spec: https://api.datacircle.dev/v1/openapi.json
- Every field of a plan: https://datacircle.dev/fields

MIT license.
