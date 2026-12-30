# S1 strict local Ollama native route

The qualified local Qwen3:8b route uses literal-loopback HTTP `/api/chat`,
explicit verified context, instant/off, and a configured output limit and
serialized input cap. It sends `truncate=false`, `shift=false`, `think=false`,
`stream=false`, `options.num_ctx`, and `options.num_predict`. It does not
advertise provider-native streaming. The existing OpenAI-compatible adapter
remains unchanged for non-connected traffic, but connected Run admission
refuses it: the v0.32.9 OpenAI conversion does not propagate truncate/shift.
Native failures are not retried automatically, even when the response is a
known refusal. The previous durable reserve, STOP, unknown-receipt fencing,
and exact serialized input cap remain in force.

Native request history maps the recorded runtime tool-call ID and exact name
to the result, with object arguments instead of OpenAI's JSON string. Orphans,
missing results, and unsupported stateless history fail closed. Native response
IDs are optional: each accepted response call receives a unique local runtime
identity that persists in recorded history. Provider model/role/completion and
usage must be confirmed. A `length` completion is not a successful tool call
or final answer; reported usage is settled and the request fails.

Sources pinned to the installed Ollama release:
- https://github.com/ollama/ollama/blob/v0.32.9/openai/openai.go (`FromChatRequest`)
- https://github.com/ollama/ollama/blob/v0.32.9/server/prompt.go (`chatPrompt`)
- https://github.com/ollama/ollama/blob/v0.32.9/server/routes.go (native chat flags)
- https://github.com/ollama/ollama/blob/v0.32.9/api/types.go (native chat request)

No claim of local model quality or native service identity follows merely from
configuration. Exact isolated installed service, model artifact digest and
actual context must be checked before an autonomous trial. The native transport
refuses rather than silently discarding context; the input byte ceiling is not
a tokenizer. Independent real route proof is required.
