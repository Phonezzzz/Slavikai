# S1 qualified local request size admission

`ModelConfig.input_budget_chars` on the guarded local route is the explicitly
configured limit of the serialized JSON request (ASCII escaped JSON with the
standard serializer; its character count is its UTF-8 byte count). It is **not**
a context window or tokenizer estimate. The verified token context and explicit
output token cap are separate requirements. No default byte cap is invented.

The pure native local payload builder is shared by context projection and
transport. The context pipeline retains its raw-history measurements, protected
manifest and tool-pair constraints. On a verified local route it additionally
measures the complete projected JSON (system injection, tools, provider envelope,
escaping and stream fields). It can refit the same original history at most four
times, without executing tools, generating, or persisting speculative checkpoints.
An impossible protected context fails closed. The transport guard repeats the
measurement on the actual payload before reservation/send on each attempt and
pins the configured cap in the route digest. Missing or exceeded limits are
refused as `model_input_budget_unknown` / `model_input_budget_exhausted`;
context projection may refuse earlier as `generation_transform_failed`.
The existing non-qualified prompt accounting and fallback behavior are unchanged.

Evidence: on synthetic real UI/Agent/Auto/ToolGateway wiring with an inert
loopback provider and synthetic process capability, a 12,000-character configured
limit previously allowed an 18,757-byte request. The regression proves no wire
request at that impossible limit and a complete goal and nine native schemas
within a 40,000-byte limit. Separate tests check exact escaping/boundary rejection
before reservation and fit of removable Cyrillic history without losing the
policy, original user goal or current clarification. These tests are not model
quality or context-token proofs. A real route must separately measure tokenizer
fit and actual usage; changing the byte cap alone does not establish that fit.
