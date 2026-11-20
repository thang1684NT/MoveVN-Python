# Assistant language and wire contract

All assistant endpoints remain internal, authenticated with `X-API-Key`. Python
does not authorize or execute booking/payment/cancellation tools. The backend owns
confirmed state, source validity and customer confirmation.

`replyLocale` is `vi` or `en`, defaulting to `vi` for older callers. The backend
resolves it for the accepted turn; Python follows that value even when the newest
message is only a name, number or “OK”. `/understand` also accepts `reply_locale`.
Replies, clarification questions and handoff wording use that locale. Old replies
are not translated or rewritten.

| Endpoint | Request contract | Output |
| --- | --- | --- |
| `/assistant/plan` | `taskCode`, up to 21 `history` entries, optional `state`, `replyLocale` | Read-only plan and optional `policyQuery` |
| `/assistant/complete` | Plan fields, up to 6 `sources`, up to 3 `toolResults` | `content`, source references, handoff suggestion |
| `/assistant/step` | Existing tool-agent fields, up to 7 `messages`, 30 scratch entries, `replyLocale`, optional `repairFeedback` | Tool calls or grounded final prose |
| `/assistant/understand` | Up to 21 history entries, rental state, displayed cars, focus, optional memory and locale | Existing snake-case NLU result, optional `slot_evidence` |
| `/assistant/retrieve` | Existing query/documents/indexed fields; optional locale | Exact versioned policy excerpts and source metadata |
| `/assistant/verify` | `content`, up to 6 complete `sources`, `replyLocale` | `supported`, `reasonCode` |

History entries accept `messageId`, `receivedAt`, `references` and `rentalPeriod`
in addition to role/content. Sources/documents explicitly accept policy key/scope,
effective timestamps, supersession, content hash and chunk ID. Sources also accept
`retrievedAt`. Unknown fields are still rejected. Metadata does not grant policy
authority; the backend continues to validate active version/effective dates.

The agent's repair feedback is `{reasonCode, rejectedKeys: [], instruction?}`.
It explains a grounding rejection without weakening the tool/confirmation rules.
State memory is context rather than fresh price, availability or completed actions.
Compaction preserves every supplied lightweight displayed reference and grounding
key, active slots, focus, pending question and the complete newest input. Older
prose and redundant tool evidence may be dropped. An indivisible oversized input
fails with `AI_INPUT_TOO_LARGE`; policy qualifiers are not cut in half.

The verifier uses the existing Admin `vehicle_chatbot` runtime/provider chain and
returns `SUPPORTED`, `UNSUPPORTED`, `NO_EVIDENCE` or `POLICY_CONFLICT`. An empty
source list returns `NO_EVIDENCE` without contacting the model. Verification keeps
complete excerpts, uses a short timeout and fails closed on invalid output or
provider failure. It checks translation equivalence without treating domestic
document requirements as proof of overseas licence/passport/IDP eligibility.

English policy questions retain their foreign-document qualifiers and use bilingual
topic terms in lexical fallback. Indexed retrieval still embeds the original query.
Topic expansion improves recall; it does not establish that a retrieved policy
answers the question. Foreign-customer eligibility requires approved CMS evidence.
Amounts remain VND; foreign currencies and ambiguous English numeric dates require
clarification. Rental times use Vietnam time (UTC+7).

## Validation

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_assistant_bilingual_contract.py tests/test_agent.py tests/test_rental_nlu.py tests/test_assistant.py tests/test_assistant_rag.py tests/test_assistant_paraphrases.py -q
.\.venv\Scripts\python.exe scripts/evaluate_assistant_bilingual.py
```

The fixture contains 30 paired Vietnamese/English scenarios (60 requests), including
multi-turn slot edits, displayed references beyond the sixth car, language changes,
foreign documents, unsupported currencies, dates, policies and booking clarification.
The default runner validates fixtures/contracts offline. Mocked tests establish
protocol behavior and safety boundaries; neither result measures model fluency or
semantic accuracy.

`tests/fixtures/assistant_csharp_wire.json` was captured from real backend client
serialization by `AssistantBilingualTests.Real_clients_emit_python_contract_fixture`.
It contains synthetic histories, state, nullable metadata and all six endpoint
bodies. FastAPI boundary tests consume these exact requests instead of recreating
a simplified Python-only payload. Regenerate it from the backend test when shared
contracts change.

`scripts/evaluate_assistant_bilingual.py --live` explicitly runs the synthetic NLU
targets against the configured provider without executing business tools. Compare
VI/EN scores and manually review full conversation outputs, citations, limitations
and handoff before rollout. No live quality score is claimed by fixture validation.

For actual output evaluation, run:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_assistant_bilingual.py --live-output --report artifacts/assistant-bilingual-output.json
```

This generates 60 real answers using the same 30 pairs with trusted synthetic
car/booking results or explicit synthetic policy sources. It executes no business
tools. Every pair has explicit citation/question/topic targets. Policy answers
also call the real sources-only verifier. Metrics are reported separately for VI
and EN: reply language, citations, policy support, grounded numbers/prices, unknown
availability, invented actions and the expected next clarification/topic. `--limit 4`
runs two pairs; combine `--live --live-output` to run input and output evaluations.

Automatic language/topic/numeric checks are conservative heuristics, not a fluency
or factuality judge. The optional JSON report keeps synthetic answers, source
references and failed gates for manual review. These sources are test fixtures,
not approved customer policies. If the runtime is unavailable the runner exits
with code 2 and explicitly reports that no live quality score was measured.
