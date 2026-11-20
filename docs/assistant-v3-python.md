# Assistant V3 Python contracts and verification

The existing `/assistant/plan`, `/understand`, `/step`, `/retrieve`, and `/complete`
endpoints and provider/key fallback executor remain in use. Internal API-key auth
is required. `X-Assistant-Budget-Ms` is an optional integer in `1..60000` and creates
one request-local monotonic deadline, including runtime lookup and every repair.
Omitted headers retain the existing per-operation caps. The backend must subtract
queue wait and previous stages before forwarding the remaining budget.

The optional authenticated `X-Assistant-Accepted-At` header accepts an ISO8601 UTC
timestamp (`Z` or `+00:00`). Relative dates use that accepted turn's Vietnam date,
including when queued processing crosses midnight. Missing headers use request
entry time. `currentUtc` remains the real processing/freshness clock. NLU's explicit
`current_date` remains supported; the backend must derive it from the same turn.

Every assistant response includes `X-Assistant-Tokens` (known cumulative LLM tokens)
and `X-Assistant-Usage-Complete` (`true`/`false`), including expected HTTP errors.
Counts include schema/source repairs, fallback providers and native-agent size
retries. Missing, invalid or unavailable usage marks the request incomplete; its
integer header is then only the known subtotal, never a measured zero. Requests
with no LLM attempt legitimately report zero/complete. Ledgers are request-local.
This is an LLM-token proxy, not money or embedding usage; incomplete samples must
not qualify for rollout cost comparisons.

`POST /assistant/verify` adds a conservative high-risk policy prose verifier. It
accepts `{content,sources}` and returns `{supported,reasonCode}` with a fixed schema,
a shared three-second cap, and no tools/admin completion schema. Unsupported,
unavailable or unverified prose must become a verified excerpt/card partial in the
backend; it must never pass through unchanged. This extra model check is not a
formal proof of entailment; fail-closed backend handling is essential.

Additive fields:

- Planner request: optional `state`; response: optional `intent`. Latest user input
  and critical state/display order survive compaction; oversized input fails with
  `AI_INPUT_TOO_LARGE` instead of losing the end of the question.
- NLU: optional snake-case `slot_evidence`, keyed by changed field, with `origin`,
  `evidence_text`, `dependencies`. Explicit evidence must quote the latest user
  message. Assumed booking identity/times are rejected. Derived evidence still
  requires backend verification; model evidence never authorizes an action.
- Policy evidence: optional `policyKey`, `policyScope`, `effectiveFromUtc`,
  `effectiveToUtc`, `supersedesPageId`, `contentHash`, `chunkId`. Citations retain
  `{id,version}`. Draft/inactive/future/expired evidence is excluded; explicit
  supersession resolves lineage. Conflicting current pages with the same nonblank
  key and scope return `AI_POLICY_CONFLICT`. Unkeyed legacy pages are not grouped.

Indexed readers access optional CMS metadata through `to_jsonb`, allowing Python
readers to deploy before CMS migrations. Reindexing repairs previously omitted
long clauses even when the page content hash is unchanged. No schema migration is
required in this repository. Backend must recheck eligibility when saving answers.

Privacy filtering removes normalized aliases for credentials, contact/identity,
private addresses and confirmation/payment tokens before model calls. It also
masks common free-text emails, phone numbers, labelled secrets and tokens. Stored
NLU identity/contact state is preserved locally, not sent to the provider. This is
defense in depth; arbitrary unlabeled secrets and all personal information cannot
be recognized perfectly. Backend authorization and safe rendering remain required.

## Synthetic corpus

`tests/fixtures/assistant_v3_dialogues.jsonl` contains 200 synthetic dialogues,
including 50 with at least 20 customer turns, across 10 scenario categories.
Fixtures cover greeting re-entry, scope recovery, retained filters, date ambiguity,
ordinal references, mixed policy/search, privacy, injected reviews, unavailable
lookups and conflicting policies. They contain no real customer data.

Run corpus validation without provider calls:

```powershell
.\.venv\Scripts\python.exe scripts/assistant_eval.py
```

The CLI's offline report validates dataset coverage; it does **not** measure model
quality. `--generate` regenerates the checked-in corpus deterministically.

Live evaluation is explicitly opt-in and requires isolated test credentials in
`MOVEVN_EVAL_PROVIDER`, `MOVEVN_EVAL_MODEL`, `MOVEVN_EVAL_API_KEY` (optional
`MOVEVN_EVAL_BASE_URL`). It never loads `.env`, production runtime config, a database
or executable business tools. Only planner/completer calls over synthetic fixtures
are made, so it cannot create bookings, cancellations or payments.

```powershell
.\.venv\Scripts\python.exe scripts/assistant_eval.py --live --limit 5 --output .cache/assistant-eval.json
```

Live checks report automated intent/tool/filter/citation/privacy invariants and
latency. They are not human quality judgements or comprehensive factuality scoring.
The standalone CLI does not aggregate provider billing/currency costs and marks
them unmeasured. Token proxy headers are captured at the internal HTTP boundary
for backend rollout comparisons. Live benchmarks have not been run as part of
this change.

## Tests without dotenv

```powershell
@'
from app.core.config import Settings
Settings.model_config['env_file'] = None
import pytest
raise SystemExit(pytest.main(['tests', '-q', '--disable-warnings']))
'@ | .\.venv\Scripts\python.exe -
```

The new V3 tests use mocked providers, database connections and clocks. Keep the
existing PostgreSQL/Mongo and real-provider integration checks in the backend;
these Python tests do not establish production end-to-end quality or latency.

Timeout recovery shares one deadline across all configured credentials. Exact
duplicate model/key/settings candidates are skipped. Independent models retain
a fallback window. When only one model family remains, reserve 30% once for a
different credential only if that window is at least three seconds; otherwise
keep a single usable attempt. This does not recover a provider-wide outage or
quota shared by all credentials. No new model or provider is added implicitly.

Regression validation: 234 Python tests passed (one unrelated optional vision
test excluded); Web Assistant/Admin 24 tests and TypeScript checks passed.
The timeout explanation is rendered once beside the failed message, including
after history reload. These checks use synthetic providers and mocked Web APIs.

Budget-follow-up regression (2026-10-28): the unchanged live planner took 9.39s
and returned a clarification with no search for a daily-budget edit. The updated
assistant requests low reasoning effort only for Groq GPT-OSS 20B/120B
([provider contract](https://console.groq.com/docs/reasoning)), and explicitly
inherits the established budget basis. After restarting Python, two live plans
kept seven seats, changed dailyPriceTo to 2000000 and omitted incomplete dates,
in 1.81s and 1.95s. Completion using a real public catalog result took 1.38s.
These are limited read-only smoke checks, not end-to-end latency certification.
Python regression suite: 237 passed, one unrelated optional vision test excluded.
Backend targeted suite: 43 passed, zero skipped, including planning reserve and
empty-catalog rendering. Planning now has a maximum 18s within the existing
shared reasoning budget and finalization reserve; the overall deadline is unchanged.

Conversation context correction (2026-10-28): planner and completion now consume
the complete Backend window (up to ten preceding turns plus the latest message),
including completion repair. The configured default context budget is 24000
UTF-8 bytes; the previous implementation silently capped it at 12000. Under
pressure, old assistant prose is discarded before literal customer requirements;
the newest message is never cut. Remaining truncation is marked contextLimited.
The native agent accepts up to 21 messages and follows the same preference in
its normal and 413-repair paths. Deploy this Python reader before the Backend
writer that sends more than seven agent messages.

Backend history retains customer text from failed terminal turns, without adding
an assistant answer for those failures. A timeout does not retract a request.
No model-generated summary is promoted into confirmed customer state.
Regression validation: 242 Python tests passed (one unrelated optional vision
test excluded); 68 targeted Backend tests passed, zero skipped. New cases cover
requirements older than five messages, repairs, context pressure, and a failed
turn followed by a budget edit. These are boundary tests with mocked providers;
they do not establish unrestricted recall or real-model dialogue quality.

Booking form prefill: the read-only planner may include optional `rentalPeriod`
with `startAt`/`endAt` (date-only or timezone-aware timestamp) and exact
`startEvidence`/`endEvidence` substrings from customer messages. Backend bounds
and validates dates and verifies the quoted customer text before exposing this
as display-only response metadata. It never updates confirmed state or performs
a booking. An incomplete date pair stays out of availability search while the
known day remains available for the form. Missing times remain empty.

Web accepts native/legacy date aliases in card filters, reads conversation dates
even when an older draft exists, and retains the clicked vehicle. Manual edits
are preserved while the form is open. Customer review, preflight and explicit
transaction confirmation are still required. Validation: 243 Python tests,
71 targeted Backend tests, and 52 Web desktop/mobile tests passed; one optional
vision test excluded. A live-model check for this addition was unavailable
because the local runtime-config Backend was not listening on port 5171.

Runtime recovery audit (2026-10-28): the Python listener was still running an
older module without reload, so successful source tests had not changed the
user's live responses. The listener was replaced on the same port and configured
to watch only `app`, with a bounded graceful shutdown during development reload.
Read-only live probes then reproduced two model problems: an invented narrative
date and a valid filtered search rejected solely because `query` was blank.
Structured read tools now normalize a missing/blank/null search keyword without
loosening tool permissions; blank requests with no tool or policy still fail.
The date prefill schema names its fields explicitly, normalizes model-assigned
relative-day evidence, and keeps only customer-backed clock values.

Backend renders ordinary, unrelaxed, policy-free catalog results directly from
the verified tool DTO, avoiding a second model call that could rewrite dates or
prices. Mixed policy requests, comparisons, and relaxed searches retain model
generation and its checks. Prior form dates stay labelled unconfirmed in history;
an older vehicle card uses the latest chat date correction when opened.
The live probes are limited read-only checks, not a complete authenticated user
session or production-quality benchmark.

Final recovery checks: 250 Python tests passed (one unrelated optional vision
test excluded), 73 targeted Backend tests passed, and 54 Web desktop/mobile tests
passed. The rebuilt Backend and reloaded Python both returned healthy. A live
budget follow-up retained seven seats and the previous pickup day, changed only
the daily budget to 2000000, and planned successfully in 4.01s. Other live probes
exposed provider variability and a rate-limit response; these results do not
certify production SLOs or the user's complete authenticated session.
