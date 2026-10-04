# Self-drive rental understanding

`POST /assistant/understand` implements the attached NLU JSON contract. It uses the
Admin-configured `vehicle_chatbot` provider and the same `X-API-Key` authentication
as the other internal assistant endpoints. It does not execute business tools.

Example request:

```json
{
  "current_date": "2026-09-30",
  "history": [{"role": "user", "content": "7 chỗ thì sao"}],
  "state": {
    "start_date": "2026-10-06",
    "end_date": "2026-10-08",
    "seat_count": 5,
    "transmission": "automatic"
  },
  "shown_cars": [],
  "focus_car_id": null
}
```

The response has `intent`, `confidence`, `entities`, `context_updates`,
`missing_required_information`, `action`, `search_query`, `needs_clarification`,
and `clarification_question`, all in snake_case. `entities` includes every field
from the specification, plus the requested `customer_name` and `phone_number`.
Unknown entities are null. Intents are extensible uppercase names; actions use the
specified allowlist. A single primary intent/action is returned, while all
constraints and policy topics are retained. The tool planners can issue multiple
lookups for the same message.

For the example, the model should return `context_updates: {"seat_count": 7}` and
keep both dates and the transmission in `entities`. The service checks that the
full entities agree with the supplied state plus the sparse patch. Omitted patch
fields are preserved; explicit null clears a field. Persist the validated
`entities` in the caller's conversation store and send them as `state` next time.
The endpoint itself is stateless. Do not treat a null in the full entity map as a
request to clear an unrelated server field.

`current_date` defaults to the current date at UTC+07:00. An explicit value supports
reproducible evaluation. Dates are validated calendar dates (`YYYY-MM-DD`), times
are `HH:mm`, and budgets are integer VND. Unknown rental duration and booking times
remain null. Incomplete availability, price and booking actions become one short
clarification. Browsing does not require dates. A specific booking change requires
a booking ID, while listing the customer's bookings does not.

Supply `shown_cars` in display order (`car_id`, `car_name`, optional `daily_price`)
and `focus_car_id` from trusted server state. A returned car ID must occur in that
context or the prior state. Names without known IDs require catalog search. Shown
prices help resolve references; they are not current quotes. Tool execution must
still check catalog visibility, booking ownership, availability and current prices.

The service validates model output and retries malformed responses once. Errors
use the existing safe `AI_*` codes. Invalid input gets HTTP 422. Context is bounded;
old dialogue may be dropped, but current state, shown order and the latest message
are preserved. An oversized latest message is rejected instead of truncated.

## Existing chat paths

The Python `/plan`, `/step` and `/complete` paths share the interpretation rules in
`app/services/rental_semantics.py`. They keep their existing output contracts;
they do not make an additional `/understand` call. The agent continues to use its
existing C# conversation state and confirmation flow. The legacy planner continues
to use conversation history and prior tool references.

The planner no longer overrides semantic results using keyword routing or regex
entity backfills. It supplies `policyQuery` for policy requests, including mixed
car-and-policy questions. C# retrieval uses this query instead of checking for
specific policy keywords. The optional field remains compatible with older plan
responses.

Assistant catalog searches enforce `Car`. Structured filters are authoritative so
the ordinary search parser cannot replace them or relax the car type. `keyword`
contains catalog names or location details only; generic browsing leaves it empty.
Both assistant paths support `dailyPriceTo` separately from the trip `priceTo`.
The backend converts a daily budget to the search's trip basis when dates exist;
this conversion is a customer constraint, never an authoritative quote.

NLU action labels do not authorize mutations. Existing backend checks and customer
confirmation remain responsible for bookings, cancellation and payment.

## Verification

From `MoveVN-Python`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rental_nlu.py tests/test_assistant_paraphrases.py tests/test_agent.py tests/test_assistant.py tests/test_assistant_rag.py -q
.\.venv\Scripts\python.exe scripts/evaluate_nlu.py
```

The unit tests use mock model responses to exercise contracts, state preservation,
normalization validation, reference checks, errors and routing boundaries. They do
not establish model language accuracy. `evaluate_nlu.py` sends 24 synthetic Vietnamese
cases to the configured model and checks dates, money, follow-up edits, car references,
policy intents and missing information. It performs no booking/database mutations.
Use `--limit 5` for a smaller run.

From `MoveVN-Backend`:

```powershell
dotnet test tests/MoveVN.Tests/MoveVN.Tests.csproj --no-restore --filter "FullyQualifiedName~Assistant" --verbosity quiet
```

The live semantic evaluation was attempted during implementation but could not
start because the Admin `vehicle_chatbot` runtime configuration was unavailable.
An isolated `ASSISTANT_TEST_DB` is also required for the existing PostgreSQL tests.
