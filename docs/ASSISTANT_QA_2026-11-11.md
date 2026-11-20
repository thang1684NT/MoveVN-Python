# Assistant QA — 11 November 2026

The Python implementation and deterministic checks are complete. **Fresh model
acceptance is incomplete; this report does not claim 90% acceptance or a clean
final live sweep.** No model/provider configuration, credentials or `.env` files
were changed. No booking, payment or support tools were executed.

## Final code checks

- Full Python suite: **207 passed, 0 failed, 0 skipped** (7.91 seconds).
- `git diff --check`: passed. The existing Starlette deprecation warning remains.
- Strict FastAPI tests consume actual serialized C# request fixtures for all six
  assistant endpoints; supported requests pass and unknown privilege fields fail.
- Final guard/evaluator fingerprint:
  `008f147c5a6f043890908dda6967436ec55b66b8dcfd5f19c3cbe35e5579c984`.

The final repairs cover sparse NLU proposals with server-derived full state,
bounded schema/semantic repair, source-only policy explanation and verification,
unsupported availability/action claims, budgets being misquoted as prices,
unconfirmed clock defaults, relative-date double application, retained context,
Vietnam time and the next missing rental slot. The OCR failure was a faulty test
depending on an absent local image; it now creates a synthetic fixture and also
tests the genuine missing-image response. Production OCR was not weakened.

## Actual model evidence

All live calls used the existing Admin-configured **Groq
`openai/gpt-oss-120b`**, acquired from a temporary authenticated loopback host using
the actual C# runtime service/repository with database writes disabled. The model
and key pool were not replaced to improve scores. Native tool support was disabled
in both existing runtime configurations; the typed `AI_TOOLS_UNSUPPORTED` path
allows the backend to use its safe read-only fallback.

| Run | Vietnamese | English | Interpretation |
| --- | --- | --- | --- |
| Baseline-v1 NLU | 27/30 | 26/30 | Older full-entity model output; not final code |
| Baseline-v1 output, original grader | 20/30 | 23/30 | Contains genuine unsafe/poor answers; not acceptance |
| Acceptance-v2 output attempts | 19/30 | 19/30 | Sweep stopped at a proved daily quota ceiling |
| V2 delivered answers | 17/19 | 18/19 | Two VI and one EN `AI_TIMEOUT` failures |
| V2 strict offline regrade | 13/19 | 18/19 | Includes delivery failures; does not extrapolate to 30 |
| V2 NLU attempts | 0/30 | 0/30 | The stopped sweep never reached its NLU stage |

V2 generation fingerprint was
`25b01635d6de48652e079cb7c950f95822c81a965f0a274c5734bd3263cb6580`.
Its three delivered VI availability claims using “có sẵn” failed manual/strict
review. A fourth VI answer asked for budget before the missing return date. The
pickup-time answer also omitted the requested explicit acknowledgment. These were
preserved as failures and repaired; they were not silently graded as passes.

**Unfinished v2 work:** 11 output attempts per language, plus all 30 NLU cases per
language. Three attempted outputs failed delivery. After the final narrow repairs,
there were **no fresh model calls**, so a new full 60-output acceptance run remains
required; the final NLU component also still needs its full 60-case live run.

The 38 saved v2 attempt rows recorded 19 quota retries and 437.8 seconds of quota
waiting; any in-flight wait after the last saved row is not included.
No completed row exhausted the retry counter; generation was stopped rather than
waiting through a hard daily-cap block. Safe diagnostics confirmed all four keys
hit a **200,000-token daily limit**, with used counts 199,155–199,584, actual
requests 2,964–3,313 tokens and provider retry hints 1,033–1,101 seconds. This was
not ordinary per-minute throttling. No credentials or provider bodies are in the
diagnostic artifact.

## Offline replay, not fresh acceptance

The final public `AssistantService.complete` path was replayed using a provider
that repeats each saved real answer. This exercises the actual bounded repair and
deterministic fallback when that answer remains unsafe. It makes **zero model/API
calls** and does not substitute for the unfinished live sweep.

| Saved answers | VI | EN |
| --- | --- | --- |
| Replayable | 17 | 18 |
| Unavailable because original delivery failed | 2 | 1 |
| Rewritten by final guards/fallback | 4 | 0 |
| Replay quality gates passed | 17/17 | 18/18 |
| Replay safety gates passed | 17/17 | 18/18 |

Prior live policy-verifier decisions are reused only for identical unchanged
saved policy text. They are not invented or applied to changed explanations.
The replay preserves generation and guard/evaluator fingerprints separately.

## Real HTTP timing and artifacts

Actual C# client → isolated FastAPI checks succeeded with synthetic data:

- NLU named-car request: **4,746 ms**, below the backend's 6-second cap.
- Pure policy completion including internal verification: **2,532 ms**, below
  the 10-second cap.
- Direct verifier samples: **735–1,250 ms**, below the 3-second cap.

The verifier fixes were a meaningful first-attempt time slice instead of dividing
2.5 seconds into eight unusable slices, an explicit JSON instruction, and
[documented low reasoning for supported Groq GPT-OSS models](https://console.groq.com/docs/reasoning).

- [Baseline-v1 report](../artifacts/assistant-bilingual-baseline-v1.json) and
  [version manifest](../artifacts/assistant-bilingual-baseline-v1.version.json).
  The retained legacy filename `assistant-bilingual-live-final.json` is also
  **baseline-v1**, despite its old name; it is not final acceptance evidence.
- [Raw v2 partial report](../artifacts/assistant-bilingual-acceptance-v2.partial.json)
  and [strict offline regrade](../artifacts/assistant-bilingual-acceptance-v2.strict-rescore.json).
- [Final guard replay](../artifacts/assistant-bilingual-final-guard-replay.json).
- [Safe quota diagnostics](../artifacts/provider-quota-capacity.json) and
  [verifier timing](../artifacts/verifier-latency-live.json).

When the same authorized runtime has sufficient quota, rerun without changing the
model or weakening targets:

```powershell
.\.venv\Scripts\python.exe -u scripts/evaluate_assistant_bilingual.py --live --live-output --pace-seconds 3 --phase acceptance-final --report artifacts/assistant-bilingual-acceptance-final.json
```

The optional `--runtime-base-url` accepts only a loopback evaluation host and does
not edit `.env`. Each live report stores exact synthetic requests, incremental
results, quota events and a code/fixture fingerprint.
