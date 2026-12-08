# Deep Think replay fixtures

Keep only small, synthetic `*.evidence.json` fixtures here. Update
fixture-dependent tests when a fixture is replaced.

| Fixture | Coverage | Origin |
| --- | --- | --- |
| `synthetic-finance.evidence.json` | Quote, currency and quote time | Fabricated provider-shaped record; not market data. |
| `synthetic-travel.evidence.json` | Flight route, dates, fare and itinerary | Fabricated provider-shaped record; not a real offer. |
| `synthetic-ha-history.evidence.json` | Home Assistant temperature history and units | Fabricated history; no household data. |

Keep raw captures in a temporary directory outside the checkout. Use fabricated
inputs and remove local paths, device identifiers, timestamps from live runs,
and conversation history before sharing an example.

The synthetic fixtures check offline record handling, not whether tools can
retrieve real data or whether the report is useful. Validate real provider and
Home Assistant behavior separately using appropriate non-sensitive scenarios.
Do not add real private household or conversation history to the repository.
