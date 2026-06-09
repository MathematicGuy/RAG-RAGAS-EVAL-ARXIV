# External Provider Smoke Error

## Error Name

`EXTERNAL_PROVIDER_SMOKE_ERROR`

## Symptom

The optional provider smoke tests failed during the normal local suite:

```text
requests.exceptions.ConnectionError: api.jina.ai ... WinError 10013
openai.APIConnectionError: Connection error
ModuleNotFoundError: No module named 'mistralai'
```

## Root Cause

Provider credentials can be present in `.env`, causing smoke tests to attempt live network calls. The managed environment can block outbound sockets. Optional SDKs can also be absent from the active conda environment.

## Verified Solution

Keep provider checks opt-in. Tests should skip unless both the matching credential is configured and `RUN_EXTERNAL_PROVIDER_SMOKE=1` is set. This preserves real provider smoke coverage when explicitly requested without making the offline suite fail.

## Paths To Avoid

- Do not run live Jina/OpenAI/OpenRouter/Mistral calls in the default unit suite.
- Do not treat missing optional provider SDKs as a core pipeline failure.
- Do not hardcode credentials in tests.
