# 2. The API client stays one module

Date: 2026-12-08 · Status: accepted

## Context

`frontend/src/shared/api/client.ts` (about 200 lines) holds:

- the server's request and response types (`Weather`, `Verification`, `GenerateResult`, `Job`, `JobStep`, boxes);
- `ApiError`;
- the form builder;
- three calls: `generate`, `startJob` and `getJob`.

The 2026-12-08 architecture review asked whether to split it into types, job calls and the HTTP base.

## Decision

Keep it as one module. It mirrors one backend app (`backend/app/main.py`), so a change to the API changes one frontend file. Split, the same change would touch three files, plus the import lines of about 15 modules, with no gain in depth.

The behaviour (start, poll, fallback, errors) is tested through `shared/api/run.ts` with a fake `fetch`. That stays the test surface.

## Consequences

- Non-API values do not belong here. `DEFAULT_WEATHER`, a weather-settings default, moved to `shared/lib/presets.ts` (2026-12-08).
- Revisit this decision if the client grows a second backend, auth, or many more endpoints.
