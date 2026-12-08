# 1. No server-state cache library (TanStack Query) in the frontend

Date: 2026-12-08 · Status: accepted

## Context

The frontend architecture rules say to keep API responses in a server-state cache such as TanStack Query, separate from client state. The 2026-12-08 architecture review asked whether WeatherGen should add one.

The frontend talks to the server in only three ways:

- `POST /api/jobs` starts a generation.
- `GET /api/jobs/{id}` is polled every 700 ms until the job ends.
- `POST /api/generate` is the fallback for an old server.

Nothing is read twice or shared between views. A job is useful only while it runs. Its result then becomes the user's data:

- a single result;
- a batch item (`createBatchRun`);
- a review item (`createReviewQueue`, saved in IndexedDB).

## Decision

No server-state cache library. One module per concern owns its server calls:

- `shared/api/run.ts` `runGeneration` owns start, poll, the fallback and the error text.
- The batch run and the review queue own what the user does with the results.

## Consequences

- No extra dependency, and no second copy of results beside the review queue's IndexedDB store.
- The "server cache separate from client state" rule is met differently: server responses are never stored as-is. They are turned into domain items by the module that owns them.
- If the app starts reading shared server data that several views need fresh (a job list, a server-side review queue, model status), revisit this decision.
