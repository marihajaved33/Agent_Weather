## Day 05 — 2026-12-22
- Done: Hopsworks connection helper, feature groups `weather_raw` and `weather_features`,
  hourly ingestion script (fetch -> fuse -> impute -> features -> upsert). Re-running the
  script leaves the row count unchanged (48 rows, 0 duplicates), so it is idempotent.
- Problems and fixes:
  1. `delta library is not installed` -> installed `deltalake`.
  2. Writes failed with `RPC listener disconnected` (direct HDFS write from Windows).
     Cause: feature groups were created as non-streaming Delta tables, and a group's
     format cannot change after creation. Fix: deleted the groups and recreated them with
     `time_travel_format='HUDI', stream=True` so data goes through Hopsworks' ingestion service.
  3. A local staging fallback hid the failed writes (script looked successful). Removed it;
     the script now exits with an error if a write fails, so GitHub Actions will show red.
- Note: each insert takes 2-4 minutes because Hopsworks runs a materialization job.
- Next: 12-month backfill, 24h targets, first scheduled GitHub Action.
- Links: PR #5