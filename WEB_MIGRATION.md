# React migration

1. Preserve Streamlit and the existing agent, training, persistence, and cloud code. Import the verified public demo directly from `dashboard/demo_snapshot.json`.
2. Keep issue time, valid time and execution time distinct. Use Asia/Karachi in displays and retain UTC in provenance. Treat saved inputs as historical and convert only rain probability from a fraction to percent.
3. Wrap the existing SQLite readers and LangGraph runner with typed HTTP endpoints. Prefer completed local runs, allow explicit replay, and require loopback opt-in for execution. Keep Hopsworks state explicitly unverified unless a verification actually took place.
4. Keep SARIMAX and LSTM temperature test cohorts separate. Display validation champions independently and use bundled evaluation tables when local artifacts are absent.
5. Verify the static build and route refreshes, the same views in local mode, the existing regression suite, and the real artifact-backed workflow before retiring Streamlit. Existing ingestion and training-gate workflows still own those jobs.
