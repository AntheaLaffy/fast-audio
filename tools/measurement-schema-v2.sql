CREATE VIEW published_comparisons AS
SELECT r.receipt_id, r.run_id, r.measured_at, r.stratum, cases.case_id, cases.kind,
       fast.value AS fast_audio_latency, fast.unit,
       comparisons.framework, comparisons.mode, comparisons.precision,
       comparisons.latency AS comparator_latency,
       comparisons.latency / fast.value AS speedup
FROM runs r
JOIN cases ON cases.run_pk = r.run_pk
JOIN metrics fast ON fast.run_pk = r.run_pk AND fast.case_id = cases.case_id
JOIN comparisons ON comparisons.run_pk = cases.run_pk AND comparisons.case_id = cases.case_id
WHERE r.status = 'current' AND r.publishable = 1
  AND fast.metric_id = 'fast_audio' AND fast.role = 'outcome' AND fast.publish = 1
  AND comparisons.publish = 1 AND comparisons.unit = fast.unit;
