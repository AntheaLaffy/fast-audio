CREATE VIEW latest_runs AS
SELECT run_pk, receipt_id, run_id, measured_at, status, publishable,
       commit_id, protocol_id, stratum, boundary, source, source_sha256,
       context_json
FROM (
    SELECT r.*,
           ROW_NUMBER() OVER (
               PARTITION BY r.receipt_id
               ORDER BY r.measured_at DESC, r.run_id DESC, r.run_pk DESC
           ) AS rn
    FROM runs r
    WHERE r.status = 'current'
)
WHERE rn = 1;

CREATE VIEW latest_comparisons AS
SELECT r.run_pk, r.receipt_id, r.run_id, r.measured_at, r.commit_id,
       r.publishable, r.protocol_id, r.stratum,
       c.case_id, c.kind, fast.role, fast.publish AS case_publish,
       fast.value AS fast_audio_us, fast.unit,
       comp.framework, comp.mode, comp.precision,
       comp.latency AS comparator_us,
       comp.publish AS comparison_publish,
       comp.latency / fast.value AS speedup
FROM latest_runs r
JOIN cases c ON c.run_pk = r.run_pk
JOIN metrics fast
  ON fast.run_pk = r.run_pk
 AND fast.case_id = c.case_id
 AND fast.metric_id = 'fast_audio'
JOIN comparisons comp
  ON comp.run_pk = r.run_pk
 AND comp.case_id = c.case_id
 AND comp.unit = fast.unit
WHERE fast.value IS NOT NULL AND fast.value > 0;

CREATE VIEW latest_case_summary AS
WITH ranked_comp AS (
    SELECT run_pk, case_id, framework, mode, precision, latency,
           ROW_NUMBER() OVER (
               PARTITION BY run_pk, case_id
               ORDER BY latency ASC,
                        CASE WHEN lower(mode) LIKE '%best%' THEN 1 ELSE 0 END ASC,
                        position ASC
           ) AS rn
    FROM comparisons
)
SELECT r.receipt_id, r.run_id, r.measured_at, r.commit_id,
       r.publishable, r.protocol_id, r.stratum,
       c.case_id, c.kind, fast.role, fast.publish AS case_publish,
       fast.value AS fast_audio_us,
       p95.value AS fast_audio_p95_us,
       p99.value AS fast_audio_p99_us,
       bw.value AS throughput_gbps,
       tf.value AS throughput_tflops,
       ws.value AS workspace_bytes,
       mem.value AS tracked_bytes,
       rc.framework AS strongest_framework,
       rc.mode AS strongest_mode,
       rc.precision AS strongest_precision,
       rc.latency AS strongest_comparator_us,
       rc.latency / fast.value AS min_speedup,
       CASE WHEN rc.latency / fast.value >= 0.95 THEN 1 ELSE 0 END AS meets_floor
FROM latest_runs r
JOIN cases c ON c.run_pk = r.run_pk
JOIN metrics fast
  ON fast.run_pk = r.run_pk AND fast.case_id = c.case_id AND fast.metric_id = 'fast_audio'
JOIN ranked_comp rc
  ON rc.run_pk = r.run_pk AND rc.case_id = c.case_id AND rc.rn = 1
LEFT JOIN metrics p95
  ON p95.run_pk = r.run_pk AND p95.case_id = c.case_id AND p95.metric_id = 'fast_audio_p95'
LEFT JOIN metrics p99
  ON p99.run_pk = r.run_pk AND p99.case_id = c.case_id AND p99.metric_id = 'fast_audio_p99'
LEFT JOIN metrics bw
  ON bw.run_pk = r.run_pk AND bw.case_id = c.case_id AND bw.metric_id = 'throughput_gbps'
LEFT JOIN metrics tf
  ON tf.run_pk = r.run_pk AND tf.case_id = c.case_id AND tf.metric_id = 'throughput_tflops'
LEFT JOIN metrics ws
  ON ws.run_pk = r.run_pk AND ws.case_id = c.case_id AND ws.metric_id = 'workspace_bytes'
LEFT JOIN metrics mem
  ON mem.run_pk = r.run_pk AND mem.case_id = c.case_id AND mem.metric_id = 'tracked_bytes'
WHERE fast.value IS NOT NULL AND fast.value > 0;

CREATE VIEW regression_debt AS
SELECT receipt_id, run_id, measured_at, commit_id, publishable, stratum,
       case_id, kind, role, fast_audio_us,
       strongest_framework, strongest_mode, strongest_precision,
       strongest_comparator_us, min_speedup
FROM latest_case_summary
WHERE meets_floor = 0
ORDER BY receipt_id, min_speedup ASC, case_id;
