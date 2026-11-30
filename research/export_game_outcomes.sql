BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;
SET LOCAL statement_timeout = '60s';
SET LOCAL TIME ZONE 'UTC';
SELECT json_build_object('snapshotAt', current_timestamp);

WITH attempts AS (
    SELECT a.*, metadata::jsonb AS meta FROM learning_attempts a
), receipt_candidates AS (
    -- A retry can have a fresh log ID while the official completion retains the challenge ID.
    SELECT a.user_id, a.client_attempt_id, r.client_attempt_id AS receipt_id,
           CASE WHEN r.client_attempt_id = a.client_attempt_id THEN 1 ELSE 2 END AS priority
    FROM attempts a
    LEFT JOIN game_challenges c ON c.id = coalesce(a.meta->>'serverChallengeId',a.client_attempt_id)
        AND c.user_id = a.user_id AND c.lesson_id = a.lesson_id
    JOIN accepted_attempts r ON r.user_id = a.user_id AND r.lesson_id = a.lesson_id
        AND r.assignment_id IS NOT DISTINCT FROM (a.meta->>'assignmentId') AND r.receipt_recorded
        AND r.client_attempt_id IN (a.client_attempt_id, a.meta->>'serverChallengeId')
        AND CASE WHEN c.input_json::jsonb->>'mapCourseId' IS NOT NULL
                     THEN r.stage::text = c.input_json::jsonb->>'mapStage'
                 WHEN a.lesson_id IN ('linked-list','linked-traversal','linked-search','linked-insertion','linked-deletion','linked-reversal')
                     THEN r.stage::text = a.meta->>'stage'
                 ELSE true END
    WHERE a.status = 'completed'
), ranked AS (
    SELECT *, min(priority) OVER (PARTITION BY user_id, receipt_id) AS best
    FROM receipt_candidates
), matches AS (
    SELECT *, count(*) OVER (PARTITION BY user_id, receipt_id) AS choices
    FROM ranked WHERE priority = best
), receipts AS (
    SELECT user_id, client_attempt_id, min(priority) FILTER (WHERE choices = 1) AS match,
           bool_or(choices > 1) AS ambiguous
    FROM matches GROUP BY user_id, client_attempt_id
), events AS (
    SELECT i.*, evaluation::jsonb AS grade FROM learning_interactions i
), pause_events AS (
    SELECT user_id, client_attempt_id, kind,
           (raw_event::jsonb->>'elapsedMs')::bigint AS elapsed,
           lag(kind) OVER w AS previous_kind, lag((raw_event::jsonb->>'elapsedMs')::bigint) OVER w AS previous_elapsed
    FROM events WHERE kind IN ('pause','resume')
    WINDOW w AS (PARTITION BY user_id, client_attempt_id ORDER BY sequence_no)
), pause_times AS (
    SELECT user_id, client_attempt_id,
           bool_and(elapsed IS NOT NULL AND elapsed >= coalesce(previous_elapsed, 0)
               AND ((kind = 'pause' AND coalesce(previous_kind,'resume') = 'resume')
                 OR (kind = 'resume' AND previous_kind IS NOT DISTINCT FROM 'pause'))) AS valid,
           sum(elapsed - previous_elapsed) FILTER (WHERE kind = 'resume') AS paused_ms
    FROM pause_events GROUP BY user_id, client_attempt_id
), stats AS (
    SELECT user_id, client_attempt_id, count(*) AS n, min(sequence_no) AS first,
           max(sequence_no) AS last, count(*) FILTER (WHERE kind IN ('completed','timed_out','abandoned')) AS terminals,
           count(*) FILTER (WHERE kind IN ('action','move') AND grade @> '{"serverVerified":true,"inputVerified":true,"correct":false}') AS mistakes,
           count(*) FILTER (WHERE kind='move' AND NOT (grade @> '{"serverVerified":true,"inputVerified":true}')) AS unverified_moves,
           count(*) FILTER (WHERE kind = 'action' AND NOT (grade @> '{"serverVerified":true,"inputVerified":true}')
               AND coalesce(grade->>'reason','') NOT IN ('non_decision_action','undo_control','round_control','remove_control','repeated_read_control')) AS ungraded,
           count(*) FILTER (WHERE kind IN ('stage','stage_completed')) AS boundaries,
           count(*) FILTER (WHERE kind = 'pause') - count(*) FILTER (WHERE kind = 'resume') AS outstanding_pauses
    FROM events GROUP BY user_id, client_attempt_id
)
SELECT json_build_object(
    'user', a.user_id, 'attempt', a.client_attempt_id, 'lesson', a.lesson_id, 'role', u.role::text,
    'qa', lower(u.email) LIKE 'qa.%' OR lower(u.email) LIKE '%@example.test',
    'guest', a.meta->'guestImported', 'mode', a.meta->>'mode', 'activity', a.meta->>'activity',
    'engine', a.meta->>'engineVersion', 'source', a.meta->>'source', 'assignment', a.meta->>'assignmentId',
    'recipient', ar.user_id IS NOT NULL, 'difficulty', a.meta->>'difficulty', 'stage', a.meta->'stage',
    'sortOrder', coalesce(g.input_json::jsonb->>'sortOrder', a.meta->>'sortOrder'),
    'reportedTimingVersion', a.meta->'timingRulesVersion', 'challenge', g.id, 'issuedAt', g.issued_at,
    'course', g.input_json::jsonb->>'mapCourseId', 'mapStage', g.input_json::jsonb->'mapStage',
    'stageLimits', g.input_json::jsonb->'stageTimeLimits', 'limitSeconds', g.time_limit_seconds,
    'started', a.started_at, 'received', a.received_at,
    'status', a.status, 'lastKind', e.kind, 'lastAt', e.occurred_at, 'lastReceived', e.received_at,
    'elapsedMs', e.raw_event::jsonb->'elapsedMs', 'activeMs', e.raw_event::jsonb#>'{details,activePlayMs}',
    'verifiedFirstCorrect', first_responses.correct, 'verifiedFirstIncorrect', first_responses.incorrect,
    'mistakes', s.mistakes, 'ungraded', s.ungraded, 'unverifiedMoves', s.unverified_moves, 'boundaries', s.boundaries,
    'pauses', s.outstanding_pauses, 'validPauses', coalesce(p.valid,true), 'pausedMs', coalesce(p.paused_ms,0),
    'eventIntegrity', s.first = 1 AND s.last = s.n AND s.n = a.event_count AND
        s.terminals = CASE WHEN a.status = 'in_progress' THEN 0 ELSE 1 END,
    'outcome', e.grade->'attemptOutcome',
    'goalVerified', CASE WHEN a.lesson_id IN ('matrix','matrix-spiral','matrix-transpose','matrix-bfs','matrix-dfs')
        AND g.input_json::jsonb->>'mapCourseId' IS NULL THEN e.grade->'matrixCompletionVerified'
        ELSE e.grade->'completionVerified' END,
    'terminalScore', EXISTS (SELECT 1 FROM game_stage_scores v WHERE v.user_id = a.user_id
        AND v.client_attempt_id = a.client_attempt_id AND v.lesson_id = a.lesson_id AND v.terminal AND v.stars > 0),
    'legacyStars', a.finalized_legacy_score::jsonb->'stars',
    'receiptMatch', r.match, 'ambiguousReceipt', coalesce(r.ambiguous,false))
FROM attempts a JOIN app_users u ON u.id = a.user_id
LEFT JOIN game_challenges g ON g.id = coalesce(a.meta->>'serverChallengeId',a.client_attempt_id)
    AND g.user_id = a.user_id AND g.lesson_id = a.lesson_id AND g.difficulty = a.meta->>'difficulty'
    AND g.assignment_id IS NOT DISTINCT FROM (a.meta->>'assignmentId')
LEFT JOIN assignment_recipients ar ON ar.user_id = a.user_id AND ar.assignment_id = a.meta->>'assignmentId'
LEFT JOIN receipts r ON (r.user_id,r.client_attempt_id) = (a.user_id,a.client_attempt_id)
LEFT JOIN events e ON (e.user_id,e.client_attempt_id,e.sequence_no) = (a.user_id,a.client_attempt_id,a.event_count)
-- These counts are available when the backend receives the attempt's last exported event.
LEFT JOIN LATERAL (
    SELECT count(*) FILTER (WHERE i.evaluation::jsonb->'correct' = 'true'::jsonb) AS correct,
           count(*) FILTER (WHERE i.evaluation::jsonb->'correct' = 'false'::jsonb) AS incorrect
    FROM learning_interactions i
    WHERE (i.user_id,i.client_attempt_id) = (a.user_id,a.client_attempt_id)
        AND i.sequence_no <= e.sequence_no AND i.received_at <= e.received_at
        AND i.kind IN ('move','action')
        AND i.evaluation::jsonb @> '{"firstResponse":true,"serverVerified":true,"inputVerified":true,"inputProvenance":"server_challenge"}'
) first_responses ON e.sequence_no IS NOT NULL
LEFT JOIN stats s ON (s.user_id,s.client_attempt_id) = (a.user_id,a.client_attempt_id)
LEFT JOIN pause_times p ON (p.user_id,p.client_attempt_id) = (a.user_id,a.client_attempt_id);
ROLLBACK;
