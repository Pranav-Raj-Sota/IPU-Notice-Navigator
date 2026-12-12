-- Run only after importing the verified pre-cutover SQLite snapshot.
-- The application must remain on SQLite until external snapshot-hash checks pass.
DO $$
DECLARE
    imported_count BIGINT;
    reviewed_count BIGINT;
BEGIN
    SELECT COUNT(*), COUNT(*) FILTER (WHERE classification_source = 'human_reviewed_exact')
      INTO imported_count, reviewed_count
      FROM public.notices;

    IF imported_count <> 575 THEN
        RAISE EXCEPTION 'Expected 575 migrated notices, found %', imported_count;
    END IF;
    IF reviewed_count <> 28 THEN
        RAISE EXCEPTION 'Expected 28 human-reviewed classifications, found %', reviewed_count;
    END IF;

    PERFORM setval(
        pg_get_serial_sequence('public.notices', 'id'),
        COALESCE(MAX(id), 1),
        MAX(id) IS NOT NULL
    ) FROM public.notices;
END $$;
