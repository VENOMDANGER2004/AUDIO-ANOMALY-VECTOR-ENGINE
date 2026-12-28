-- Applied automatically at start-up. Safe to run any number of times.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS videos (
    id          text PRIMARY KEY,
    url         text,
    title       text NOT NULL DEFAULT '',
    duration_s  real,
    status      text NOT NULL DEFAULT 'processing' CHECK (status IN ('processing', 'ready', 'failed')),
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE videos ADD COLUMN IF NOT EXISTS language text NOT NULL DEFAULT 'en';

CREATE TABLE IF NOT EXISTS meta (key text PRIMARY KEY, value text NOT NULL);

-- What was said: passages with timestamps. halfvec = 2 bytes per dimension, half the memory of vector.
CREATE TABLE IF NOT EXISTS chunks (
    id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id  text NOT NULL REFERENCES videos ON DELETE CASCADE,
    seq       int  NOT NULL,
    start_s   real NOT NULL,
    end_s     real NOT NULL,
    body      text NOT NULL,
    marks     jsonb NOT NULL DEFAULT '[]',        -- [[character offset, second], ...] for each sentence
    embedding halfvec(384) NOT NULL,
    UNIQUE (video_id, seq)
);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks
    USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 128);

-- Real BM25 in plain SQL. Built-in ts_rank ignores how rare a word is; this does not.
CREATE TABLE IF NOT EXISTS terms (
    id   int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    term text NOT NULL UNIQUE,
    df   int  NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS postings (
    term_id  int    NOT NULL,
    chunk_id bigint NOT NULL REFERENCES chunks ON DELETE CASCADE,
    weight   real   NOT NULL,
    PRIMARY KEY (term_id, chunk_id) INCLUDE (weight)
);
CREATE INDEX IF NOT EXISTS postings_chunk ON postings (chunk_id);   -- makes ON DELETE CASCADE fast

-- What was heard: one sound fingerprint (527 AudioSet classes) per second of audio.
CREATE TABLE IF NOT EXISTS sounds (
    video_id  text NOT NULL REFERENCES videos ON DELETE CASCADE,
    start_s   real NOT NULL,
    probs     halfvec(527) NOT NULL,
    PRIMARY KEY (video_id, start_s)
);

-- What does not belong: moments flagged with a calibrated false-alarm rate.
CREATE TABLE IF NOT EXISTS anomalies (
    id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id  text NOT NULL REFERENCES videos ON DELETE CASCADE,
    start_s   real NOT NULL,
    end_s     real NOT NULL,
    channel   text NOT NULL,
    label     text NOT NULL,
    p_value   double precision NOT NULL,
    q_value   double precision NOT NULL,
    details   jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS anomalies_video ON anomalies (video_id, start_s);

CREATE OR REPLACE FUNCTION lexemes(dict text, toks text[]) RETURNS TABLE (tok text, lexeme text) LANGUAGE sql STABLE AS $$
    -- Stemmed form of each word. Stop words give {} and disappear; words the dictionary does not know stay as they are.
    SELECT t, CASE WHEN x IS NULL THEN t ELSE x[1] END
    FROM unnest(toks) t, LATERAL ts_lexize(dict::regdictionary, t) x
    WHERE x IS NULL OR cardinality(x) > 0;
$$;

CREATE OR REPLACE FUNCTION query_words(dicts text[], toks text[]) RETURNS TABLE (tok text, lexeme text) LANGUAGE sql STABLE AS $$
    -- Every form a query word can take in the languages in use. A stop word in any of them is left out.
    SELECT DISTINCT t, CASE WHEN x IS NULL THEN t ELSE x[1] END
    FROM (SELECT DISTINCT unnest(toks) AS t) q, unnest(dicts) d, LATERAL ts_lexize(d::regdictionary, t) x
    WHERE NOT EXISTS (SELECT FROM unnest(dicts) e WHERE ts_lexize(e::regdictionary, t) = '{}');
$$;

DROP FUNCTION IF EXISTS index_terms(bigint[]);
CREATE OR REPLACE FUNCTION index_tokens(dict text, ids bigint[], toks text[]) RETURNS void LANGUAGE sql AS $$
    -- ids[i] is the passage that word toks[i] belongs to.
    -- BM25 term weights with k1 = 1.2, b = 0.75 and a fixed average length of 41 terms.
    WITH stems AS (
        SELECT DISTINCT * FROM lexemes(dict, ARRAY(SELECT DISTINCT unnest(toks)))
    ), t AS (
        SELECT r.chunk_id, s.lexeme, count(*)::real AS tf, sum(count(*)) OVER (PARTITION BY r.chunk_id) AS len
        FROM unnest(ids, toks) r(chunk_id, tok) JOIN stems s USING (tok) GROUP BY r.chunk_id, s.lexeme
    ), ins AS (                                   -- fixed order: two workers can never deadlock here
        INSERT INTO terms (term, df) SELECT lexeme, count(*) FROM t GROUP BY lexeme ORDER BY lexeme
        ON CONFLICT (term) DO UPDATE SET df = terms.df + excluded.df
        RETURNING id, term
    )
    INSERT INTO postings (term_id, chunk_id, weight)
    SELECT ins.id, t.chunk_id, tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / 41.0))
    FROM t JOIN ins ON ins.term = t.lexeme;
$$;

CREATE OR REPLACE FUNCTION forget_terms(vid text) RETURNS void LANGUAGE sql AS $$
    WITH gone AS (
        SELECT p.term_id, count(*) AS n FROM postings p JOIN chunks c ON c.id = p.chunk_id
        WHERE c.video_id = vid GROUP BY p.term_id
    ), locked AS (
        SELECT t.id, g.n FROM terms t JOIN gone g ON g.term_id = t.id ORDER BY t.term FOR UPDATE OF t
    )
    UPDATE terms t SET df = greatest(0, t.df - l.n) FROM locked l WHERE t.id = l.id;
$$;
