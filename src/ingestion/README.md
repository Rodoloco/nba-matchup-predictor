# ingestion

nba_api extraction -> bronze Delta tables. Ports pipeline/extract.py's
rate-limiter and retry-with-backoff helper from GoSpursGo; the change
is looping over all 30 teams instead of one, and landing raw responses
append-only instead of transforming inline.
