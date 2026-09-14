-- Unity Catalog bootstrap for the NBA matchup predictor.
-- Run once per environment (dev/prod) with an account that has metastore admin
-- or catalog-creation privileges. Catalog names are parameterized in
-- conf/unity_catalog.yml; substitute ${catalog} accordingly.

CREATE CATALOG IF NOT EXISTS ${catalog}
  COMMENT 'NBA matchup predictor: bronze/silver/gold lakehouse';

CREATE SCHEMA IF NOT EXISTS ${catalog}.bronze
  COMMENT 'Raw nba_api responses, append-only, minimal transformation';

CREATE SCHEMA IF NOT EXISTS ${catalog}.silver
  COMMENT 'Cleaned, conformed, deduplicated league-wide entities';

CREATE SCHEMA IF NOT EXISTS ${catalog}.gold
  COMMENT 'Model-ready feature and label tables';

-- ---------------------------------------------------------------------------
-- Silver tables (mirrors pipeline/load.py schema, generalized to all teams)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ${catalog}.silver.teams (
  id            BIGINT      NOT NULL,
  abbreviation  STRING      NOT NULL,
  full_name     STRING      NOT NULL,
  conference    STRING,
  division      STRING,
  CONSTRAINT teams_pk PRIMARY KEY (id)
) USING DELTA;

CREATE TABLE IF NOT EXISTS ${catalog}.silver.rosters (
  team_id     BIGINT NOT NULL,
  season      STRING NOT NULL,
  player_id   BIGINT NOT NULL,
  player_name STRING NOT NULL,
  position    STRING,
  CONSTRAINT rosters_pk PRIMARY KEY (team_id, season, player_id)
) USING DELTA;

CREATE TABLE IF NOT EXISTS ${catalog}.silver.team_game_logs (
  game_id       STRING    NOT NULL,
  team_id       BIGINT    NOT NULL,
  game_date     DATE      NOT NULL,
  opponent_id   BIGINT    NOT NULL,
  is_home       BOOLEAN   NOT NULL,
  pts           INT,
  opp_pts       INT,
  win           BOOLEAN,
  season        STRING    NOT NULL,
  CONSTRAINT team_game_logs_pk PRIMARY KEY (game_id, team_id)
) USING DELTA
PARTITIONED BY (season);

CREATE TABLE IF NOT EXISTS ${catalog}.silver.player_game_logs (
  game_id     STRING NOT NULL,
  player_id   BIGINT NOT NULL,
  team_id     BIGINT NOT NULL,
  game_date   DATE   NOT NULL,
  season      STRING NOT NULL
  -- remaining 34 stat columns as in existing pipeline/load.py models
  , CONSTRAINT player_game_logs_pk PRIMARY KEY (game_id, player_id)
) USING DELTA
PARTITIONED BY (season);

CREATE TABLE IF NOT EXISTS ${catalog}.silver.upcoming_games (
  game_id       STRING NOT NULL,
  game_date     DATE   NOT NULL,
  home_team_id  BIGINT NOT NULL,
  away_team_id  BIGINT NOT NULL,
  CONSTRAINT upcoming_games_pk PRIMARY KEY (game_id)
) USING DELTA;

-- ---------------------------------------------------------------------------
-- Gold tables
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ${catalog}.gold.matchup_features (
  game_id                 STRING  NOT NULL,
  team_id                 BIGINT  NOT NULL,
  game_date               DATE    NOT NULL,
  rolling_ppg_5           DOUBLE,
  rolling_ppg_10          DOUBLE,
  rolling_oppg_5          DOUBLE,
  rolling_oppg_10         DOUBLE,
  rolling_net_rating_10   DOUBLE,
  win_pct_season_to_date  DOUBLE,
  win_streak              INT,
  rest_days               INT,
  is_back_to_back         BOOLEAN,
  is_home                 BOOLEAN,
  h2h_win_pct_last_3yr    DOUBLE,
  elo_rating              DOUBLE,
  CONSTRAINT matchup_features_pk PRIMARY KEY (game_id, team_id)
) USING DELTA;

CREATE TABLE IF NOT EXISTS ${catalog}.gold.matchup_labels (
  game_id       STRING NOT NULL,
  home_team_id  BIGINT NOT NULL,
  away_team_id  BIGINT NOT NULL,
  home_win      BOOLEAN NOT NULL,
  CONSTRAINT matchup_labels_pk PRIMARY KEY (game_id)
) USING DELTA;

CREATE TABLE IF NOT EXISTS ${catalog}.gold.predictions (
  game_id                STRING  NOT NULL,
  game_date              DATE    NOT NULL,
  home_team_id           BIGINT  NOT NULL,
  away_team_id           BIGINT  NOT NULL,
  home_win_probability   DOUBLE  NOT NULL,
  predicted_home_win     BOOLEAN NOT NULL,
  model_uri              STRING  NOT NULL,
  scored_at              TIMESTAMP NOT NULL,
  CONSTRAINT predictions_pk PRIMARY KEY (game_id)
) USING DELTA;
