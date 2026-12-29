"""The NBA's official injury report: a PDF published through the day.

One report per game date is used, the last one out by 9 AM Eastern, for past
and future games alike. The model then trains on exactly what it will know
when it predicts, and never on news from after the morning run.

Reading the PDFs needs pdftotext (poppler-utils), which the Docker image has.
"""

import re
import subprocess
import time
from datetime import date

import pandas as pd
import requests

BASE_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"
# File names changed when reports became quarter-hourly. Before that they came
# out hourly at about half past, so "08AM" is the 8:30 report.
QUARTER_HOURLY_FROM = date(2025, 12, 22)
QUARTER_HOURLY_LABELS = ("09_00AM", "08_45AM", "08_30AM", "08_00AM", "07_00AM")
HOURLY_LABELS = ("08AM", "07AM")
SECONDS_BETWEEN_REQUESTS = 0.25

TEAMS = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP", "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR", "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}
COLUMNS = ["report_time_et", "game_date", "matchup", "team", "player_name", "status", "reason"]

PUBLISHED = re.compile(r"Injury\s*Report:\s*(\d\d/\d\d/\d\d)\s*(\d\d:\d\d)\s*([AP]M)")
GAME_DATE = re.compile(r"\d\d/\d\d/\d{4}")
TIPOFF = re.compile(r"\d\d:\d\d\s*\(ET\)")
MATCHUP = re.compile(r"([A-Z]{3})\s*@\s*([A-Z]{3})")
# Some seasons' PDFs lose the spaces inside team names.
TEAM = re.compile("|".join(r"\s*".join(map(re.escape, name.split())) for name in TEAMS))
PLAYER = re.compile(
    r"^\s*([^,]+?)\s*,\s*(.+?)\s*\b(Out|Doubtful|Questionable|Probable|Available)\b\s*(.*)$"
)
NOT_SUBMITTED = re.compile(r"NOT\s*YET\s*SUBMITTED")
PAGE_FURNITURE = re.compile(r"Injury\s*Report:|Game\s*Date|^\s*Page\s*\d")
_NO_SPACES = {name.replace(" ", ""): abbreviation for name, abbreviation in TEAMS.items()}


def fetch_report(day: date, get=requests.get, sleep_fn=time.sleep) -> bytes | None:
    """The day's 9 AM Eastern report, or the latest one before it. None if the
    NBA has none, which it answers with a 403 or 404."""
    labels = QUARTER_HOURLY_LABELS if day >= QUARTER_HOURLY_FROM else HOURLY_LABELS
    for label in labels:
        url = f"{BASE_URL}{day.isoformat()}_{label}.pdf"
        for attempt in range(3):
            sleep_fn(SECONDS_BETWEEN_REQUESTS if attempt == 0 else 5 * attempt)
            try:
                response = get(url, timeout=30)
            except requests.RequestException:
                if attempt == 2:
                    raise
                continue
            if response.status_code < 500 or attempt == 2:
                break
        if response.status_code in (403, 404):
            continue
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            raise ValueError(f"{url} did not return a PDF")
        return response.content
    return None


def pdf_to_text(pdf: bytes) -> str:
    return subprocess.run(
        ["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True, check=True, timeout=60
    ).stdout.decode()


def parse_report(text: str) -> pd.DataFrame:
    """One row per listed player. Game date, matchup and team are printed only
    where they change, so each carries down to the rows below it."""
    published = PUBLISHED.search(text)
    if published is None:
        raise ValueError("Not an injury report, or its layout changed")
    report_time = pd.to_datetime(" ".join(published.groups()), format="%m/%d/%y %I:%M %p")

    game_date = matchup = team = None
    rows, reason_above, lines_owed = [], [], 0
    for line in text.splitlines():
        if PAGE_FURNITURE.search(line):
            continue
        line = NOT_SUBMITTED.sub("", TIPOFF.sub("", line, count=1))
        if found := GAME_DATE.search(line):
            game_date = pd.to_datetime(found[0], format="%m/%d/%Y")
            line = line.replace(found[0], "", 1)
        if found := MATCHUP.search(line):
            matchup = f"{found[1]}@{found[2]}"
            line = line.replace(found[0], "", 1)
        if found := TEAM.search(line):
            team = _NO_SPACES[re.sub(r"\s", "", found[0])]
            line = line.replace(found[0], "", 1)

        if player := PLAYER.match(line):
            last, first, status, reason = player.groups()
            rows.append([report_time, game_date, matchup, team, f"{first} {last}", status,
                         [*reason_above, reason]])
            # A long reason wraps evenly above and below the player's own line.
            lines_owed, reason_above = len(reason_above), []
        elif line.strip():
            if lines_owed:
                rows[-1][-1].append(line.strip())
                lines_owed -= 1
            else:
                reason_above.append(line.strip())

    for row in rows:
        row[-1] = " ".join(part for part in row[-1] if part).strip(" -") or None
    return pd.DataFrame(rows, columns=COLUMNS)
