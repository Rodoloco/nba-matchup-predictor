"""Season arithmetic, so no season is ever hardcoded."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

# Six earlier seasons plus the current one: training uses the last four
# completed seasons, and the first two only warm up Elo and head-to-head.
HISTORY_SEASONS = 6


def today_eastern() -> date:
    """NBA game dates are US Eastern dates, whatever timezone the server uses."""
    return datetime.now(ZoneInfo("America/New_York")).date()


def current_season_start_year(today: date) -> int:
    """Seasons start in October; July-September still belongs to the last one."""
    return today.year if today.month >= 10 else today.year - 1


def season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def required_seasons(today: date) -> list[str]:
    current = current_season_start_year(today)
    return [season_label(y) for y in range(current - HISTORY_SEASONS, current + 1)]
