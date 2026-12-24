"""Turn the plot 7 drip lines on and off from the shed Raspberry Pi."""

START_HOUR = 6  # watering starts at 6 in the morning
WATERING_MINUTES = 12  # per zone
ZONES = ["beans", "squash", "salads", "greenhouse"]


def schedule(day_of_week: int) -> list[tuple[str, int]]:
    """Each zone in turn; the greenhouse is skipped on Sundays."""
    zones = ZONES if day_of_week != 6 else ZONES[:-1]
    return [(zone, WATERING_MINUTES) for zone in zones]
