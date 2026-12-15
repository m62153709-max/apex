"""Approximate arena coordinates and IANA time zones for the 30 franchises (ESPN team ids).

Hand-entered public geography (model INPUT, not a result): good to roughly +/-10 miles, which is
irrelevant at the travel distances studied. Franchise moves are handled by season (ESPN end year)."""

ARENAS = {
    1: (33.757, -84.396, "America/New_York"), 2: (42.366, -71.062, "America/New_York"),
    3: (29.949, -90.082, "America/Chicago"), 4: (41.881, -87.674, "America/Chicago"),
    5: (41.497, -81.688, "America/New_York"), 6: (32.790, -96.810, "America/Chicago"),
    7: (39.749, -105.008, "America/Denver"), 8: (42.341, -83.055, "America/Detroit"),
    9: (37.768, -122.388, "America/Los_Angeles"), 10: (29.751, -95.362, "America/Chicago"),
    11: (39.764, -86.156, "America/Indiana/Indianapolis"), 12: (34.043, -118.267, "America/Los_Angeles"),
    13: (34.043, -118.267, "America/Los_Angeles"), 14: (25.781, -80.188, "America/New_York"),
    15: (43.045, -87.917, "America/Chicago"), 16: (44.979, -93.276, "America/Chicago"),
    17: (40.683, -73.975, "America/New_York"), 18: (40.751, -73.993, "America/New_York"),
    19: (28.539, -81.384, "America/New_York"), 20: (39.901, -75.172, "America/New_York"),
    21: (33.446, -112.071, "America/Phoenix"), 22: (45.532, -122.667, "America/Los_Angeles"),
    23: (38.580, -121.500, "America/Los_Angeles"), 24: (29.427, -98.437, "America/Chicago"),
    25: (35.463, -97.515, "America/Chicago"), 26: (40.768, -111.901, "America/Denver"),
    27: (38.898, -77.021, "America/New_York"), 28: (43.643, -79.379, "America/Toronto"),
    29: (35.138, -90.051, "America/Chicago"), 30: (35.225, -80.839, "America/New_York"),
}
ALTITUDE = {7, 26}
NEUTRAL_CITIES = {
    "Mexico City": (19.40, -99.10, "America/Mexico_City"), "London": (51.50, 0.00, "Europe/London"),
    "Paris": (48.84, 2.38, "Europe/Paris"), "Las Vegas": (36.10, -115.18, "America/Los_Angeles"),
    "Abu Dhabi": (24.47, 54.61, "Asia/Dubai"), "Tokyo": (35.69, 139.75, "Asia/Tokyo"),
    "Berlin": (52.51, 13.44, "Europe/Berlin"), "Orlando": (28.337, -81.556, "America/New_York"),
    "Lake Buena Vista": (28.337, -81.556, "America/New_York"),
}


def home_location(team: int, season: int):
    if team == 25 and season <= 2008:
        return (47.622, -122.354, "America/Los_Angeles")  # Seattle
    if team == 3 and season in (2006, 2007):
        return (35.463, -97.515, "America/Chicago")  # Hornets in Oklahoma City
    if team == 17 and season <= 2012:
        return (40.812, -74.071, "America/New_York")  # New Jersey
    if team == 28 and season == 2021:
        return (27.943, -82.452, "America/New_York")  # Raptors in Tampa
    if team == 9 and season <= 2019:
        return (37.750, -122.203, "America/Los_Angeles")  # Oakland
    return ARENAS[team]
