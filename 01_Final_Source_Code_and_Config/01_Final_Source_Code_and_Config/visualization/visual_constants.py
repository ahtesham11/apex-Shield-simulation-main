"""Shared colors and labels for the revamp graphics."""

BG = "#0a0a0a"
COLOR_STATIC = "#9ca3af"
COLOR_DYNAMIC = "#ef4444"
COLOR_DYNAMIC_EDGE = "#fca5a5"
COLOR_GOAL = "#fbbf24"
COLOR_START = "#3b82f6"
COLOR_GRID = "#2a2a2a"
COLOR_TRAIL = "#e5e7eb"

START_LO = (1.0, 1.0, 1.0)
START_HI = (3.0, 3.0, 3.0)
SUCCESS_RADIUS = 0.2

UAV_STYLES = {
    "APF": {"color": "#fb923c", "marker": "^", "short": "APF"},
    "IIFDS": {"color": "#a78bfa", "marker": "s", "short": "IIFDS"},
    "DDPG": {"color": "#f472b6", "marker": "D", "short": "DDPG"},
    "TD3": {"color": "#22d3ee", "marker": "o", "short": "TD3"},
    "APEX-NAV": {"color": "#84cc16", "marker": "*", "short": "APEX"},
}

LEGEND_LINES = [
    "Gray wireframe sphere = STATIC obstacle (fixed)",
    "Red wireframe sphere = MOVING obstacle (sinusoid path)",
    "Gold star = GOAL (reach within 0.2 m)",
    "Blue box = START zone [1-3 m]³",
    "Colored marker + line = UAV and path trail",
]

STORY_BANNER = "UAV flies from START (blue) to GOAL (gold), avoiding obstacles."
