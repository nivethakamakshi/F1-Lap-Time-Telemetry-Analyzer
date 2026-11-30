"""HTML/CSS snippets for the dashboard's pit-wall look.

Pure string builders (no Streamlit import) so they can be unit-tested. Every
piece of dynamic text is HTML-escaped. The dashboard renders them with
``st.markdown(..., unsafe_allow_html=True)``.
"""

from __future__ import annotations

from html import escape
from typing import Any, Dict, List, Optional

import config
from src.lap_analysis import format_lap_time

_STATUS_COLOURS = {
    "purple": config.TIMING_PURPLE,
    "green": config.TIMING_GREEN,
    "yellow": config.TIMING_YELLOW,
    "none": config.THEME_PANEL_BORDER,
}
_STATUS_MEANING = {
    "purple": "fastest of the whole field",
    "green": "personal best",
    "yellow": "slower than personal best",
    "none": "no time",
}
_LIGHT_COUNT = 5
_LIGHT_STEP_S = 0.55
_LIGHTS_OUT_S = _LIGHT_COUNT * _LIGHT_STEP_S + 0.9


def global_css() -> str:
    """The stylesheet for the whole dashboard (fonts, panels, lights, chips)."""
    lights = "\n".join(
        f".lights .l{i} {{ animation-delay: {i * _LIGHT_STEP_S:.2f}s, {_LIGHTS_OUT_S:.2f}s; }}"
        for i in range(_LIGHT_COUNT)
    )
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family={config.FONT_DISPLAY.replace(' ', '+')}:wght@400;600;700;900&family={config.FONT_MONO.replace(' ', '+')}:wght@400;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: '{config.FONT_DISPLAY}', 'Segoe UI', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 500px at 15% -10%, #1b1020 0%, {config.THEME_BACKGROUND} 60%); }}
h1, h2, h3, h4 {{ font-family: '{config.FONT_DISPLAY}', sans-serif; letter-spacing: .02em; }}
section[data-testid="stSidebar"] {{ border-right: 2px solid {config.THEME_ACCENT}; }}
button[data-baseweb="tab"] {{ font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }}
.num {{ font-family: '{config.FONT_MONO}', monospace; }}

.hero {{ display: flex; align-items: center; gap: 28px; padding: 18px 24px; margin-bottom: 14px;
  background: linear-gradient(90deg, {config.THEME_PANEL} 0%, transparent 100%);
  border-left: 6px solid {config.THEME_ACCENT}; border-radius: 4px; }}
.hero .title {{ font-size: 2.1rem; font-weight: 900; line-height: 1.05; text-transform: uppercase; letter-spacing: .03em; }}
.hero .title b {{ color: {config.THEME_ACCENT}; }}
.hero .tag {{ color: {config.THEME_MUTED}; font-size: .95rem; letter-spacing: .12em; text-transform: uppercase; margin-top: 4px; }}
.lights {{ display: flex; gap: 8px; }}
.lights .light {{ width: 22px; height: 22px; border-radius: 50%; background: #2a2a33; border: 2px solid #3a3a46;
  animation-name: lightOn, lightsOut; animation-duration: .15s, .2s; animation-fill-mode: forwards; }}
{lights}
@keyframes lightOn {{ to {{ background: {config.THEME_ACCENT}; border-color: #ff5a52; box-shadow: 0 0 14px {config.THEME_ACCENT}; }} }}
@keyframes lightsOut {{ to {{ background: #2a2a33; border-color: #3a3a46; box-shadow: none; }} }}

.card {{ background: {config.THEME_PANEL}; border: 1px solid {config.THEME_PANEL_BORDER}; border-radius: 6px;
  padding: 14px 18px; border-left: 8px solid var(--team); }}
.card .code {{ font-size: 2.4rem; font-weight: 900; line-height: 1; }}
.card .name {{ color: {config.THEME_TEXT}; font-weight: 600; }}
.card .team {{ color: {config.THEME_MUTED}; font-size: .85rem; text-transform: uppercase; letter-spacing: .1em; }}
.card .stats {{ display: flex; gap: 26px; margin-top: 10px; }}
.card .stat .k {{ color: {config.THEME_MUTED}; font-size: .7rem; text-transform: uppercase; letter-spacing: .12em; }}
.card .stat .v {{ font-family: '{config.FONT_MONO}', monospace; font-size: 1.15rem; font-weight: 700; }}

.timing {{ display: flex; align-items: center; gap: 12px; margin: 8px 0; }}
.timing .who {{ width: 74px; font-weight: 900; font-size: 1.2rem; border-left: 6px solid var(--team); padding-left: 10px; }}
.chip {{ background: {config.THEME_PANEL}; border: 1px solid {config.THEME_PANEL_BORDER}; border-bottom: 5px solid var(--status);
  border-radius: 4px; padding: 6px 14px; min-width: 120px; }}
.chip .s {{ color: {config.THEME_MUTED}; font-size: .7rem; letter-spacing: .14em; }}
.chip .t {{ font-family: '{config.FONT_MONO}', monospace; font-size: 1.25rem; font-weight: 700; }}
.keyline {{ color: {config.THEME_MUTED}; font-size: .8rem; margin: 2px 0 10px; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 4px 0 12px; vertical-align: middle; }}

.stints {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0 12px; }}
.stints .who {{ font-weight: 900; margin-right: 6px; border-left: 6px solid var(--team); padding-left: 8px; }}
.tyre {{ display: inline-flex; align-items: center; gap: 6px; background: {config.THEME_PANEL};
  border: 1px solid {config.THEME_PANEL_BORDER}; border-radius: 20px; padding: 3px 12px 3px 4px; font-size: .85rem; }}
.tyre .ring {{ width: 22px; height: 22px; border-radius: 50%; border: 4px solid var(--tyre); display: inline-flex;
  align-items: center; justify-content: center; font-weight: 900; font-size: .7rem; color: {config.THEME_TEXT}; }}

.footer {{ margin-top: 36px; padding-top: 12px; border-top: 1px solid {config.THEME_PANEL_BORDER};
  color: {config.THEME_MUTED}; font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; }}
.footer b {{ color: {config.THEME_TEXT}; }}
</style>
"""


def hero_html(title: str, tagline: str) -> str:
    """Start-lights banner: five lights come on one by one, then go out."""
    lights = "".join(f'<div class="light l{i}"></div>' for i in range(_LIGHT_COUNT))
    words = escape(title).split(" ", 1)
    styled = f"<b>{words[0]}</b> {words[1]}" if len(words) == 2 else f"<b>{words[0]}</b>"
    return (
        '<div class="hero"><div class="lights">' + lights + "</div>"
        f'<div><div class="title">{styled}</div><div class="tag">{escape(tagline)}</div></div></div>'
    )


def driver_card_html(
    code: str,
    colour: str,
    *,
    full_name: str = "",
    team: str = "",
    fastest_s: Optional[float] = None,
    theoretical_s: Optional[float] = None,
    laps: Optional[int] = None,
) -> str:
    """A driver tile with a team-colour edge and key lap numbers."""
    stats = []
    for key, value in (
        ("Fastest", None if fastest_s is None else format_lap_time(fastest_s)),
        ("Theoretical best", None if theoretical_s is None else format_lap_time(theoretical_s)),
        ("Valid laps", None if laps is None else str(laps)),
    ):
        if value is not None and value != "N/A":
            stats.append(f'<div class="stat"><div class="k">{key}</div><div class="v">{escape(value)}</div></div>')
    name = f'<div class="name">{escape(full_name)}</div>' if full_name else ""
    team_line = f'<div class="team">{escape(team)}</div>' if team else ""
    return (
        f'<div class="card" style="--team:{escape(colour)}"><div class="code">{escape(code)}</div>'
        f'{name}{team_line}<div class="stats">{"".join(stats)}</div></div>'
    )


def timing_row_html(driver: str, colour: str, cells: List[Dict[str, Any]]) -> str:
    """One driver's sectors as timing-screen chips (purple / green / yellow underline)."""
    chips = []
    for cell in cells:
        status = str(cell["status"])
        seconds = cell["seconds"]
        text = "-" if seconds is None else f"{seconds:.3f}"
        chips.append(
            f'<div class="chip" style="--status:{_STATUS_COLOURS[status]}" '
            f'title="{escape(_STATUS_MEANING[status])}">'
            f'<div class="s">{escape(str(cell["sector"]))}</div><div class="t">{text}</div></div>'
        )
    return (
        f'<div class="timing"><div class="who" style="--team:{escape(colour)}">{escape(driver)}</div>'
        + "".join(chips)
        + "</div>"
    )


def timing_key_html() -> str:
    """The purple / green / yellow legend line."""
    parts = [
        f'<span class="dot" style="background:{_STATUS_COLOURS[k]}"></span>{label}'
        for k, label in (
            ("purple", "fastest of the field"),
            ("green", "personal best"),
            ("yellow", "slower than personal best"),
        )
    ]
    return '<div class="keyline">Sectors of each driver\'s fastest lap: ' + " ".join(parts) + "</div>"


def stint_strip_html(driver: str, colour: str, stints: List[Dict[str, Any]]) -> str:
    """A row of tyre chips, one per stint, e.g. (S) 12 laps -> (H) 12 laps."""
    chips = []
    for stint in stints:
        compound = str(stint["Compound"]).upper()
        tyre = config.TYRE_COLOURS.get(compound, config.UNKNOWN_TYRE_COLOUR)
        letter = config.TYRE_LETTERS.get(compound, "?")
        chips.append(
            f'<span class="tyre" style="--tyre:{tyre}"><span class="ring">{letter}</span>'
            f'{int(stint["Laps"])} laps &middot; L{int(stint["FirstLap"])}-{int(stint["LastLap"])}</span>'
        )
    return (
        f'<div class="stints"><span class="who" style="--team:{escape(colour)}">{escape(driver)}</span>'
        + "".join(chips)
        + "</div>"
    )


def footer_html(name: str, tagline: str) -> str:
    """Credit line; empty if no name is configured."""
    if not name:
        return ""
    extra = f" &middot; {escape(tagline)}" if tagline else ""
    return f'<div class="footer">Built by <b>{escape(name)}</b>{extra} &middot; unofficial fan project</div>'
