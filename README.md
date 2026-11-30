# F1 Lap Time and Telemetry Analyzer

A Python application that retrieves, analyses and visualises Formula 1 lap-time and telemetry
data with [FastF1](https://docs.fastf1.dev). Pick a season, Grand Prix, session and two drivers,
then compare their performance through timing and telemetry data in an interactive Streamlit
dashboard (or from a notebook).

![Dashboard](docs/images/hero.png)

## Gallery
| | |
|---|---|
| ![Lap times](docs/images/lap-times-1.png) (docs/images/lap-times-2.png) | ![Timing screen](docs/images/sectors-timing-screen.png) |
| ![Track dominance](docs/images/track-dominance.png) | ![Speed and corners](docs/images/telemetry-speed-corners.png) |

> Screenshot placeholder: run the app, take a screenshot and save it as `docs/screenshot.png`.

## Start here (never done this before?)

Think of the project as a kitchen. You need to (1) set the kitchen up once, (2) check it works, (3) cook.

1. **Install Python 3.10 or newer** from python.org (tick "Add Python to PATH" on Windows).
2. **Open a terminal in this folder.** Windows: open the folder, click the address bar, type `powershell`, press Enter.
3. **Set the kitchen up (once):**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
   (Mac/Linux: `source venv/bin/activate` instead of the second line.)
4. **Check it works with no internet or account:**
   ```powershell
   python scripts/check_data_source.py demo
   ```
   You should see five `OK` lines.
5. **Start the dashboard:**
   ```powershell
   streamlit run app/main.py
   ```
   A web page opens. Set **Data source** to `Demo`, press **Load session**, and click the tabs.
6. **Use real races (free):** check OpenF1 works on your computer with
   `python scripts/check_data_source.py openf1`. If you see `OK`s, set **Data source** to `OpenF1`
   in the dashboard, pick a season (2023 or later), a Grand Prix, a session and two drivers.

## Features

- **Three data sources**: OpenF1 (free, 2023 onwards), FastF1 (paid F1TV Access subscription,
  2018 onwards) and a synthetic demo that works offline.

- **Lap-time analysis**: fastest, average, median, slowest and spread; lap-by-lap progression;
  per-lap delta between the two drivers. Only valid laps are used (deleted laps, untimed laps and,
  optionally, in/out laps are excluded).
- **Sector comparison**: S1/S2/S3 per lap, best and average sector times, per-sector advantage,
  theoretical best lap (sum of best sectors).
- **Telemetry overlays** against distance: speed, throttle, brake, RPM and gear, plus a
  distance-aligned speed-difference plot. Telemetry is never interpolated or fabricated.
- **Analytical summary** in plain language across laps, sectors and telemetry.
- **Graceful fallbacks** when sessions, sector data or telemetry are unavailable.
- Plots are returned as Matplotlib `Figure` objects **and** saved to `outputs/plots/`.
- Fully offline unit tests (FastF1 is mocked).

## Pit-wall features (for the nerds)

- **Pit-wall theme**: dark timing-screen look, start-lights animation, team-coloured driver cards (teammates get distinguishable shades).
- **Timing screen**: sector chips use real F1 colours: purple = session best of any driver, green = personal best, yellow = slower.
- **Tyre stints**: compound-coloured lap markers, stint strips and a pace-trend table (trend mixes tyre wear and fuel burn).
- **Corner analysis**: corners are detected from speed minima (not official turn numbers) with apex speed, brake point and throttle pick-up compared per corner.
- **Track dominance map**: the lap is split into 25 mini-sectors coloured by who was faster (OpenF1 and demo sources only; FastF1 path has no X/Y here).

### Make it yours

Edit these in `config.py`; set any to `""` to hide it:

| Setting | Effect |
|---|---|
| `BUILDER_NAME`, `BUILDER_TAGLINE` | credit line in the footer |
| `FAVOURITE_DRIVER` | three-letter code pre-selected as Driver 1 (e.g. `"LEC"`) |
| `APP_TAGLINE` | line under the title |
| `THEME_ACCENT`, `FONT_DISPLAY`, `FONT_MONO` | colours and fonts |

Add a screenshot at `docs/screenshot.png` to show it off on GitHub.

## Project structure

```
F1-Lap-Time-Telemetry-Analyzer/
├── README.md
├── requirements.txt        # pinned versions
├── config.py               # constants, default seasons, API and plot settings
├── app/main.py             # Streamlit dashboard
├── src/
│   ├── data_loader.py      # picks the data source; session loading, driver validation
│   ├── openf1_loader.py    # free OpenF1 data source (2023+)
│   ├── demo_data.py        # synthetic offline data source
│   ├── session_models.py   # FastF1-like containers shared by the two sources above
│   ├── errors.py           # shared exception types
│   ├── lap_analysis.py     # valid laps, statistics, deltas
│   ├── sector_analysis.py  # sector comparison
│   ├── telemetry_analysis.py  # telemetry retrieval, distance alignment
│   └── visualizations.py   # all plots
├── scripts/check_data_source.py  # step-by-step check that a data source works
├── tests/                  # pytest suite (offline)
└── notebooks/exploration.ipynb
```

## Setup

Requires **Python 3.10 or newer** and an internet connection for the first download of each
session (data is then cached in `cache/`).

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install the pinned dependencies
pip install -r requirements.txt

# 3. Check a data source works (see "Data sources" below)
python scripts/check_data_source.py demo

# 4. Start the dashboard
streamlit run app/main.py
```

Open the URL Streamlit prints (normally http://localhost:8501).

### Data sources

Pick the source in the dashboard sidebar, or in code with `source="openf1"`, `"fastf1"` or `"demo"`.
The default is set by `DEFAULT_DATA_SOURCE` in `config.py`.

| Source | Cost | Coverage | Notes |
|---|---|---|---|
| `openf1` (default) | Free, no account | 2023 onwards | [OpenF1](https://openf1.org) historical data. Round numbers are positional (1 = first race weekend of the season). Has no "deleted lap" flag; lap start times are approximate, so telemetry windows can be off by a fraction of a second. |
| `fastf1` | Needs a paid F1TV Access (or higher) subscription | 2018 onwards | FastF1 3.9 requires sign-in: `python -m fastf1 auth f1tv --authenticate`, or set `F1_USERNAME` and `F1_PASSWORD`. Never commit credentials. See the [FastF1 docs](https://docs.fastf1.dev/api_reference/accounts_auth.html). |
| `demo` | Free, offline | One invented event | Fictional drivers and generated numbers, for learning and testing. Never real data. |

Verify a source on your computer, step by step:

```bash
python scripts/check_data_source.py openf1
python scripts/check_data_source.py openf1 --year 2024 --round 8 --session Race
```

OpenF1 limits how fast you can request data. If you see a rate-limit message, wait a minute and
retry; everything already downloaded is cached in `cache/openf1/`.

## Usage

### Dashboard

1. In the sidebar choose **Data source**, **Season**, **Grand Prix** and **Session**, then press
   **Load session**.
   The first load of a session can take a minute; later loads use the cache.
2. Choose **Driver 1** and **Driver 2** (three-letter codes, e.g. `LEC`, `NOR`).
3. Optionally adjust the lap filters (exclude in/out laps, accurate laps only) and the
   **Telemetry lap** (each driver's fastest lap, or the same lap number for both).
4. Explore the tabs: **Lap Times**, **Sectors**, **Telemetry**, **Summary**.

Example inputs: Data source `OpenF1`, Season `2024`, Grand Prix `R08 - Monaco Grand Prix`,
Session `Qualifying`, Driver 1 `LEC`, Driver 2 `NOR`.

### Python / notebook

```python
from src import data_loader, lap_analysis, telemetry_analysis, visualizations

session = data_loader.load_session(2024, 8, "Qualifying", source="openf1")
a, b = data_loader.validate_drivers(session, ["LEC", "NOR"])

valid_a = lap_analysis.get_valid_laps(session.laps, a)
valid_b = lap_analysis.get_valid_laps(session.laps, b)
print(lap_analysis.lap_stats_table(
    [lap_analysis.compute_lap_stats(valid_a, a), lap_analysis.compute_lap_stats(valid_b, b)],
    formatted=True,
))

comparison = telemetry_analysis.build_telemetry_comparison(session.laps, a, b)
fig = visualizations.plot_telemetry_channel(
    comparison.telemetry_a, comparison.telemetry_b, a, b, "Speed"
)
```

`notebooks/exploration.ipynb` walks through the same flow (`pip install -r requirements.txt`
includes JupyterLab; run `jupyter lab` from the project root).

### Configuration

Everything tunable lives in `config.py`: cache and plot directories, available seasons,
session types, validity thresholds, telemetry alignment tolerance, colours and figure sizes.

## Tests

```bash
pytest
```

The suite (unit tests for every module plus Streamlit end-to-end smoke tests) uses fake FastF1
and OpenF1 responses and the synthetic demo source, so it needs no network or F1 account.

## How the analysis works

- **Valid laps**: a lap needs a lap time and must not be flagged deleted. By default laps with a
  pit-in/pit-out timestamp are excluded; "accurate laps only" additionally requires FastF1's
  `IsAccurate` flag.
- **Deltas** are `Driver 1 - Driver 2`; negative means Driver 1 was quicker.
- **Telemetry** uses FastF1 car data with its integrated `Distance` channel. Two laps are aligned
  by matching each Driver 1 sample to the nearest Driver 2 sample within
  `DISTANCE_ALIGN_TOLERANCE_M`; samples without a close match are dropped, never filled.

## Known limitations and data caveats

- Data availability and terms are controlled by the data providers (OpenF1, Formula 1), not by
  this project. FastF1 needs a paid subscription; OpenF1 covers 2023 onwards only.
- The OpenF1 source was written against OpenF1's documented API and tested offline with a mocked
  server; run `python scripts/check_data_source.py openf1` to confirm it works on your connection.
- OpenF1 has no deleted-lap flag, so laps removed for track limits are not excluded there.
- Telemetry is not published for every session. Very recent sessions may be incomplete until the
  data is released.
- Telemetry is sampled at roughly 4-5 Hz, so distance-based overlays are approximate. `Distance`
  is integrated from speed by FastF1 and can drift by tens of metres between laps.
- Percentages in the telemetry summary are shares of samples, which approximate shares of time.
- Comparisons ignore fuel load, tyre age and compound, track evolution, traffic and engine modes.
  Race laps and qualifying laps are not equivalent, so interpret differences with context.
- Deleted-lap flags and sector times may be missing in older sessions; the app then skips what it
  cannot show instead of guessing.
- FastF1 enforces API rate limits; large numbers of fresh session loads can be throttled.
- Streamlit keeps up to `MAX_CACHED_SESSIONS` sessions in memory; each can use several hundred MB.
- This project is unofficial and not affiliated with Formula 1 companies. F1, FORMULA ONE and
  related marks are trademarks of Formula One Licensing BV.

## License

MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
