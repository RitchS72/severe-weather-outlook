Hourly refresh package for the Severe Weather Outlook map (run_hourly.sh).
Every hour it checks for a new GEFS run (once a day) and a new 2-day HRRR run (00/06/12/18 UTC). If nothing is new it
stops ("NO_UPDATE"). Otherwise it rebuilds: GEFS (11 members, days 1-15, calibrated), HRRR+GEFS for days 1-2
(calibrated), blended with SPC's current Day 1 outlook for tornado and hail, then scores yesterday's map against
SPC storm reports once a day. Outputs: /mnt/user-data/outputs/daily/ -> save the HTML to New Weather Data and
grid.json, score_log.json, score_log_summary.json, pred_gefs.npz, state.json back into this folder's grid\.
Models: grid/final_models.pkl (GEFS 2000-2019), grid/hrrr_models.pkl (HRRR+GEFS, every day Dec 2020-2025),
grid/calib.pkl, grid/hurr_grid_model.pkl.
Update 2026-12-14: days 1-2 add HRRR timing/placement slack (tornado, wind, 75+ mph wind, 2" hail); days 4-8 use a
5-member GEFS ensemble model (wind, hail, tornado, heavy snow: grid/ens_models.pkl); days 3-8 average with an ECMWF
model where it tested better (grid/ec_models.pkl, ecmwf/ecfeat.py, Google mirror or data.ecmwf.int). After 30+
scored days, today's/tomorrow's tornado/hail/wind odds are nudged toward the observed track record (bounded 0.8-1.25).
Update 2026-12-15: runs entirely on GitHub. Today's map keeps its last HRRR and SPC blend until the day ends, and SPC
outlooks are dated from inside the file. grid/track.py is the long-term memory: once a day (12:30-21 UTC) it saves the
morning forecasts plus two trial models (REFS ensemble, GEFS machine-learning severe guidance) to state/trk_DATE.json,
scores finished days against SPC reports (re-read for 5 days) into state/obs_YEAR.json, and once a week relearns the
blend into state/learned.json. A blend is used only after 75+ scored days, 10+ test days with reports, and a 1%+ gain on
later days it was not trained on at 99% confidence. grid/score.py is no longer used.
Update 2026-12-15 (head start): every morning of Jan 1 - Dec 14, 2026 was replayed with the live code (branch replay-2026) and added
to state/ as trk_DATE.json and obs_2026.json, so grid/track.py learns from a full year. The models were trained through 2025.
Update 2026-12-15 (Tropics tab): grid/tc_models.py reads NHC's public guidance files (ftp.nhc.noaa.gov/atcf/aid_public) and CurrentStorms.json for
every active Atlantic and eastern/central Pacific system: position, winds, pressure, movement, and the NHC, HAFS-A/B, HWRF, HMON, GFS, Google DeepMind
and consensus tracks. They are shown as given and are not mixed into the map's odds. Tested on the 2026 season's files.
Update 2026-12-16 (violent tornadoes): grid/violent.py + violent.json give today's EF3+ odds = tornado odds x chance that a tornado in today's
HRRR environment turns violent (learned from ERA5 and SPC records 1979-2020, square correction from 2021-2025). Checked on all 243 days of Jan-Aug 2026:
ranking 99.8 vs 87.2 for the GEFS EF3+ layer it replaces for today; 38 EF3+ squares expected and 38 happened; blank on most days without EF1+ tornadoes.
hourly.py also writes sea-level pressure and 250 mb wind for the simulated radar.
Update 2026-12-16 (all storm types study): tested on 2026 days the models had not seen, and only the winners went on the map.
 - EF2+ today: violent.py (ef2 in violent.json). Ranking 99.0 vs 89.1 before; same season's top 1000 squares hold 26% of EF2+ squares vs 16%.
 - Heavy snow, any snow, freezing rain, today and tomorrow: winter_nbm.py blends the map with the National Blend of Models (07Z run).
 - Tested and NOT changed (no reliable gain): 2"+ hail, 65 kt+ wind, ice storms, blizzards. Retest when more winters are available.
Update 2026-12-17:
 - FIX: NOAA stores every other row of NBM and NHC/NDFD grids right to left. nhc_live.py and winter_nbm.py now put them back in order (eccodes does not).
   Any new script that reads these grids must check alternativeRowScanning.
 - Temperatures: temp_blend.py (days 0-9) mixes GEFS with the National Blend of Models plus a local correction. Today's high misses by 1.9 F, was 2.7 F (Dec 2025-Nov 2026).
   nClimGrid-Daily stamps a day's high with the NEXT day's date. Months and seasons use the last 15 years + El Nino (temp_fix.npz; refresh each December).
 - Winter: winter_nbm.py retrained on correct grids; blizzard and ice storm odds now use it too.
 - Hurricanes: tc_models.py adds BLND = average of NHC, Google DeepMind (GDMI) and HCCA.
 - New types: noreaster and lake_snow from coast_lake.py (norfeat.py, lakefeat.py), once per GEFS run, October to April.
 - Tested and NOT used: Atlantic water temperature for next season's US hurricane odds (no gain over El Nino alone, 1880-2025).
 - Temperatures also checked against 1,313 airport stations (GHCN-Daily, Dec 2025-Nov 2026): tomorrow's high misses by 2.9 F (was 3.5) with no warm or cool lean.
   Lows use half of the local correction because that fit the airports best (3.4 F, was 4.0).
Update 2026-12-17 (snow amounts): grid/snow_amount.py gives expected inches for days 0-6 with a 10-90% range, and a 7-day total. Map key snow_in.
 Learned from 244 forecasts, Nov 2022-Apr 2026, against the NWS National Snowfall Analysis; better than the raw National Blend in every winter and on every day tested.
 Uses the HRRR 12Z run when it is out (06Z before that). It tends to run low at the very heaviest spots. Months, seasons and Average Year use NOAA 1991-2020 station normals.
 The Threats tab is now "Today's Threats", first after Storm Type.
Update 2026-12-17 (rain): grid/rain_amount.py gives expected inches (rain_in), chance of 2 in+ in the area (rain_heavy) and flash flood odds (flash), days 0-6.
 Learned from 503 forecasts, Nov 2022-Dec 2026, against Stage IV rain (Iowa State archive) and NCEI flash flood reports (through Aug 2026); years left out for testing.
 Beat the National Blend's rain and WPC's Excessive Rainfall Outlook on every day tested. Flash flood odds above 15% are damped from day 3 on.
 "Seasonal" is now "Looking Ahead": the next 12 months one at a time (GR.ahead). Seasons DJF/MAM/JJA/SON are no longer sent to the page.
Update 2026-12-17 (analog years, final form): Looking Ahead, Show: Outlook / Short-term analog years (3-month) / Long-term analog years (12-month). analog_live.py runs every update.
 Match = the 5 past years (1950 on) whose ocean temperature map, 45S-60N, looks most like this year's (NOAA ERSST v5; each month against the same month in the 30 years before, minus the ocean-wide mean).
 Same idea as Tropical Tidbits' SST analogs (30-day, since 1966): 4 of their 5 years on 17 Dec 2026 are in the 3-month list. New months are fetched from NCEI by the script.
 Short covers the next 4 months, long the next 13; hurricanes use the next season (years after the match until December, then same-year from January to July readings).
 Tested 1970-2025 with analogs 8+ years away: hurricane counts beat the 20-season mean (named -13% squared error from a Nov short match, -15% to -23% by June). Five years score about the same as ten.
 Other types: a very small edge for rain and temperature in winter, spring and fall, and spring wind (short); none for tornadoes, EF2+, hail. Shown as history; "History only" note where there is no edge.
 An earlier version called wind and hail "some edge": that came from growth in storm reports.
 Files: sst4.npz (ocean maps 1920 on), analog_months.npz (monthly storm days, rain, temperature), analog_hist.json (seasons, storm paths, year facts, scores). Each December add the finished year (LASTY).
 None of this feeds the forecasts. Rain uses NBM's 00Z run until the 06Z run is complete (about 13:45Z).
Update 2026-12-17 (compare years): analog views have year buttons: All 5 years / Side by side / each year. One tornado month shows the actual tracks (torn_tracks.npz, SPC 1950-2025, one row per tornado);
 other types show that year's month against the usual on a wider scale (Y1 in the template). Side by side (showCmp, #cmp) draws the 5 years on one scale, and a tapped spot is read on all 5 at once.
 analog_live.py sends the single years in 'yl' and the tornado tracks in 'tracks'. Add the finished year to torn_tracks.npz each spring when SPC posts it.
Update 2026-12-17 (monthly rain and snow outlook): Monthly and Looking Ahead showed the 1991-2020 average for rain and snow; long_range.py now moves the months where testing beat that average.
 Rain Jan Feb Mar Nov Dec: El Nino effect x0.5 (1952-2026, years near the target left out: squared error -1% to -3%, strong El Nino winters -2% to -4%, but 2011-2026 strong winters by themselves were worse than average).
 Rain Apr May Jul Oct: NOAA's issued NMME blend x0.4 (185 real forecasts 2011-2026: -2% to -3%). Snow Feb Mar Nov x0.6, Dec x0.4: El Nino effect (-1% to -4%).
 Not used because it did not help: NMME for snow or winter rain, a newer 10-20 year average, El Nino for Apr-Oct rain, anything for January snow or June, August, September rain.
 Heavy rain and flash flood odds move with the month's rain share (flash flood error -0.2%). Other storm types in these tabs are still long-term odds: nothing tested beats them a month or more ahead.
 Settings: longrange.npz.
Update 2026-12-17 (tornado, hail and wind months ahead): severe_lead.py. Drivers = 13 ocean areas (NOAA ERSST v5) and 6 live pressure / jet stream patterns (CPC; WP is the North Pacific Oscillation aloft), last 3 complete months.
 Tested by replaying 1990-2025 with only earlier years (54,510 region-months, 2-6 months ahead): squared error -0.5% overall; 35% of type-months beat the average at the 90% level (10% by luck). The 14 used: -1% to -3%, gains in every decade.
 Used: tornadoes Feb Mar Jun Jul Oct; EF2+ Feb Mar Apr May Jul Oct; hail Oct; wind Feb Mar; up to 6 months ahead. Leans toward fewer storms were less reliable than leans toward more.
 Knowing the month's jet stream, rain and Gulf temperature would cut error ~18%, so better seasonal model forecasts are the way to do better. NOAA's NMME forecasts of them, corrected, gave +0.7% 1-5 months ahead and +5-7% for the current month (2013 on); not used yet.
 Not used: winter storm, blizzard and ice reports (no better than luck, 1996-2026); ground moisture (no gain over the oceans); NCEP reanalysis pressure/jet maps (same skill, but that file stopped in early 2026).

Dec 17, 2026: an outlook for every month (Monthly and Looking Ahead)
- Every storm type now has an outlook for each of the next 12 months, and "Change since last month" shows how it moved. The earlier version is remade each run by leaving out the newest month of ocean, pressure and model data (prev_ in long_range.npz and severe_lead_out.npz; lrp in the page).
- Tested leans (lrw = 1): tornado Feb Mar Jun Jul Oct, EF2+ Feb Mar Apr May Jul Oct, hail Oct, wind Feb Mar, all up to 6 months ahead (+1.4% on 1990-2025 with no hindsight); rain and snow as listed in long_range.py.
- Light leans (lrw = 0) everywhere else, sized so they do no harm: tornado, hail and wind at 20% (December 10%) scored +0.06%; rain from NOAA seasonal models at 20% scored -0.4% to +1.8% by month; small El Nino effect on rain and snow -0.2% to +0.9%. About even with the average, and the page says so.
- EF3+ follows EF2+ (fits 1950-2025 EF3+ counts better than no link), 2 in+ hail follows hail, 65+ kt wind follows wind.
- Winter types follow the month's snow ratio: heavy snow ^1.2, blizzard ^1.4, any winter weather ^.9, ice, freezing rain and lake snow ^.5, nor'easters ^.35 (state storm days 1996-2026 against snowfall). These links are measured; the finished winter odds were not tested month by month.
- Hurricanes and named storms, June to November: half El Nino / La Nina forecast, half analog years. From June to October the tested in-season El Nino adjustment is used instead for this season's months.
- Off season (hurricanes Dec-May, snow Jun-Sep) stays at the average.

Dec 17, 2026: the rest of this month (Monthly tab, first choice)
- Today through the last day of the month, every type. Days 1-7 and week 2 come from the tested forecast layers where they have an edge; all other days are the usual moved by this month's outlook. Rain and snow inches: the 7-day totals, then the usual moved by this month's outlook.
- Scored on 2026 storms (Jan-Nov, every start day, only the first 3 forecast days used because that is what was archived): better than the usual by 0.7% (22+ days left) to 3.7% (4-7 days left) for tornadoes, 2.4% to 10.1% for hail, 2.6% to 9.0% for wind. Winter types, rain, snow and tropical were not scored for the rest of the month as a whole; their pieces were tested on their own.

Dec 17, 2026 (evening): strong tornadoes 2 days out
- Day 2 EF2+ = half (tornado forecast x usual EF2+ share of tornadoes) + half usual EF2+ odds (src ef2_fc). Every morning of Jan-Aug 2026, 30 EF2+ days: +0.32% vs the usual, better in 100% of resamples.
- Ice storms days 2-7: no saved forecast history to test against yet, so they stay on the usual odds.

Dec 17, 2026 (night): week 2 from NOAA's 35-day GEFS runs
- research/gefs35.py pulled the 2000-2019 weekly 35-day reforecasts (5 members, 1043 runs) on GitHub (workflow research.yml); grid/gefs35_live.py pulls today's run the same way.
- Week 2 tornado, wind, 2 in hail and 65 kt wind now use it (src w35, model in grid/w35_model.npz). Held-out 2016-2019: wind +1.25%, tornado +0.78%, 2 in hail +0.54%, 65 kt wind +0.35%, all better in 98-100% of resamples. Hail (all sizes) +0.02% and EF2+ +0.34% (86%) did not pass and stay on the usual.
- Weeks 3 and 4, cell by cell and with regional averages: none beat the usual on 2016-2019. They stay on the usual odds.
- Day 1 wind and hail in the cool season: the app is about even with SPC (scorecard). Still to do.

Dec 17, 2026 (night): strong tornadoes and ice storms, days 2-6
- research/gefsday.py pulled every day of the 2000-2019 GEFS reforecast (control run, 7305 days) on GitHub; grid/gefsday_live.py does today's run; grid/daymodel.py + day_model.npz turn the ingredients into odds (src gday).
- Features cover 18Z to 12Z, so lead L belongs to the storm day that starts at 12Z on run+L-1 (first pairing was a day off and scored much lower).
- Held-out 2016-2019 vs the usual odds: EF2+ storm days 1-6 after the run +0.99, +1.21, +1.39, +0.83, +0.65, +0.35% (better in 88-100% of resamples); ice storms +10.4, +10.0, +7.9, +5.8, +5.0, +3.5% (99-100%).
  Ice storms are counted by state in the storm reports, so the ice map is only as sharp as a state. Days 2-6 are used; day 1 keeps the National Blend for ice and HRRR for EF2+.
- The earlier day 2 EF2+ blend (ef2_fc, +0.32% on 2026) is replaced by this.
- Ice odds keep the map's usual level: the shift that only re-centres the usual on state-wide counts (c0 in day_model.npz) is taken back out, so the weather moves the odds but the level stays the map's own. Tested gain from the weather alone: +2.5% to +9.5%.

Dec 17, 2026 (night): monthly self-check (grid/selfcheck.py)
- Each morning the map's model layers for tornadoes, hail and wind on days 2-6 and week 2 are saved (state/lay_DATE.json). Once the storm reports are in they are scored against the usual odds.
- On the 1st of every month any layer (by source, day and type) that lost to the usual over its last 120 scored days is switched back to the usual (state/selfcheck.json); it returns when it beats the usual again.
- Days 0-1 already relearn weekly against SPC (track.py). Ice and EF2+ can't be self-checked live: same-day reports don't carry ice or EF ratings.
- NOAA's seasonal ocean forecasts (NMME) only go back to 2011 without a sign-in, too few years to test the months-ahead outlook with. Left out.

Dec 18, 2026: winter wind check (nothing changed on the map)
- research/hrrr_winter.py pulled the HRRR 06Z features (same code as the live map) for every Nov-Mar day 2020-2026 (921 days) on GitHub (research_hrrr.yml).
- A winter-only wind model trained on 2020-21 to 2024-25 beat the usual odds on the held-out winters by 17.2% (today) and 9.3% (tomorrow),
  but on the 135 winter days of 2026 it did not beat the current map (current map +5.3% vs SPC today, +4.1% tomorrow; winter model -1.2% and -6.0%;
  winter model + current map +5.6%, not a sure gain). The current map stays. The weak last 30 days on the scorecard come mostly from Dec 5-6, 2026.

Dec 18, 2026: model soundings (Hourly and Daily tabs, All tornadoes)
- grid/sounding.py: HRRR temperature, dew point, wind and height on 23 levels plus the surface, averaged over each map square.
  Hourly tab: forecast hours 1, 3, 6, 9, 12, 15, 18 of the newest hourly run (snd/fHH.json). Daily tab: 6 pm Central each day
  (today and tomorrow HRRR 48-hour runs, days 2-7 GEFS control run; snd/dN.json). Tomorrow every hour 6 am - 5 am Central from the
  newest HRRR 48-hour run (snd/tHH.json, remade every 6 hours). The page loads a file only when a spot is clicked.
- The page draws a Skew-T, a hodograph and works out surface and mixed-layer CAPE/CIN (virtual temperature), LCL, 0-1 and 0-3 km helicity
  (Bunkers right mover), shear and the significant tornado parameter. Checked against MetPy: parcel temperatures within 0.4 C, CAPE within 1%,
  helicity within 6%, storm motion within 2 kt.

Dec 18, 2026: sea surface temperature (Hurricanes menu, first item)
- grid/sst.py, once a day: NOAA OISST v2.1 daily analysis (0.25 deg, 0-52 N, 150-15 W) as "Observed"; days 0-7 and weeks 1, 2, 3-4 = the analysis
  plus the GEFS control run's change in surface temperature since its start (the model's own bias cancels); rest of month = the 1991-2020 average
  plus half today's anomaly and half NMME's; the next 12 months = the 1991-2020 average (grid/sst_clim.npz) plus the NMME ensemble-mean anomaly,
  fading 20% a month past the models' range. Average Year = the 1991-2020 average. Frames go to sst/*.json and are loaded only when shown.
- The page colours it in 2 F steps around the 80 F hurricane line and lets you drop up to 6 flags (the 7th replaces the oldest; click a flag to remove it).
  Flags stay put and update when you change the day, week or month. Not a tested forecast: the ocean changes slowly, so the forecasts mostly follow the analysis.
- Dec 18: the scorecard box was taken off Today's Threats at Ritch's request; scorecard.json is still made each run.
- Dec 18: Tools button next to Storm Type: sea surface temperature, high and low temperature (moved out of Storm Type), simulated radar, soundings (work with any storm type once picked), analog years for severe weather and hurricanes.
- Dec 18: the Tools menu shows only the tools for the storm type picked (all of them on Today's Threats).

2026-12-18  New tools (Tools menu)
  Tornadoes, hail, wind: Storm ingredients (CAPE, CIN, LCL, 0-1/0-3 km helicity, 0-6 km shear, STP, dew point) worked out in the
  browser for every square from the model soundings (Hourly hours, tomorrow every hour, days 2-7 at 6 pm; click a spot for the full
  sounding). Model storm tracks: HRRR updraft helicity, per hour or running for the storm day, colored only where the app's own daily
  odds back them (tornado 2%, hail/wind 5%), gray elsewhere. Storm start times: first hour of 40 dBZ+ simulated radar, only inside
  the app's severe odds; plus cap strength (mixed-layer CIN) where CAPE is 100+.
  Hurricanes: Wind shear (850-200 mb) and dry air (700-500 mb humidity) from the GEFS control, days 0-7 and weeks 1-2 (trop.py ->
  trop/*.json, once a day).
  Winter: Precipitation type by hour with the 850 mb 0 C line. Rain: Precipitable water (amount or % of the 1991-2020 usual, PSL,
  pw_clim.npz) and Flash flooding (the app's own flash flood odds, or NWS flash flood guidance 1-24 h).
  Data: hourly.json gained 'pwat' layers (1/50 in) and 'pwn' usual amounts; snd/*.json gained 's' (radar dBZ, rotation, precip type,
  precipitable water per square) so tomorrow's hours have them too. sndProfile now decodes a file once (was once per square).

2026-12-19  Dew point tool (Tornadoes, Hail, Wind, Rain)
  Hourly: HRRR 2 m dew point (new 'dew' layers in hourly.json, F+40), then tomorrow every hour from the soundings' surface dew point.
  Daily/Weekly/Monthly: dewpt.py -> dew/dew.json, once a day: each storm day's (12Z-12Z) high dew point for 35 days from the GEFS
  control's 2 m specific humidity - the same q2_max ingredient the app's day-ahead and week-2 models use - with each square's usual
  surface pressure. Weeks average the days in GR.win; months blend the model's days with the usual for the rest; months past the model
  show the usual. Usual: td_clim.npz, 2000-2019 GEFS reforecast lead-2 q2_max, 31-day smoothed, same conversion (so forecast and usual
  match). "Compared with usual" view on Daily/Weekly/Monthly.
