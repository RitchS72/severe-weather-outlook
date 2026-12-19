#!/bin/bash
# Hourly check: rebuild the Severe Weather Outlook map only when a new GEFS (daily) or HRRR (every 6 h) run is out.
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /home/claude/gefs /home/claude/grid /home/claude/hurr /home/claude/hrrr /home/claude/ecmwf
cp "$SRC"/gefs/* /home/claude/gefs/; cp "$SRC"/grid/* /home/claude/grid/; cp "$SRC"/hurr/* /home/claude/hurr/; cp "$SRC"/hrrr/* /home/claude/hrrr/; cp "$SRC"/ecmwf/* /home/claude/ecmwf/ 2>/dev/null || true
pip install --break-system-packages -q "scikit-learn==1.9.1" "numpy==2.5.3" scipy eccodes requests pyshp matplotlib >/dev/null 2>&1 || true
# long-term learning records live in the repository's state folder
export STATE_DIR="$SRC/../state"; [ -d "$STATE_DIR" ] || export STATE_DIR=/home/claude/grid
cd /home/claude/grid
NEW=$(python3 check_new.py)
echo "$NEW"
# a run started by hand rebuilds unless told not to (the outside timer sends force=no), so page or settings changes go live without waiting for new NOAA data
if [ -z "$NEW" ] && [ "$FORCE" != "yes" ]; then echo "NO_UPDATE"; exit 0; fi
GEFS=$(echo "$NEW" | awk '/^GEFS/{print $2}')
# if the saved GEFS forecast is missing or older than the last one used (GitHub can clear its cache), make it again
if [ -z "$GEFS" ]; then GEFS=$(python3 -c "
import json,numpy as np
g=json.load(open('state.json')).get('gefs','')
try: r=str(np.load('pred_gefs.npz',allow_pickle=True)['run'])
except Exception: r=''
print(g if g!=r else '')" 2>/dev/null || true); fi
HRRR_D=$(python3 -c "import json,os; print(json.load(open('state.json')).get('hrrr','').split(' ')[0] if os.path.exists('state.json') else '')")
HRRR_C=$(python3 -c "import json,os; s=json.load(open('state.json')) if os.path.exists('state.json') else {}; print((s.get('hrrr','')+' ').split(' ')[1])")
NH=$(echo "$NEW" | awk '/^HRRR/{print $2" "$3}')
if [ -n "$NH" ]; then HRRR_D=${NH% *}; HRRR_C=${NH#* }; fi
if [ -n "$GEFS" ] || [ ! -f pred_gefs.npz ] || [ ! -f pred_extra.npz ] || [ ! -f pred_trop.npz ]; then     # snow, freezing rain, EF3+ and tropical odds must be kept with the rest
  OMP_NUM_THREADS=2 python3 predict_gefs.py $GEFS
fi
# week 2 from the 35-day GEFS run, once per run
python3 -c "import numpy as np,sys; sys.exit(0 if str(np.load('w35_live.npz')['run'])==str(np.load('pred_gefs.npz',allow_pickle=True)['run']) else 1)" 2>/dev/null || timeout 400 python3 gefs35_live.py $(python3 -c "import numpy as np; print(np.load('pred_gefs.npz',allow_pickle=True)['run'])") || rm -f w35_live.npz
python3 -c "import numpy as np,sys; sys.exit(0 if str(np.load('gday_live.npz')['run'])==str(np.load('pred_gefs.npz',allow_pickle=True)['run']) else 1)" 2>/dev/null || timeout 300 python3 gefsday_live.py $(python3 -c "import numpy as np; print(np.load('pred_gefs.npz',allow_pickle=True)['run'])") || rm -f gday_live.npz
timeout 600 python3 track.py before || true      # score finished days, relearn weekly, fetch the trial models when needed
if [ -n "$HRRR_D" ]; then
  PREV=$(python3 -c "import datetime as dt; t=dt.datetime.strptime('$HRRR_D $HRRR_C','%Y-%m-%d %H')-dt.timedelta(hours=6); print(t.strftime('%Y-%m-%d %H'))")
  OMP_NUM_THREADS=2 python3 predict_hrrr.py $PREV "$HRRR_D" "$HRRR_C" || python3 predict_hrrr.py
else python3 predict_hrrr.py; fi
timeout 300 python3 violent.py || rm -f violent.npz     # experimental EF3+ odds for today
timeout 500 python3 coast_lake.py || rm -f coast_lake.npz     # nor'easters and lake-effect snow, once per GEFS run
timeout 400 python3 rain_amount.py || rm -f rain_amount.npz     # rain inches, heavy rain and flash flood odds
timeout 300 python3 snow_amount.py || rm -f snow_amount.npz     # expected snow in inches
timeout 300 python3 temp_blend.py || rm -f temp_blend.npz     # highs and lows blended with the National Blend of Models
timeout 300 python3 winter_nbm.py || rm -f winter_blend.npz     # winter odds blended with the National Blend of Models
python3 track.py after || true                   # save this morning's forecasts once a day
python3 nhc_live.py || true
timeout 300 python3 tc_models.py || rm -f tcm.json    # hurricane model tracks, only for storms in range
python3 enso_live.py || true
python3 analog_live.py || true
timeout 300 python3 long_range.py || rm -f long_range.npz     # monthly rain and snow outlook
timeout 300 python3 severe_lead.py || rm -f severe_lead_out.npz     # tornado, hail and wind outlook months ahead
python3 hourly.py || true
timeout 240 python3 sounding.py || true      # soundings for the Hourly tab (loaded only when a spot is clicked)
timeout 300 python3 sounding.py daily || true      # one per day at 6 pm Central for the Daily tab
timeout 720 python3 sounding.py tomorrow || true      # tomorrow every hour (soundings plus radar, rotation, precip type, moisture), from each new HRRR 48-hour run
timeout 240 python3 sst.py || true      # sea temperatures for the hurricane map, once a day
timeout 240 python3 trop.py || true      # hurricane tools: wind shear and dry air from GEFS, once a day
timeout 300 python3 dewpt.py || true      # dew point tool: 35 days of storm-day high dew points from GEFS, once a day
python3 selfcheck.py check || true      # monthly: switch off any model layer that has stopped beating the usual
python3 scorecard.py || rm -f scorecard.json      # this map against SPC on finished days
RUNDATE=$(python3 -c "import numpy as np; print(np.load('pred.npz',allow_pickle=True)['run'])")
python3 build_grid_data.py "$RUNDATE" grid_new.json      # a failure here stops the run, so an old map is never reported as new
mv grid_new.json grid.json
python3 selfcheck.py snap || true
python3 build_grid_html.py template_grid.html grid.json "Severe Weather Outlook Map.html"
python3 -c "
import json,numpy as np
p=np.load('pred.npz',allow_pickle=True); h=json.load(open('hourly.json'))['run'] if __import__('os').path.exists('hourly.json') else ''
hs=h[:10]+' '+h[11:13] if h else ''
hr=str(p['hrrr']).replace('Z','')
json.dump({'gefs':str(p['run']),'hrrr':hr,'hourly':hs},open('state.json','w'))"
mkdir -p /mnt/user-data/outputs/daily
cp "Severe Weather Outlook Map.html" grid.json score_log.json pred_gefs.npz state.json /mnt/user-data/outputs/daily/
[ -f hourly.json ] && cp hourly.json /mnt/user-data/outputs/daily/ || true
[ -f hrrr_hist.pkl ] && cp hrrr_hist.pkl /mnt/user-data/outputs/daily/ || true
[ -f score_log_summary.json ] && cp score_log_summary.json /mnt/user-data/outputs/daily/ || true
echo "BUILT gefs=$RUNDATE hrrr=$HRRR_D $HRRR_C"
