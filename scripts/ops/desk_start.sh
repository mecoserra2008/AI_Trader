#!/usr/bin/env bash
# Start every desk process detached (survives session interrupts). PIDs -> logs/run/<name>.pid. Stop: scripts/ops/desk_stop.sh. Usage: desk_start.sh [name ...]
# No OS auto-start (no Task Scheduler / Startup-folder entry, a standing user constraint): run this script again after every reboot.
cd "C:/Users/Asus/Desktop/AI_Trader"
ONLY=" $* "   # optional: names to start (e.g. `desk_start.sh daily_ops`); none = all
start() { name=$1; shift; [ "$ONLY" != "  " ] && [[ "$ONLY" != *" $name "* ]] && return 0; nohup bash -c "$*" >/dev/null 2>&1 & echo $! > logs/run/$name.pid; echo "$name msys pid $!"; }
export RUST_LOG=info PYTHONIOENCODING=utf-8
start updater   'while true; do L=logs/updater_$(date -u +%Y%m%d).log; echo "### start $(date -u +%FT%TZ)" >> $L; ./bin/atx-updater.exe update --loop >> $L 2>&1; echo "### exited $?; restart in 10s" >> $L; sleep 10; done'
start collector 'while true; do L=logs/collector_$(date -u +%Y%m%d).log; echo "### start $(date -u +%FT%TZ)" >> $L; ./bin/atx-collector.exe collect >> $L 2>&1; echo "### exited $?; restart in 10s" >> $L; sleep 10; done'
start live_nn   'while true; do now=$(date -u +%s); next=$(( (now/3600+1)*3600 + 180 )); while [ $(date -u +%s) -lt $next ]; do sleep 30; done; L=logs/live_nn_$(date -u +%Y%m%d).log; want="nn-$(date -u +%Y%m%dT%H)"; echo "### $(date -u +%FT%TZ)" >> $L; uv run --extra ml python scripts/live_nn.py >> $L 2>&1; echo "### exit $?" >> $L; if ! head -1 research/live/LATEST.md | grep -q "$want"; then sleep 300; echo "### $(date -u +%FT%TZ) retry (wanted $want)" >> $L; uv run --extra ml python scripts/live_nn.py >> $L 2>&1; echo "### exit $?" >> $L; fi; done'
start vol_ml    'while true; do now=$(date -u +%s); next=$(( (now/3600+1)*3600 + 60 )); while [ $(date -u +%s) -lt $next ]; do sleep 30; done; echo "### $(date -u +%FT%TZ)" >> logs/vol_ml_forward.log; uv run --extra ml python scripts/vol_ml_log.py >> logs/vol_ml_forward.log 2>&1; done'
start news_alt  'while true; do now=$(date -u +%s); next=$(( (now/86400+1)*86400 + 4500 )); while [ $(date -u +%s) -lt $next ]; do sleep 30; done; echo "### $(date -u +%FT%TZ)" >> logs/news_alt_update.log; uv run python -c "from ai_trader.news.alt import update; print(update())" >> logs/news_alt_update.log 2>&1; done'
start desk_collect 'uv run python scripts/desk_collect.py --rss-counts >> logs/desk_collect.log 2>&1'
start level_watch  'uv run python scripts/level_watch.py --levels 67376.52 65904.12 65270.68 64494.49 63836.28 63000 62067.96 61899.2 57756 57719.9 56799.9 56000 55000 >> logs/level_watch.stdout.log 2>&1'
start dashboard    'uv run --extra ml python scripts/live_dashboard.py >> logs/live_dashboard.log 2>&1'
start tape         './target/scalp/atx-tape.exe tape >> logs/tape.stdout.log 2>&1'
start xvenue       '.venv/Scripts/python.exe scripts/xvenue_tape.py --symbols KAVA SOPH RARE >> logs/xvenue_tape.stdout.log 2>&1'
start xs_v4        'uv run --extra ml python scripts/live_xs_v4.py --loop >> data/journal/live_xs_v4/loop.log 2>&1'
# Plan time stops (intent context.time_stop_h): closes due BOT trades reduce-only, never opens anything. Runs from a copy
# (bin/atx-live.exe) so builds don't hit a locked binary; refresh the copy after changing crates/atx/src/live.rs.
start watchdog  'while true; do L=logs/watchdog_$(date -u +%Y%m%d).log; echo "### start $(date -u +%FT%TZ)" >> $L; AI_TRADER_ENVIRONMENT=mainnet AI_TRADER_ALLOW_MAINNET=1 ./bin/atx-live.exe live watchdog --interval 60 2>&1 | grep --line-buffered -v -iE "balance|equity|wallet|available" >> $L; echo "### exited; restart in 30s" >> $L; sleep 30; done'
# D1 stop-sigma shadow (ai_trader.risk.sigma): hourly at hh:02:30, wall-clock polling every 30 s (suspend-safe); appends
# data/journal/sigma_shadow/<date>.jsonl, refreshes the 5m RV store, then scores and takes the one-time switch gate.
start sigma_shadow 'uv run python scripts/sigma_shadow.py --loop >> logs/sigma_shadow.log 2>&1'
# D2 / D3 live entry gates (src/ai_trader/live/gates.py): data/live/gates.json every 60 s on the wall clock (suspend-safe).
# atx live refuses every new entry while the file is missing or older than 5 min, so start this BEFORE deploying an atx
# binary that reads it; closes, stops, reconcile and the watchdog never read it.
start live_gates   '.venv/Scripts/python.exe scripts/live_gates.py --loop >> logs/live_gates.log 2>&1'
# D8 daily data jobs (ai_trader.storage.daily): cold flow_3s days compacted + rolled up to flow_1m (reversible), the last
# 2 days of flow_bars from the trade archive, the 08:00 Deribit surface (deribit_svi). 08:20 UTC daily, wall-clock
# polling every 60 s (suspend-safe), through the governor; atx runs from bin/atx-ops.exe (a copy, like the others).
start daily_ops 'while true; do now=$(date -u +%s); next=$(( now/86400*86400 + 30000 )); if [ $now -ge $next ]; then next=$(( next + 86400 )); fi; while [ $(date -u +%s) -lt $next ]; do sleep 60; done; echo "### $(date -u +%FT%TZ)" >> logs/daily_ops.log; PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 2500 --slots heavy --name daily_ops -- .venv/Scripts/python.exe -m ai_trader.storage.daily >> logs/daily_ops.log 2>&1; echo "### exit $?" >> logs/daily_ops.log; done'
# BIAS stage 2 hourly ledger loop (scripts/ops/biases_hourly.py): ledger update -> SRZ forward pass (flow_1m hold / break) ->
# shadow graded-gate backfill + forward scoring -> WKD forward (daily) -> research/live/BIASES.md. hh:05 UTC, wall-clock polling
# every 45 s (suspend-safe: after a sleep it runs once, not once per missed hour), through the governor. Research only: never
# touches the gate, sessions, the paper book, orders or limits.
start biases    'while true; do now=$(date -u +%s); next=$(( now/3600*3600 + 300 )); if [ $now -ge $next ]; then next=$(( next + 3600 )); fi; while [ $(date -u +%s) -lt $next ]; do sleep 45; done; L=logs/biases_$(date -u +%Y%m%d).log; echo "### $(date -u +%FT%TZ)" >> $L; PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 2 --name biases -- .venv/Scripts/python.exe scripts/ops/biases_hourly.py >> $L 2>&1; echo "### exit $?" >> $L; done'
# FPT forward scorer (H-FPT-21: GLM-L/1h vs the frozen t-mixture, 90 days from 2026-12-07): hourly at hh:20, lake 1h bars only, idempotent.
start fpt_fwd   'while true; do now=$(date -u +%s); next=$(( now/3600*3600 + 1200 )); if [ $now -ge $next ]; then next=$(( next + 3600 )); fi; while [ $(date -u +%s) -lt $next ]; do sleep 45; done; L=logs/fpt_forward_$(date -u +%Y%m%d).log; echo "### $(date -u +%FT%TZ)" >> $L; PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 2 --name fpt_fwd -- .venv/Scripts/python.exe -m ai_trader.research.fpt.forward run >> $L 2>&1; echo "### exit $?" >> $L; done'
# TSX forward (SPCX/TSLA, H-TSX-7/8): daily at 22:30 UTC, collect Bybit + yfinance 5m/1m then score.
start tsx       'while true; do now=$(date -u +%s); next=$(( now/86400*86400 + 81000 )); if [ $now -ge $next ]; then next=$(( next + 86400 )); fi; while [ $(date -u +%s) -lt $next ]; do sleep 60; done; L=logs/tsx_$(date -u +%Y%m%d).log; echo "### $(date -u +%FT%TZ)" >> $L; PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 2 --name tsx_collect -- .venv/Scripts/python.exe scripts/ops/tsx_collect.py >> $L 2>&1; PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 2 --name tsx_fwd -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tsx.forward run >> $L 2>&1; echo "### exit $?" >> $L; done'
# CARRY-F forward paper runner (H-CARRY-1/2, frozen carry_f_v1, Bybit public data): hourly at hh:07; paper only, no orders.
start carry_fwd 'while true; do now=$(date -u +%s); next=$(( now/3600*3600 + 420 )); if [ $now -ge $next ]; then next=$(( next + 3600 )); fi; while [ $(date -u +%s) -lt $next ]; do sleep 45; done; L=logs/carry_forward_$(date -u +%Y%m%d).log; echo "### $(date -u +%FT%TZ)" >> $L; PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 2 --name carry_fwd -- .venv/Scripts/python.exe -m ai_trader.research.carry.forward run >> $L 2>&1; echo "### exit $?" >> $L; done'
# XT cross-venue recorders (agent XT, 2026-11-28; data only: public Bybit websocket + read-only cTrader MCP get_spot_prices,
# 20 req/s round robin). Registered forward sample 2026-11-29..12-12 (H-XT-1..8); the loops end 2026-12-14 01:00 UTC.
start xt_bybit   'while [ $(date -u +%s) -lt 1797638400 ]; do .venv/Scripts/python.exe scripts/xt_bybit_l1.py --until 2026-12-19T00:00:00Z --trades-skip BTCUSDT ETHUSDT >/dev/null 2>>logs/xt_bybit_l1.err; sleep 10; done'
start xt_ctrader 'while [ $(date -u +%s) -lt 1797210000 ]; do .venv/Scripts/python.exe scripts/xt_ctrader_quotes.py --rate 5 --until 2026-12-14T01:00:00Z >/dev/null 2>>logs/xt_ctrader_quotes.err; sleep 10; done'
# XG gold-complex recorder (agent XG, 2026-11-30; data only, public Bybit linear websocket): PAXGUSDT + the four live XAUT dated
# futures (orderbook.1, trades; orderbook.50 for the futures only). Forward quotes for H-XG-17..19 / s2. Ends 2026-12-19 00:00 UTC.
start xg_rec     'while [ $(date -u +%s) -lt 1797638400 ]; do .venv/Scripts/python.exe scripts/xt_bybit_l1.py --symbols PAXGUSDT XAUTUSDT-04DEC26 XAUTUSDT-11DEC26 XAUTUSDT-18DEC26 XAUTUSDT-25DEC26 --depth-symbols XAUTUSDT-04DEC26 XAUTUSDT-11DEC26 XAUTUSDT-18DEC26 XAUTUSDT-25DEC26 --out data/research/xg/live --log logs/xg_rec.log --until 2026-12-19T00:00:00Z >/dev/null 2>>logs/xg_rec.err; sleep 10; done'
