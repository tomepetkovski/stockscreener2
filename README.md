# Backend (put next to your Python files)

Folder layout on the server repo:

    streamlit_app.py            <- your current Streamlit file (unchanged; or set TERMINAL_MODULE)
    enhanced_breakout_engine.py
    enhanced_risk_manager.py
    decision_engine.py
    upside_engine.py
    investment_quality.py
    decision_context.py
    macro_sentiment_engine.py
    terminal_enhancements.py
    finnhub_client.py
    journal.py, telegram_scanner.py (if used)
    api.py                      <- this patch
    requirements.txt
    Dockerfile

## Deploy (Render / Railway / Fly)
1. Push the folder to GitHub, create a Web Service from the Dockerfile (>= 1 GB RAM).
2. Env vars: API_TOKEN=<long random>, FINNHUB_API_KEYS=..., TERMINAL_MODULE=streamlit_app,
   ALLOWED_ORIGINS=https://tom-equity-scope.vercel.app, WORKERS=3, MAX_SYMBOLS=40
   (optional) AUTO_SCAN_HOURS=4, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
3. Test:
       curl https://YOUR-BACKEND/api/health
       curl -H "x-api-key: TOKEN" https://YOUR-BACKEND/api/market
       curl -X POST -H "x-api-key: TOKEN" -H "content-type: application/json" \
            -d '{"symbols":["AAPL","NVDA"],"use_ml":false}' https://YOUR-BACKEND/api/scan
       curl -H "x-api-key: TOKEN" https://YOUR-BACKEND/api/scan/<job_id>

## Endpoints
GET  /api/health        public
GET  /api/market        regime, breadth, sector rotation, pressure/state
POST /api/scan          body: symbols[], asset_class, min_confidence, use_ml, use_order_flow,
                        use_mtf_ema, use_monte_carlo, top_n   -> {job_id}
GET  /api/scan/{id}     status running|done|error + progress + result.proposals
GET  /api/latest        last finished scan (instant load for the page)
GET  /api/chart/{sym}   candles + EMA9/21/50
