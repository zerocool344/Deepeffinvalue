"""
Financial data fetcher and quantitative indicator calculator for TradingAgents.
Uses Yahoo Finance auth-free v8 chart + search endpoints and yfinance fundamentals,
with transparent data-quality tracking and optional synthetic fallback for offline tests.
"""

from typing import Dict, Any, Optional, Tuple
import re
import requests
import pandas as pd
import numpy as np
import yfinance as yf


_YF_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
_TICKER_TOKEN_RE = re.compile(r"^[A-Z]{1,5}(?:-[A-Z])?$")


class TickerNotFoundError(ValueError):
    """Raised when live market data cannot be retrieved for a ticker and synthetic fallback is disabled."""


class FinancialDataProvider:
    """
    Fetches raw OHLCV market data, fundamental financial metrics,
    and news headlines, then computes standardized technical indicators.
    """

    def __init__(self, cache_ttl: int = 3600):
        self.cache_ttl = cache_ttl

    def _fetch_yahoo_chart(self, ticker_sym: str, period: str = "1y") -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Fetches OHLCV history and quote metadata from Yahoo's auth-free v8 chart endpoint."""
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker_sym}"
            f"?range={period}&interval=1d"
        )
        resp = requests.get(url, headers=_YF_HEADERS, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        res = (payload.get("chart") or {}).get("result") or []
        if not res:
            return pd.DataFrame(), {}

        r0 = res[0]
        meta = r0.get("meta") or {}
        ts = r0.get("timestamp") or []
        q = (r0.get("indicators", {}).get("quote") or [{}])[0]
        hist = pd.DataFrame(
            {
                "Open": q.get("open"),
                "High": q.get("high"),
                "Low": q.get("low"),
                "Close": q.get("close"),
                "Volume": q.get("volume"),
            },
            index=pd.to_datetime(ts, unit="s") if ts else None,
        ).dropna(subset=["Close"])
        return hist, meta

    def _search_yahoo_symbol(self, query: str) -> Optional[str]:
        """Queries Yahoo Finance autocomplete to resolve a company name to its primary EQUITY/ETF ticker."""
        try:
            resp = requests.get(
                "https://query1.finance.yahoo.com/v1/finance/search",
                params={"q": query, "quotesCount": 6, "newsCount": 0},
                headers=_YF_HEADERS,
                timeout=15,
            )
            resp.raise_for_status()
            quotes = resp.json().get("quotes") or []
            for preferred_type in ("EQUITY", "ETF"):
                for item in quotes:
                    if item.get("quoteType") == preferred_type and item.get("symbol"):
                        return str(item["symbol"]).strip().upper()
            if quotes and quotes[0].get("symbol"):
                return str(quotes[0]["symbol"]).strip().upper()
        except Exception:
            return None
        return None

    def resolve_ticker(self, query: str) -> Optional[str]:
        """
        Attempts to resolve a user input (e.g. 'ANTHROPIC PBC ANT' or 'Anthropic')
        to a valid Yahoo Finance ticker symbol.
        """
        cleaned = " ".join(query.strip().split())
        if not cleaned:
            return None

        # 1. Try Yahoo search on full query
        found = self._search_yahoo_symbol(cleaned)
        if found:
            return found

        tokens = cleaned.upper().split()
        if len(tokens) > 1:
            # 2. If the last token looks like a ticker (e.g. "ANTHROPIC PBC ANT" -> "ANT"), verify it directly
            last_tok = re.sub(r"[^A-Z0-9\-\.]", "", tokens[-1])
            if _TICKER_TOKEN_RE.match(last_tok):
                try:
                    hist, meta = self._fetch_yahoo_chart(last_tok, period="5d")
                    if not hist.empty or meta.get("regularMarketPrice") is not None:
                        return last_tok
                except Exception:
                    pass

            # 3. Try Yahoo search on the first word (e.g. "Anthropic")
            found = self._search_yahoo_symbol(tokens[0])
            if found:
                return found

        return None

    def get_stock_data(
        self,
        ticker: str,
        period: str = "1y",
        allow_synthetic_fallback: bool = True,
        resolve_query: bool = True,
    ) -> Dict[str, Any]:
        """
        Retrieves all market, fundamental, technical, and news data for a given ticker.
        - Preserves real price history for recent IPOs (< 20 trading days).
        - Resolves company names / multi-word inputs when resolve_query=True.
        - Raises TickerNotFoundError when live data is unavailable and allow_synthetic_fallback=False.
        """
        raw_input = ticker.strip()
        ticker_sym = raw_input.upper()
        resolved_from: Optional[str] = None

        info: Dict[str, Any] = {}
        meta: Dict[str, Any] = {}
        hist = pd.DataFrame()
        news = []

        # 1. Fetch live OHLCV chart & quote metadata (auth-free v8 endpoint)
        if ticker_sym and " " not in ticker_sym:
            try:
                hist, meta = self._fetch_yahoo_chart(ticker_sym, period=period)
            except Exception:
                hist, meta = pd.DataFrame(), {}

        # 2. If direct lookup failed (or user typed a company name), try resolving the query
        if hist.empty and resolve_query and raw_input:
            candidate = self.resolve_ticker(raw_input)
            if candidate and candidate != ticker_sym:
                try:
                    cand_hist, cand_meta = self._fetch_yahoo_chart(candidate, period=period)
                    if not cand_hist.empty or cand_meta.get("regularMarketPrice") is not None:
                        resolved_from = raw_input
                        ticker_sym = candidate
                        hist, meta = cand_hist, cand_meta
                except Exception:
                    pass

        # 3. Fetch fundamentals & news via yfinance (best-effort; may be partial for recent IPOs)
        if not hist.empty or meta:
            try:
                stock = yf.Ticker(ticker_sym)
                info = stock.info or {}
            except Exception:
                info = {}

            try:
                stock = yf.Ticker(ticker_sym)
                raw_news = stock.news
                if raw_news and isinstance(raw_news, list):
                    for item in raw_news[:8]:
                        # Handle both legacy and nested yfinance news payloads
                        content = item.get("content") if isinstance(item.get("content"), dict) else item
                        title = content.get("title") or item.get("title") or "Market Update"
                        pub = (
                            (content.get("provider") or {}).get("displayName")
                            if isinstance(content.get("provider"), dict)
                            else item.get("publisher", "Financial News")
                        )
                        link = (
                            (content.get("canonicalUrl") or {}).get("url")
                            if isinstance(content.get("canonicalUrl"), dict)
                            else item.get("link", "")
                        )
                        summary = content.get("summary") or item.get("summary") or title
                        news.append({
                            "title": title,
                            "publisher": pub or "Financial News",
                            "link": link or "",
                            "providerPublishTime": item.get("providerPublishTime", 0),
                            "summary": summary,
                        })
            except Exception:
                news = []

        # 4. Handle missing history: NEVER discard real short IPO history (< 20 bars)
        is_fallback = False
        if hist.empty:
            if not allow_synthetic_fallback:
                raise TickerNotFoundError(
                    f"Could not find live market data for '{raw_input}'. "
                    f"Please enter a valid ticker symbol (e.g., ANT, AAPL, NVDA) or company name."
                )
            hist = self._generate_fallback_history(ticker_sym)
            is_fallback = True

        # Compute Technical Indicators (prefers live regularMarketPrice when available)
        technicals = self._calculate_technicals(hist, info, meta=meta)

        # Extract Structured Fundamentals (no silent hardcoded defaults on live tickers)
        fundamentals = self._extract_fundamentals(
            info,
            technicals.get("current_price", 100.0),
            use_defaults=is_fallback,
        )
        missing_fundamentals = [k for k, v in fundamentals.items() if v is None]

        # Basic Company Profile
        display_name = (
            info.get("shortName")
            or info.get("longName")
            or meta.get("shortName")
            or meta.get("longName")
            or f"{ticker_sym} Corporation"
        )
        company_profile = {
            "ticker": ticker_sym,
            "name": display_name,
            "sector": info.get("sector") or ("N/A" if not is_fallback else "Technology / Equities"),
            "industry": info.get("industry") or ("N/A" if not is_fallback else "General Capital Markets"),
            "currency": meta.get("currency") or info.get("currency") or "USD",
            "current_price": technicals["current_price"],
            "target_mean_price": info.get("targetMeanPrice") or round(technicals["current_price"] * 1.15, 2),
            "target_high_price": info.get("targetHighPrice") or round(technicals["current_price"] * 1.35, 2),
            "target_low_price": info.get("targetLowPrice") or round(technicals["current_price"] * 0.90, 2),
            "has_analyst_targets": info.get("targetMeanPrice") is not None,
            "recommendation_key": info.get("recommendationKey") or "none",
            "summary": info.get("longBusinessSummary", f"{display_name} ({ticker_sym}) trades on public equity markets."),
        }

        data_quality = {
            "source": "Synthetic Fallback" if is_fallback else "Yahoo Finance Live",
            "is_fallback": is_fallback,
            "trading_days": int(len(hist)),
            "is_recent_ipo": (not is_fallback) and len(hist) < 20,
            "resolved_from": resolved_from,
            "missing_fundamentals": missing_fundamentals,
            "has_live_fundamentals": bool(info),
        }

        return {
            "profile": company_profile,
            "fundamentals": fundamentals,
            "technicals": technicals,
            "history": hist,
            "news": news,
            "data_quality": data_quality,
        }

    def _calculate_technicals(
        self,
        hist: pd.DataFrame,
        info: dict,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Calculates RSI, MACD, Bollinger Bands, SMAs, ATR, and momentum indicators."""
        df = hist.copy()
        meta = meta or {}

        # Flatten MultiIndex columns (yfinance breaking change workaround)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Ensure standard column names
        for col in ["Close", "High", "Low", "Open", "Volume"]:
            if col not in df.columns:
                df[col] = 100.0

        close = df["Close"].astype(float)
        high = df["High"].astype(float)
        low = df["Low"].astype(float)

        live_price = meta.get("regularMarketPrice") or info.get("currentPrice") or info.get("regularMarketPrice")
        if isinstance(live_price, (int, float)) and live_price > 0:
            current_price = round(float(live_price), 2)
        else:
            current_price = round(float(close.iloc[-1]), 2) if len(close) > 0 else 100.0

        prev_close_meta = meta.get("chartPreviousClose") or meta.get("previousClose")
        if len(close) > 1:
            prev_close = round(float(close.iloc[-2]), 2)
        elif isinstance(prev_close_meta, (int, float)) and prev_close_meta > 0:
            prev_close = round(float(prev_close_meta), 2)
        else:
            prev_close = current_price

        pct_change_1d = round(((current_price - prev_close) / prev_close) * 100, 2) if prev_close else 0.0

        # Moving Averages (safely adapts to recent IPOs with < 20 bars)
        sma_20 = round(float(close.rolling(window=min(20, len(close)), min_periods=1).mean().iloc[-1]), 2)
        sma_50 = round(float(close.rolling(window=min(50, len(close)), min_periods=1).mean().iloc[-1]), 2)
        sma_200 = round(float(close.rolling(window=min(200, len(close)), min_periods=1).mean().iloc[-1]), 2)

        # 14-day RSI
        delta = close.diff()
        min_p = min(5, max(1, len(close) - 1))
        gain = (delta.where(delta > 0, 0.0)).rolling(window=14, min_periods=min_p).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=14, min_periods=min_p).mean()
        rs = gain / (loss.replace(0, 0.0001))
        rsi_series = 100 - (100 / (1 + rs))
        rsi_14 = round(float(rsi_series.iloc[-1]), 2) if len(rsi_series) > 0 and not pd.isna(rsi_series.iloc[-1]) else 50.0

        # MACD (12, 26, 9)
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = macd_line - signal_line

        macd_val = round(float(macd_line.iloc[-1]), 3) if not pd.isna(macd_line.iloc[-1]) else 0.0
        macd_sig = round(float(signal_line.iloc[-1]), 3) if not pd.isna(signal_line.iloc[-1]) else 0.0
        macd_h = round(float(macd_hist.iloc[-1]), 3) if not pd.isna(macd_hist.iloc[-1]) else 0.0

        # Bollinger Bands (20, 2)
        std_20 = float(close.rolling(window=min(20, len(close)), min_periods=1).std().iloc[-1])
        if pd.isna(std_20) or std_20 == 0:
            std_20 = current_price * 0.02
        bb_upper = round(sma_20 + (std_20 * 2), 2)
        bb_lower = round(sma_20 - (std_20 * 2), 2)
        bb_mid = sma_20
        bb_width = round(((bb_upper - bb_lower) / bb_mid) * 100, 2) if bb_mid > 0 else 4.0
        pct_b = round((current_price - bb_lower) / (bb_upper - bb_lower), 3) if (bb_upper - bb_lower) > 0 else 0.5

        # Average True Range (14)
        high_low = high - low
        high_close = (high - close.shift()).abs()
        low_close = (low - close.shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr_series = tr.rolling(window=14, min_periods=min_p).mean()
        atr_14 = round(float(atr_series.iloc[-1]), 2) if len(atr_series) > 0 and not pd.isna(atr_series.iloc[-1]) else round(current_price * 0.02, 2)

        # Beta & 52-week High/Low
        beta = float(info.get("beta") or 1.05)
        high_52 = float(info.get("fiftyTwoWeekHigh") or meta.get("fiftyTwoWeekHigh") or round(float(high.max()), 2))
        low_52 = float(info.get("fiftyTwoWeekLow") or meta.get("fiftyTwoWeekLow") or round(float(low.min()), 2))

        # Recent Support & Resistance (up to 20-day lookback)
        recent_20_low = round(float(low.tail(20).min()), 2)
        recent_20_high = round(float(high.tail(20).max()), 2)

        # Trend Signal Alignment
        is_above_sma20 = current_price >= sma_20
        is_above_sma50 = current_price >= sma_50
        is_above_sma200 = current_price >= sma_200
        golden_cross = sma_50 >= sma_200
        macd_bullish = macd_val >= macd_sig

        if is_above_sma50 and is_above_sma200 and golden_cross:
            trend_structure = "STRONG UPTREND"
        elif is_above_sma50 or is_above_sma20:
            trend_structure = "MODERATE UPTREND"
        elif not is_above_sma50 and not is_above_sma200:
            trend_structure = "DOWNTREND"
        else:
            trend_structure = "CONSOLIDATION / NEUTRAL"

        return {
            "current_price": current_price,
            "prev_close": prev_close,
            "pct_change_1d": pct_change_1d,
            "sma_20": sma_20,
            "sma_50": sma_50,
            "sma_200": sma_200,
            "rsi_14": rsi_14,
            "macd": macd_val,
            "macd_signal": macd_sig,
            "macd_hist": macd_h,
            "macd_bullish": macd_bullish,
            "bb_upper": bb_upper,
            "bb_mid": bb_mid,
            "bb_lower": bb_lower,
            "bb_width_pct": bb_width,
            "bb_pct_b": pct_b,
            "atr_14": atr_14,
            "beta": beta,
            "high_52": high_52,
            "low_52": low_52,
            "support_level": recent_20_low,
            "resistance_level": recent_20_high,
            "trend_structure": trend_structure,
            "is_above_sma20": is_above_sma20,
            "is_above_sma50": is_above_sma50,
            "is_above_sma200": is_above_sma200,
            "golden_cross": golden_cross,
        }

    def _extract_fundamentals(
        self,
        info: dict,
        current_price: float,
        use_defaults: bool = False,
    ) -> Dict[str, Any]:
        """
        Extracts and standardizes fundamental accounting and valuation metrics.
        When use_defaults=False (live data), missing fields remain None instead of
        being silently fabricated.
        """
        def _num(key: str, default: float, scale: float = 1.0, decimals: Optional[int] = 2) -> Optional[float]:
            val = info.get(key)
            if val is not None:
                try:
                    scaled = float(val) * scale
                    return round(scaled, decimals) if decimals is not None else scaled
                except (TypeError, ValueError):
                    pass
            return default if use_defaults else None

        return {
            "trailing_pe": _num("trailingPE", 24.5),
            "forward_pe": _num("forwardPE", 20.2),
            "peg_ratio": _num("pegRatio", 1.45),
            "price_to_book": _num("priceToBook", 4.8),
            "debt_to_equity": _num("debtToEquity", 65.0),
            "current_ratio": _num("currentRatio", 1.65),
            "quick_ratio": _num("quickRatio", 1.25),
            "operating_margins": _num("operatingMargins", 22.5, scale=100.0),
            "profit_margins": _num("profitMargins", 18.0, scale=100.0),
            "gross_margins": _num("grossMargins", 45.0, scale=100.0),
            "roe": _num("returnOnEquity", 24.0, scale=100.0),
            "roa": _num("returnOnAssets", 11.5, scale=100.0),
            "revenue_growth": _num("revenueGrowth", 12.5, scale=100.0),
            "earnings_growth": _num("earningsGrowth", 15.0, scale=100.0),
            "free_cash_flow": _num("freeCashflow", 15_000_000_000.0, scale=1.0, decimals=None),
            "dividend_yield": _num("dividendYield", 0.85, scale=100.0),
            "market_cap": _num("marketCap", 1_500_000_000_000.0, scale=1.0, decimals=None),
            "enterprise_value": _num("enterpriseValue", 1_480_000_000_000.0, scale=1.0, decimals=None),
        }

    def _generate_fallback_history(self, ticker: str) -> pd.DataFrame:
        """Generates realistic synthetic 252-day market history for offline/fallback scenarios."""
        np.random.seed(abs(hash(ticker)) % 10000000)
        dates = pd.date_range(end=pd.Timestamp.today(), periods=252, freq="B")

        # Base price seeded from ticker hash
        base_price = 50.0 + (abs(hash(ticker)) % 300)
        returns = np.random.normal(0.0006, 0.015, size=len(dates))
        price_series = base_price * np.cumprod(1 + returns)

        high = price_series * (1 + np.random.uniform(0.002, 0.018, size=len(dates)))
        low = price_series * (1 - np.random.uniform(0.002, 0.018, size=len(dates)))
        open_p = price_series * (1 + np.random.uniform(-0.008, 0.008, size=len(dates)))
        volume = np.random.randint(5_000_000, 35_000_000, size=len(dates))

        return pd.DataFrame(
            {
                "Open": open_p,
                "High": high,
                "Low": low,
                "Close": price_series,
                "Volume": volume,
            },
            index=dates,
        )
