"""
Bull Researcher Agent for TradingAgents.
Advocates for long positioning, identifies upside catalysts, and defends thesis during debate.
"""

from typing import Dict, Any, Optional


class BullResearcher:
    """
    Formulates institutional bull case, sets upside price targets, and debates Bear researcher.
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

    def generate_thesis(
        self,
        state: Dict[str, Any],
        round_num: int = 1,
        bear_argument: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generates initial Bull thesis (Round 1) or rebuttal against Bear counter-points (Rounds > 1).
        """
        profile = state.get("profile", {})
        fund = state.get("fundamentals", {})
        tech = state.get("technicals", {})
        sent = state.get("sentiment", {})

        ticker = profile.get("ticker", "ASSET")
        current_price = tech.get("current_price", 100.0)
        target_mean = profile.get("target_mean_price", current_price * 1.20)
        target_high = profile.get("target_high_price", current_price * 1.35)

        # Calculate upside target: at least 15% above current price or target high
        upside_target = round(max(target_mean, target_high, current_price * 1.15), 2)
        upside_pct = round(((upside_target - current_price) / current_price) * 100, 1)

        fund_score = fund.get("score", 60.0)
        tech_score = tech.get("score", 60.0)
        sent_score = sent.get("score", 60.0)
        bull_conviction = int(min(98, max(25, (fund_score * 0.4 + tech_score * 0.35 + sent_score * 0.25) * 1.1)))

        metrics = fund.get("metrics", {})
        roe = metrics.get("roe")
        rev_growth = metrics.get("revenue_growth")
        fcf = metrics.get("free_cash_flow")

        catalysts = []
        if roe is not None and roe > 15.0:
            catalysts.append(f"High Return on Equity ({roe}%) supports compounding reinvestment advantage.")
        if rev_growth is not None and rev_growth > 8.0:
            catalysts.append(f"Strong organic revenue growth ({rev_growth}%) outpaces industry peers.")
        if tech.get("trend_bias") == "BULLISH":
            catalysts.append("Robust technical trend alignment with price trading above key structural moving averages.")
        if sent.get("sentiment_tier") == "BULLISH":
            catalysts.append("Favorable institutional analyst revisions and positive news velocity.")
        if not catalysts:
            catalysts.append("Resilient core market franchise with secular tailwinds and long-term expansion potential.")
            catalysts.append("Attractive risk/reward entry point with favorable asymmetric upside skew.")

        fcf_clause = (
            f"and free cash flow durability (${fcf / 1e9:.1f}B)"
            if fcf is not None
            else "and long-term operating leverage potential"
        )
        support = tech.get("levels", {}).get("support", round(current_price * 0.92, 2))

        if round_num == 1:
            dialogue = (
                f"**Bull Thesis (Round 1):** We recommend accumulation of **{ticker}** with a 12-month "
                f"upside target of **${upside_target:,.2f} (+{upside_pct}%)**. The asset is supported by a "
                f"Fundamental Score of `{fund_score}/100` and Technical Momentum at `{tech_score}/100`. "
                f"Key catalysts driving our upside thesis: {'; '.join(catalysts[:2])}."
            )
        else:
            dialogue = (
                f"**Bull Counter-Rebuttal (Round {round_num}):** While the Bear raises valid short-term risk factors "
                f"regarding market friction and valuation multiples, they materially underestimate {ticker}'s pricing "
                f"power {fcf_clause}. Pullbacks toward support (${support:,.2f}) have historically served as "
                f"high-alpha entry points. We maintain our upside objective of **${upside_target:,.2f}**."
            )

        return {
            "round": round_num,
            "speaker": "Bull Researcher",
            "avatar": "🐂",
            "upside_target_price": upside_target,
            "upside_potential_pct": upside_pct,
            "conviction": bull_conviction,
            "catalysts": catalysts,
            "dialogue": dialogue,
        }
