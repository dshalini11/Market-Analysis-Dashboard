# Market Analysis Dashboard

A professional-grade market analysis dashboard providing real-time insights and AI-powered analysis for stocks.

## Features

- 📊 Real-time Market Data
  - Live price updates
  - Technical indicators (SMA, RSI, MACD, Bollinger Bands)
  - Volume analysis
  - Support and resistance levels

- 📈 Advanced Technical Analysis
  - Candlestick charts
  - Moving averages
  - Momentum indicators
  - Volatility metrics

- 💰 Financial Health Metrics
  - Market ratios (P/E, PEG, Beta)
  - Financial performance
  - Growth metrics
  - Dividend information

- 📰 Multi-source News Integration
  - Finviz financial news
  - Yahoo Finance updates
  - Google Finance coverage
  - Real-time news aggregation

- 🤖 AI-Powered Analysis
  - Market trend analysis
  - Technical interpretation
  - News impact assessment
  - Risk evaluation
  - Short-term outlook predictions

## Setup

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file with your API key:
```
GROQ_API_KEY=your_groq_api_key
```

3. Run the application:
```bash
streamlit run app.py
```

## Usage

1. The dashboard will automatically display top traded stocks
2. Select a stock to view detailed analysis:
   - Real-time price and market data
   - Technical analysis with multiple indicators
   - Latest news from multiple sources
   - AI-generated market insights
   - Financial health metrics

3. Features for better analysis:
   - Auto-refresh option (30-second intervals)
   - Manual refresh button
   - Multiple timeframe selection
   - Interactive charts
   - Expandable sections for detailed metrics

## Data Sources

- Market Data: Yahoo Finance API
- News: Finviz, Yahoo Finance, Google Finance
- Analysis: Groq LLM API (Mixtral-8x7b model)

## Requirements

- Python 3.8+
- Internet connection for real-time data
- Groq API key for AI analysis

## Developer

**Shalini Das**

- [LinkedIn](https://www.linkedin.com/in/shalini-d-b94919320/)
- [GitHub](https://github.com/dshalini11)