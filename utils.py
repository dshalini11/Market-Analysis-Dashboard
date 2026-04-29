import os
from dotenv import load_dotenv
import yfinance as yf
from groq import Groq
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st
import requests
from bs4 import BeautifulSoup
import time
import re

load_dotenv()

def check_environment():
    """Check if all required environment variables are set"""
    required_vars = {
        'GROQ_API_KEY': os.getenv('GROQ_API_KEY'),
    }
    
    missing = [key for key, value in required_vars.items() if not value]
    if missing:
        raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")

@st.cache_resource
def init_api_clients():
    """Initialize API clients"""
    try:
        check_environment()
        groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))
        return groq_client
    except Exception as e:
        raise ConnectionError(f"Failed to initialize API clients: {str(e)}")

@st.cache_data(ttl=300)
def get_stock_data(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Get historical stock data with caching."""
    try:
        stock = yf.Ticker(symbol)
        
        # Get historical data
        hist = stock.history(period=period, interval="1d", timeout=5, prepost=False)
        if hist.empty:
            return pd.DataFrame()
        
        # Get basic info efficiently
        try:
            info = stock.fast_info
            market_cap = info.market_cap
            pe_ratio = info.pe_ratio if hasattr(info, 'pe_ratio') else 0
        except:
            market_cap = hist['Close'].iloc[-1] * (stock.get_shares_full() or 0)
            pe_ratio = 0
        
        # Calculate metrics
        hist['Market_Cap'] = market_cap
        hist['PE_Ratio'] = pe_ratio
        hist['SMA20'] = hist['Close'].rolling(window=20, min_periods=1).mean()
        hist['SMA50'] = hist['Close'].rolling(window=50, min_periods=1).mean()
        hist['Daily_Return'] = hist['Close'].pct_change()
        hist['Volatility'] = hist['Daily_Return'].rolling(window=20, min_periods=5).std() * (252 ** 0.5)
        
        return hist.ffill().bfill()
    except Exception as e:
        print(f"Error fetching stock data for {symbol}: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=1800)
def get_news_sentiment(symbol: str) -> tuple:
    """Get comprehensive news analysis from multiple sources."""
    try:
        news_items = []
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

        # Finviz News (more reliable source)
        try:
            finviz_url = f"https://finviz.com/quote.ashx?t={symbol}"
            response = requests.get(finviz_url, headers=headers, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            news_table = soup.find(id='news-table')
            if news_table:
                for row in news_table.findAll('tr')[:5]:
                    title = row.a.text
                    date_data = row.td.text.strip().split(' ')
                    if len(date_data) == 2:
                        timestamp = f"{date_data[0]} {date_data[1]}"
                    else:
                        timestamp = date_data[0]
                    
                    news_items.append({
                        'source': 'Finviz',
                        'title': title,
                        'timestamp': timestamp
                    })
        except Exception as e:
            print(f"Error fetching Finviz news: {e}")

        # Yahoo Finance News (backup source)
        try:
            yahoo_url = f"https://finance.yahoo.com/quote/{symbol}/news"
            response = requests.get(yahoo_url, headers=headers, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            
            for article in soup.find_all('h3', limit=5):
                if article.text and len(article.text.strip()) > 10:
                    news_items.append({
                        'source': 'Yahoo Finance',
                        'title': article.text.strip(),
                        'timestamp': datetime.now().strftime("%Y-%m-%d")
                    })
        except Exception as e:
            print(f"Error fetching Yahoo Finance news: {e}")

        # Google Finance News (additional source)
        try:
            google_url = f"https://www.google.com/finance/quote/{symbol}:NASDAQ"
            response = requests.get(google_url, headers=headers, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            
            news_section = soup.find_all('div', {'class': 'yY3Lee'})
            for article in news_section[:5]:
                if article.text and len(article.text.strip()) > 10:
                    news_items.append({
                        'source': 'Google Finance',
                        'title': article.text.strip(),
                        'timestamp': datetime.now().strftime("%Y-%m-%d")
                    })
        except Exception as e:
            print(f"Error fetching Google Finance news: {e}")

        if not news_items:
            return [], "No recent news found."

        # Deduplicate news items
        seen_titles = set()
        unique_news = []
        for item in news_items:
            if item['title'] not in seen_titles:
                seen_titles.add(item['title'])
                unique_news.append(item)

        # Prepare news summary for LLM analysis
        news_summary = "\n\n".join([
            f"{item['source']} ({item['timestamp']}) - {item['title']}"
            for item in unique_news
        ])
        
        return unique_news, news_summary

    except Exception as e:
        print(f"Error in news gathering: {e}")
        return [], "Error fetching news."

@st.cache_data(ttl=3600)
def get_market_analysis(symbol: str, data: pd.DataFrame, news_text: str, _groq_client) -> dict:
    """Get comprehensive market analysis using LLM."""
    if data.empty:
        return {"error": "Unable to analyze due to missing market data."}

    try:
        current_price = data.iloc[-1]['Close']
        price_change = ((current_price / data.iloc[0]['Close'] - 1) * 100)
        
        # Technical Analysis
        sma20 = data['SMA20'].iloc[-1]
        sma50 = data['SMA50'].iloc[-1]
        trend = "BULLISH" if sma20 > sma50 else "BEARISH"
        volatility = data['Volatility'].iloc[-1] * 100
        
        # Calculate additional metrics for analysis
        rsi = data['Close'].diff()
        rsi_gain = rsi.clip(lower=0).rolling(window=14).mean()
        rsi_loss = -rsi.clip(upper=0).rolling(window=14).mean()
        rs = rsi_gain / rsi_loss
        rsi_value = 100 - (100 / (1 + rs.iloc[-1]))
        
        prompt = f"""Analyze {symbol} stock based on the following data:

Market Data:
- Current Price: ${current_price:.2f} ({price_change:+.2f}%)
- Technical Indicators: 
  * SMA20=${sma20:.2f}
  * SMA50=${sma50:.2f}
  * RSI={rsi_value:.1f}
- Current Trend: {trend}
- Volatility: {volatility:.1f}%
- Market Cap: ${data['Market_Cap'].iloc[-1]:,.0f}

Recent News:
{news_text}

Provide a structured analysis in JSON format with these keys:
- market_summary: Overview of current price action and trend
- technical_analysis: Interpretation of technical indicators
- news_impact: How recent news affects the stock
- risk_assessment: Current risks and opportunities
- short_term_outlook: Likely scenarios for next few sessions

Keep each section focused and analytical (2-3 sentences per section)."""

        response = _groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a professional stock market analyst. Provide clear, concise, and objective analysis based on the data provided."},
                {"role": "user", "content": prompt}
            ],
            model="mixtral-8x7b-32768",
            temperature=0.7,
            max_tokens=800
        )
        
        try:
            # Try to parse as JSON first
            import json
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            # If not valid JSON, convert to structured format
            text = response.choices[0].message.content
            sections = ['Market Summary:', 'Technical Analysis:', 'News Impact:', 'Risk Assessment:', 'Short-term Outlook:']
            analysis_dict = {}
            
            current_section = None
            current_text = []
            
            for line in text.split('\n'):
                line = line.strip()
                if any(line.startswith(section) for section in sections):
                    if current_section:
                        analysis_dict[current_section] = ' '.join(current_text)
                    current_section = line.rstrip(':').lower().replace(' ', '_')
                    current_text = []
                elif line:
                    current_text.append(line)
            
            if current_section and current_text:
                analysis_dict[current_section] = ' '.join(current_text)
            
            return analysis_dict
            
    except Exception as e:
        print(f"Error in market analysis: {e}")
        return {
            "error": "Unable to generate analysis at this time.",
            "details": str(e)
        }

@st.cache_data(ttl=3600)
def get_top_stocks() -> list:
    """Get top 10 most actively traded stocks."""
    default_symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'JPM', 'V', 'BRK-B']
    
    def verify_symbol(symbol):
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period='1d', timeout=2)
            return symbol if not hist.empty else None
        except:
            return None
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(verify_symbol, symbol) for symbol in default_symbols]
        available_symbols = [
            symbol for symbol in (f.result() for f in as_completed(futures))
            if symbol is not None
        ]
    
    return available_symbols[:5] if available_symbols else default_symbols[:3]

@st.cache_data(ttl=300)  # 5-minute cache
def get_real_time_quote(symbol: str) -> dict:
    """Get real-time stock quote data."""
    try:
        stock = yf.Ticker(symbol)
        info = stock.fast_info
        quote = {
            'price': info.last_price if hasattr(info, 'last_price') else info.previous_close,
            'change': info.last_price - info.previous_close if hasattr(info, 'last_price') else 0,
            'volume': info.last_volume if hasattr(info, 'last_volume') else 0,
            'market_cap': info.market_cap,
            'timestamp': datetime.now().strftime("%H:%M:%S")
        }
        return quote
    except Exception as e:
        print(f"Error fetching real-time quote for {symbol}: {e}")
        return {}

@st.cache_data(ttl=3600)
def get_advanced_metrics(data: pd.DataFrame) -> dict:
    """Calculate advanced technical indicators and metrics."""
    try:
        # RSI (14-day)
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = data['Close'].ewm(span=12, adjust=False).mean()
        exp2 = data['Close'].ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        
        # Bollinger Bands
        sma = data['Close'].rolling(window=20).mean()
        std = data['Close'].rolling(window=20).std()
        upper_band = sma + (std * 2)
        lower_band = sma - (std * 2)
        
        # Support and Resistance
        high_points = data['High'].nlargest(5)
        low_points = data['Low'].nsmallest(5)
        
        # Volume analysis
        avg_volume = data['Volume'].mean()
        vol_std = data['Volume'].std()
        high_volume_days = len(data[data['Volume'] > (avg_volume + vol_std)])
        
        return {
            'rsi': rsi.iloc[-1],
            'macd': macd.iloc[-1],
            'macd_signal': signal.iloc[-1],
            'upper_band': upper_band.iloc[-1],
            'lower_band': lower_band.iloc[-1],
            'support_levels': low_points.tolist(),
            'resistance_levels': high_points.tolist(),
            'high_volume_days': high_volume_days,
            'avg_volume': avg_volume
        }
    except Exception as e:
        print(f"Error calculating advanced metrics: {e}")
        return {}

@st.cache_data(ttl=1800)
def get_financial_metrics(symbol: str) -> dict:
    """Get detailed financial metrics for a stock."""
    try:
        stock = yf.Ticker(symbol)
        info = stock.info
        
        metrics = {
            'Market Data': {
                'Beta': info.get('beta', 'N/A'),
                'Forward P/E': info.get('forwardPE', 'N/A'),
                'PEG Ratio': info.get('pegRatio', 'N/A'),
                'Price to Book': info.get('priceToBook', 'N/A')
            },
            'Financial Health': {
                'Current Ratio': info.get('currentRatio', 'N/A'),
                'Debt to Equity': info.get('debtToEquity', 'N/A'),
                'Return on Equity': info.get('returnOnEquity', 'N/A'),
                'Profit Margin': info.get('profitMargin', 'N/A')
            },
            'Growth & Value': {
                'Revenue Growth': info.get('revenueGrowth', 'N/A'),
                'Earnings Growth': info.get('earningsGrowth', 'N/A'),
                'Free Cash Flow': info.get('freeCashflow', 'N/A'),
                'Dividend Yield': info.get('dividendYield', 'N/A')
            }
        }
        return metrics
    except Exception as e:
        print(f"Error fetching financial metrics for {symbol}: {e}")
        return {} 