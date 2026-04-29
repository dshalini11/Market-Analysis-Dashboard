import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from utils import (
    init_api_clients, get_stock_data, get_news_sentiment, 
    get_market_analysis, get_top_stocks, get_real_time_quote,
    get_advanced_metrics, get_financial_metrics
)
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

def initialize_session_state():
    if 'api_initialized' not in st.session_state:
        st.session_state.api_initialized = False
        st.session_state.groq_client = None
        st.session_state.last_refresh = None
        st.session_state.auto_refresh = False

def format_large_number(num):
    if num >= 1e12:
        return f"${num/1e12:.1f}T"
    elif num >= 1e9:
        return f"${num/1e9:.1f}B"
    elif num >= 1e6:
        return f"${num/1e6:.1f}M"
    else:
        return f"${num:,.0f}"

def main():
    st.set_page_config(
        page_title="Market Analysis Dashboard",
        page_icon="📈",
        layout="wide"
    )
    
    initialize_session_state()
    
    st.title("📈 Market Analysis Dashboard")
    
    # Settings and controls
    with st.sidebar:
        st.header("⚙️ Settings")
        auto_refresh = st.checkbox("Auto-refresh (30s)", value=st.session_state.auto_refresh)
        if st.button("🔄 Refresh Now"):
            st.cache_data.clear()
            st.session_state.last_refresh = time.time()
        
        st.session_state.auto_refresh = auto_refresh
        
        if st.session_state.auto_refresh:
            if (st.session_state.last_refresh is None or 
                time.time() - st.session_state.last_refresh > 30):
                st.cache_data.clear()
                st.session_state.last_refresh = time.time()
        
        st.markdown("---")
        st.markdown("""
        ### 📊 Features
        - Real-time market data
        - Technical analysis
        - Financial metrics
        - News sentiment
        - AI-powered insights
        """)
        
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: #888; font-size: 0.85em;'>
            <strong>Developed by</strong><br>
            <span style='font-size: 1.05em; color: #ccc;'>Shalini Das</span><br><br>
            <a href='https://www.linkedin.com/in/shalini-d-b94919320/' target='_blank' style='color: #0a66c2; text-decoration: none;'>🔗 LinkedIn</a>
            &nbsp;&nbsp;
            <a href='https://github.com/dshalini11' target='_blank' style='color: #f0f6fc; text-decoration: none;'>🐙 GitHub</a>
        </div>
        """, unsafe_allow_html=True)
    
    if not st.session_state.api_initialized:
        try:
            groq_client = init_api_clients()
            st.session_state.groq_client = groq_client
            st.session_state.api_initialized = True
        except Exception as e:
            st.error(f"Error initializing API: {str(e)}")
            st.info("Please check your .env file and ensure the GROQ_API_KEY is set correctly.")
            return
    
    groq_client = st.session_state.groq_client
    
    # Get top stocks
    with st.spinner('Loading market data...'):
        top_symbols = get_top_stocks()
    
    if not top_symbols:
        st.error("Unable to fetch stock data. Please try again later.")
        return
    
    # Market Analysis Section
    st.header("Market Analysis")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        selected_symbol = st.selectbox("Select a stock:", top_symbols)
    with col2:
        timeframe = st.selectbox("Timeframe:", 
                               ["1mo", "3mo", "6mo", "1y"],
                               index=0)
    
    if selected_symbol:
        # Real-time quote
        quote = get_real_time_quote(selected_symbol)
        if quote:
            quote_cols = st.columns(5)
            with quote_cols[0]:
                st.metric("Real-time Price", 
                         f"${quote['price']:.2f}",
                         f"{quote['change']:+.2f}")
            with quote_cols[1]:
                st.metric("Volume", f"{quote['volume']:,}")
            with quote_cols[2]:
                st.metric("Market Cap", format_large_number(quote['market_cap']))
            with quote_cols[4]:
                st.markdown(f"*Last updated: {quote['timestamp']}*")
        
        # Fetch all data concurrently
        with st.spinner('Analyzing market data and news...'):
            data = get_stock_data(selected_symbol, timeframe)
            news_items, news_text = get_news_sentiment(selected_symbol)
            advanced_metrics = get_advanced_metrics(data)
            financial_metrics = get_financial_metrics(selected_symbol)
            
            if not data.empty:
                # Price Chart with additional indicators
                fig = go.Figure()
                
                # Candlestick chart
                fig.add_trace(go.Candlestick(
                    x=data.index,
                    open=data['Open'],
                    high=data['High'],
                    low=data['Low'],
                    close=data['Close'],
                    name='Price'
                ))
                
                # Technical indicators
                fig.add_trace(go.Scatter(
                    x=data.index, y=data['SMA20'],
                    name='20-day SMA', line=dict(color='orange')
                ))
                fig.add_trace(go.Scatter(
                    x=data.index, y=data['SMA50'],
                    name='50-day SMA', line=dict(color='blue')
                ))
                
                # Bollinger Bands
                if advanced_metrics:
                    fig.add_trace(go.Scatter(
                        x=data.index, y=data['Close'].rolling(window=20).mean() + data['Close'].rolling(window=20).std() * 2,
                        name='Upper BB', line=dict(color='gray', dash='dash')
                    ))
                    fig.add_trace(go.Scatter(
                        x=data.index, y=data['Close'].rolling(window=20).mean() - data['Close'].rolling(window=20).std() * 2,
                        name='Lower BB', line=dict(color='gray', dash='dash')
                    ))
                
                fig.update_layout(
                    title=f"{selected_symbol} Price History",
                    yaxis_title="Price",
                    xaxis_title="Date",
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Technical Analysis
                st.subheader("📊 Technical Analysis")
                tech_cols = st.columns(4)
                
                if advanced_metrics:
                    with tech_cols[0]:
                        rsi = advanced_metrics['rsi']
                        st.metric("RSI (14)", 
                                f"{rsi:.1f}",
                                "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral")
                    with tech_cols[1]:
                        macd = advanced_metrics['macd']
                        signal = advanced_metrics['macd_signal']
                        st.metric("MACD", 
                                f"{macd:.2f}",
                                f"Signal: {signal:.2f}")
                    with tech_cols[2]:
                        st.metric("Bollinger Bands",
                                f"Upper: ${advanced_metrics['upper_band']:.2f}",
                                f"Lower: ${advanced_metrics['lower_band']:.2f}")
                    with tech_cols[3]:
                        st.metric("Volume Analysis",
                                f"{advanced_metrics['high_volume_days']} high vol days",
                                f"Avg: {advanced_metrics['avg_volume']:,.0f}")
                
                # Financial Metrics
                if financial_metrics:
                    st.subheader("💰 Financial Health")
                    for category, metrics in financial_metrics.items():
                        with st.expander(f"{category}"):
                            cols = st.columns(len(metrics))
                            for i, (name, value) in enumerate(metrics.items()):
                                with cols[i]:
                                    if isinstance(value, float):
                                        st.metric(name, f"{value:.2f}")
                                    else:
                                        st.metric(name, value)
                
                # News and Analysis in tabs
                news_tab, analysis_tab = st.tabs(["📰 Latest News", "🤖 AI Analysis"])
                
                with news_tab:
                    if news_items:
                        # Group news by source
                        news_by_source = {}
                        for item in news_items:
                            source = item['source']
                            if source not in news_by_source:
                                news_by_source[source] = []
                            news_by_source[source].append(item)
                        
                        # Display news grouped by source
                        for source, items in news_by_source.items():
                            with st.expander(f"{source} News", expanded=True):
                                for item in items:
                                    st.info(
                                        f"**{item['title']}**\n\n"
                                        f"*{item['timestamp']}*"
                                    )
                    else:
                        st.warning("No recent news found.")
                
                with analysis_tab:
                    analysis = get_market_analysis(selected_symbol, data, news_text, groq_client)
                    
                    if isinstance(analysis, dict) and 'error' not in analysis:
                        # Market Summary and Technical Analysis
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("📊 Market Summary")
                            st.write(analysis.get('market_summary', 'No summary available'))
                            
                            st.subheader("📈 Technical Analysis")
                            st.write(analysis.get('technical_analysis', 'No technical analysis available'))
                        
                        with col2:
                            st.subheader("📰 News Impact")
                            st.write(analysis.get('news_impact', 'No news impact analysis available'))
                            
                            st.subheader("⚠️ Risk Assessment")
                            st.write(analysis.get('risk_assessment', 'No risk assessment available'))
                        
                        # Short-term Outlook
                        st.subheader("🔮 Short-term Outlook")
                        st.success(analysis.get('short_term_outlook', 'No outlook available'))
                    else:
                        st.error(analysis.get('error', 'Unable to generate analysis'))
                        if 'details' in analysis:
                            st.warning(f"Error details: {analysis['details']}")
                    
                    # Additional technical insights
                    if advanced_metrics:
                        with st.expander("📊 Support & Resistance Levels"):
                            support_resist_cols = st.columns(2)
                            with support_resist_cols[0]:
                                st.write("Support Levels:")
                                for level in advanced_metrics['support_levels']:
                                    st.write(f"- ${level:.2f}")
                            with support_resist_cols[1]:
                                st.write("Resistance Levels:")
                                for level in advanced_metrics['resistance_levels']:
                                    st.write(f"- ${level:.2f}")
            else:
                st.error(f"Unable to fetch data for {selected_symbol}")

    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #888; font-size: 0.85em; padding: 10px 0;'>
        Developed by <strong>Shalini Das</strong> &nbsp;|&nbsp;
        <a href='https://www.linkedin.com/in/shalini-d-b94919320/' target='_blank' style='color: #0a66c2; text-decoration: none;'>LinkedIn</a>
        &nbsp;|&nbsp;
        <a href='https://github.com/dshalini11' target='_blank' style='color: #238636; text-decoration: none;'>GitHub</a>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
