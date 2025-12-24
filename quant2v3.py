import streamlit as st
import pandas as pd
import akshare as ak
from pytdx.hq import TdxHq_API
import datetime
import time
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# ==========================================
# 1. 深度分析引擎 (保持不变)
# ==========================================
class DeepAnalysisEngine:
    def __init__(self):
        self.api = TdxHq_API()

    def connect(self):
        hosts = [
            ('119.147.212.210', 7709), ('124.71.187.122', 7709),
            ('180.153.18.170', 7709), ('115.238.90.165', 7709)
        ]
        for h, p in hosts:
            try:
                if self.api.connect(h, p, time_out=1): return True
            except: continue
        return False

    def ensure_connect(self):
        try:
            if not self.api.get_security_count(0): return self.connect()
            return True
        except: return self.connect()

    def calculate_rsi(self, prices, period=14):
        if len(prices) < period + 1: return pd.Series([50]*len(prices))
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-9)
        return 100 - (100 / (1 + rs))

    def get_trading_minutes(self, target_time):
        if target_time <= datetime.time(9, 30): return 1
        if target_time >= datetime.time(15, 0): return 240
        if target_time <= datetime.time(11, 30):
            t1 = datetime.datetime.combine(datetime.date.today(), target_time)
            t0 = datetime.datetime.combine(datetime.date.today(), datetime.time(9, 30))
            return max(1, (t1 - t0).seconds // 60)
        t_pm = datetime.datetime.combine(datetime.date.today(), target_time)
        t_start_pm = datetime.datetime.combine(datetime.date.today(), datetime.time(13, 0))
        return 120 + max(0, (t_pm - t_start_pm).seconds // 60)

    def get_market_data(self, market, code, target_date_obj, target_time_obj):
        k_bars = self.api.get_security_bars(9, market, code, 0, 100) 
        if not k_bars: return None
        k_df = self.api.to_df(k_bars)
        k_df['datetime'] = pd.to_datetime(k_df['datetime']).dt.date
        try:
            target_idx = k_df[k_df['datetime'] <= target_date_obj].index[-1]
            days_back = (len(k_df) - 1) - target_idx
        except: return None
        next_day_inc = None
        if target_idx + 1 < len(k_df):
            n_close = k_df.iloc[target_idx + 1]['close']
            t_close = k_df.iloc[target_idx]['close']
            next_day_inc = round((n_close - t_close) / t_close * 100, 2)
        df_k_display = k_df.iloc[max(0, target_idx-30):].copy()
        sub_k = k_df.iloc[:target_idx + 1].copy()
        last_close = sub_k['close'].iloc[-2] if len(sub_k) > 1 else sub_k['close'].iloc[0]
        yesterday_k = sub_k.iloc[-2] if len(sub_k) > 1 else sub_k.iloc[0]
        start_pos = days_back * 240
        bars = self.api.get_security_bars(8, market, code, start_pos, 241) 
        df = self.api.to_df(bars)
        if df is None or df.empty: return None
        df['datetime'] = pd.to_datetime(df['datetime'])
        df_today = df[df['datetime'].dt.date == sub_k['datetime'].iloc[-1]].copy()
        if df_today.empty: return None
        df_today['vwap'] = (df_today['close'] * df_today['vol']).cumsum() / (df_today['vol'].cumsum() + 1e-9)
        df_next = pd.DataFrame()
        if days_back > 0:
            bars_next = self.api.get_security_bars(8, market, code, (days_back-1)*240, 241)
            df_next = self.api.to_df(bars_next)
            if df_next is not None and not df_next.empty:
                df_next['datetime'] = pd.to_datetime(df_next['datetime'])
                df_next = df_next[df_next['datetime'].dt.date == k_df['datetime'].iloc[target_idx+1]].copy()
                if not df_next.empty:
                    df_next['vwap'] = (df_next['close'] * df_next['vol']).cumsum() / (df_next['vol'].cumsum() + 1e-9)
        df_at_time = df_today[df_today['datetime'].dt.time <= target_time_obj].copy()
        if df_at_time.empty: return None
        price_now = df_at_time['close'].iloc[-1]
        vwap_now = df_at_time['vwap'].iloc[-1]
        is_low_rising = False
        segment = len(df_at_time) // 3
        if segment >= 1:
            l1, l2, l3 = df_at_time['low'].iloc[:segment].min(), df_at_time['low'].iloc[segment:segment*2].min(), df_at_time['low'].iloc[segment*2:].min()
            is_low_rising = l3 >= l2 >= l1
        return {
            "code": code, "inc": round((price_now - last_close) / last_close * 100, 2),
            "close_inc": round((df_today['close'].iloc[-1] - last_close) / last_close * 100, 2),
            "next_day_inc": next_day_inc, "est_vol": (df_at_time['vol'].sum() / self.get_trading_minutes(target_time_obj)) * 240,
            "avg_vol_20": sub_k['vol'].iloc[:-1].mean(), "low_rising": is_low_rising, "vwap_last": vwap_now, "price": price_now,
            "is_daily_up": price_now > sub_k['close'].rolling(20).mean().iloc[-1],
            "is_breakout": price_now > sub_k['high'].iloc[-16:-1].max(), "rsi_val": self.calculate_rsi(sub_k['close']).iloc[-1],
            "shadow_perc": round((yesterday_k['high'] - max(yesterday_k['open'], yesterday_k['close'])) / yesterday_k['close'] * 100, 2),
            "df_today": df_today, "df_next": df_next, "df_k": df_k_display, "actual_date": sub_k['datetime'].iloc[-1]
        }

# ==========================================
# 2. 闭环诊断核心增强版 (修正建议不出的问题)
# ==========================================
def calculate_v23_score(data, sticky_threshold, vol_ratio, shadow_limit):
    score, tags = 1, ["活跃属性"]
    if data['est_vol'] >= data['avg_vol_20'] * vol_ratio: score += 1; tags.append("倍量")
    if data['low_rising']: score += 1; tags.append("支撑抬升")
    if data['price'] >= data['vwap_last']: score += 1; tags.append("均线上方")
    if data['is_daily_up']: score += 1; tags.append("日线多头")
    if data['is_breakout']: score += 1; tags.append("平台突破")
    if data['rsi_val'] < 75 and data['shadow_perc'] <= shadow_limit: score += 1; tags.append("基因安全")
    t_gap = (data['price'] - data['vwap_last']) / (data['vwap_last'] + 1e-9)
    if abs(t_gap) <= (sticky_threshold / 100): score += 1; tags.append("极致贴合")
    return score, tags

def advanced_loop_correction(df):
    """
    闭环建议引擎：针对面板参数给出具体的调优方向
    """
    if '次日%' not in df.columns or df['次日%'].isnull().all():
        return None, "⚠️ 需选择【历史复盘】且包含次日行情方可触发闭环建议。"
    
    # 基础计算
    df['当天后续%'] = df['当日收盘%'] - df['分析涨跌%']
    high_score_df = df[df['总星级'] >= 6].copy() # 稍微放宽至6星，增加诊断样本量
    
    if len(high_score_df) < 2: 
        return None, "⚠️ 高分样本太少（少于2只），请调低起步涨幅或加大扫描深度以获得诊断建议。"
    
    # 双红判定（核心逻辑）
    both_red = high_score_df[(high_score_df['当天后续%'] >= 0) & (high_score_df['次日%'] > 0)]
    win_rate = (len(both_red) / len(high_score_df)) * 100
    
    # 标签详细分析
    all_tags = []
    for _, row in high_score_df.iterrows():
        for t in row['诊断标签'].split(" | "):
            all_tags.append({'tag': t, 'next_day': row['次日%'], 'today_after': row['当天后续%']})
    tag_analysis = pd.DataFrame(all_tags).groupby('tag').mean()
    
    advice = []
    
    # --- 1. 均线贴合度诊断 ---
    # 如果选出来的票当天收盘普遍回落（后续收益为负）
    if high_score_df['当天后续%'].mean() < -0.5:
        advice.append("🚩 **参数微调**：高分股选后多回落。建议调低侧边栏【均线贴合阈值%】，增强对“紧贴均线”个股的过滤，避免追高。")
    
    # --- 2. 上影线参数诊断 ---
    if '基因安全' in tag_analysis.index:
        tag_perf = tag_analysis.loc['基因安全']
        if tag_perf['today_after'] < -0.3 or tag_perf['next_day'] < 0:
            advice.append("🚩 **参数微调**：带有“基因安全”的股效果不佳。建议将【昨日上影限制%】调低（如设为2.0%），过滤上压力较大的票。")
    
    # --- 3. 倍量门槛诊断 ---
    if '倍量' in tag_analysis.index:
        tag_perf = tag_analysis.loc['倍量']
        if tag_perf['next_day'] < -0.5:
            advice.append("🚩 **参数微调**：倍量品种次日多低开。建议调高侧边栏【倍量门槛】至1.5以上，只做动能极其强劲的标的。")
    
    # --- 4. 极致贴合标签诊断 ---
    if '极致贴合' in tag_analysis.index:
        if tag_analysis.loc['极致贴合', 'today_after'] < 0:
            advice.append("🚩 **参数微调**：极致贴合个股表现疲软。可能是分时震荡太弱，建议结合【起步涨幅%】设置更高的门槛。")

    # 如果所有指标都很好
    if win_rate > 60 and not advice:
        advice.append("✅ **闭环通过**：当前逻辑表现优异。当前参数能有效捕捉“当天稳健+次日高开”的品种。")
    elif not advice:
        advice.append("💡 **建议**：样本表现平淡，建议尝试微调【流通市值区间】或【扫描深度】。")

    return {
        'win_rate': round(win_rate, 1),
        'avg_next': round(high_score_df['次日%'].mean(), 2),
        'avg_after': round(high_score_df['当天后续%'].mean(), 2),
        'advice': advice,
        'tag_rank': tag_analysis
    }, "✅ 闭环诊断已生成"

# ==========================================
# 3. 绘图与执行 (保持不变)
# ==========================================
def plot_advanced_charts(raw_data, sel_time, sel_date):
    fig = make_subplots(rows=1, cols=3, column_widths=[0.35, 0.3, 0.35],
                        subplot_titles=("分析日分时 (T)", "次日分时 (T+1)", "日K趋势 (标注选股日)"))
    df_t = raw_data['df_today']
    fig.add_trace(go.Scatter(x=df_t['datetime'], y=df_t['close'], name='当日', line=dict(color='red', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_t['datetime'], y=df_t['vwap'], name='均线', line=dict(color='orange', width=1, dash='dot')), row=1, col=1)
    t_dt = datetime.datetime.combine(df_t['datetime'].dt.date.iloc[0], sel_time)
    fig.add_vline(x=t_dt, line_dash="dash", line_color="rgba(0,0,0,0.5)", row=1, col=1)
    df_n = raw_data['df_next']
    if not df_n.empty:
        fig.add_trace(go.Scatter(x=df_n['datetime'], y=df_n['close'], name='次日', line=dict(color='blue', width=2)), row=1, col=2)
    df_k = raw_data['df_k']
    fig.add_trace(go.Candlestick(
        x=df_k['datetime'], open=df_k['open'], high=df_k['high'], low=df_k['low'], close=df_k['close'],
        increasing_line_color='red', decreasing_line_color='green',
        increasing_fillcolor='red', decreasing_fillcolor='green', name='日K'
    ), row=1, col=3)
    fig.add_vline(x=sel_date, line_dash="solid", line_color="rgba(255,0,0,0.15)", line_width=20, row=1, col=3)
    fig.update_layout(height=400, showlegend=False, template="plotly_white", margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

def execute_strategy(engine, target_date, target_time, scan_limit, sticky_val, min_inc, max_inc, mv_min, mv_max, vol_ratio, shadow_limit):
    try: spot_df = ak.stock_zh_a_spot_em()
    except: return None
    pool = spot_df[(spot_df['代码'].str.startswith(('60', '00'))) & (~spot_df['名称'].str.contains("ST")) & 
                   (spot_df['流通市值'].between(mv_min*1e8, mv_max*1e8))].copy()
    if not engine.ensure_connect(): return None
    results = []
    check_pool = pool.sort_values('成交额', ascending=False).head(scan_limit)
    prog = st.progress(0, text="执行诊断扫描...")
    for i, (idx, row) in enumerate(check_pool.iterrows()):
        prog.progress((i+1)/len(check_pool), text=f"分析: {row['名称']}")
        try:
            data = engine.get_market_data(1 if row['代码'].startswith('6') else 0, row['代码'], target_date, target_time)
            if data and min_inc <= data['inc'] <= max_inc:
                s, t = calculate_v23_score(data, sticky_val, vol_ratio, shadow_limit)
                results.append({
                    "代码": row['代码'], "名称": row['名称'], "总星级": s, 
                    "分析涨跌%": data['inc'], "当日收盘%": data['close_inc'],
                    "次日%": data['next_day_inc'], "价格": round(data['price'], 2), 
                    "诊断标签": " | ".join(t), "raw_data": data
                })
        except: continue
    return pd.DataFrame(results)

# ==========================================
# 4. 界面
# ==========================================
def main():
    st.set_page_config(page_title="V23 Pro 闭环修正版", layout="wide")
    engine = DeepAnalysisEngine()
    if 'scan_df' not in st.session_state: st.session_state.scan_df = None

    with st.sidebar:
        st.header("⚙️ 时间设定")
        mode = st.radio("模式", ["历史复盘", "实盘实时"])
        if mode == "历史复盘":
            sel_date = st.date_input("日期", datetime.date.today() - datetime.timedelta(days=2))
            sel_time = st.time_input("时刻", datetime.time(10, 30))
        else:
            sel_date, now = datetime.date.today(), datetime.datetime.now().time()
            sel_time = now if datetime.time(9,30) < now < datetime.time(15,0) else datetime.time(15,0)
        
        st.divider()
        st.header("🎯 核心参数 (诊断后调优)")
        mv_range = st.slider("流通市值(亿)", 20, 2000, (50, 800))
        vol_ratio = st.number_input("倍量门槛(倍)", 1.0, 5.0, 1.3, 0.1)
        shadow_limit = st.number_input("昨日上影限制(%)", 0.5, 10.0, 3.5, 0.5)
        sticky_val = st.number_input("均线贴合阈值%", 0.1, 1.0, 0.4, 0.1)
        
        st.divider()
        st.header("🚧 涨幅过滤")
        min_inc = st.number_input("分析时涨幅下限%", -10.0, 10.0, 1.0)
        max_inc = st.number_input("分析时涨幅上限%", -10.0, 10.0, 8.5)
        scan_limit = st.number_input("扫描深度", 50, 400, 150)
        run_btn = st.button("🚀 开始量化回溯", use_container_width=True)

    st.title("🏹 沪深主板量化穿透 & 参数闭环自修正系统")

    if run_btn:
        df_res = execute_strategy(engine, sel_date, sel_time, scan_limit, sticky_val, min_inc, max_inc, mv_range[0], mv_range[1], vol_ratio, shadow_limit)
        st.session_state.scan_df = df_res
        engine.api.close()

    if st.session_state.scan_df is not None:
        df = st.session_state.scan_df.sort_values('总星级', ascending=False)
        st.markdown("### 🛠️ 逻辑闭环诊断 (当天选后赚钱 + 次日赚钱)")
        diag, status = advanced_loop_correction(df)
        if diag:
            c1, c2, c3, c4 = st.columns([1,1,1,2])
            c1.metric("双红胜率", f"{diag['win_rate']}%")
            c2.metric("当日后续均益", f"{diag['avg_after']}%")
            c3.metric("次日平均收益", f"{diag['avg_next']}%")
            with c4:
                for adv in diag['advice']: st.info(adv)
        else: st.warning(status)

        fig_compare = go.Figure(data=[
            go.Bar(name='分析时', x=df['名称'].head(15), y=df['分析涨跌%'].head(15), marker_color='red'),
            go.Bar(name='收盘', x=df['名称'].head(15), y=df['当日收盘%'].head(15), marker_color='orange'),
            go.Bar(name='次日', x=df['名称'].head(15), y=df['次日%'].head(15), marker_color='blue')
        ])
        fig_compare.update_layout(title="收益时空对比 (红=分析时, 橙=收盘, 蓝=次日)", barmode='group', height=350)
        st.plotly_chart(fig_compare, use_container_width=True)

        selected_stock = st.selectbox("🎯 穿透分析个股：", ["--- 请选择 ---"] + df['名称'].tolist())
        if selected_stock != "--- 请选择 ---":
            row_data = df[df['名称'] == selected_stock].iloc[0]['raw_data']
            plot_advanced_charts(row_data, sel_time, sel_date)

        t1, t2, t3 = st.tabs(["🔥 极品区 (8星+)", "🔍 关注区 (5-7星)", "📋 全量明细"])
        with t1: st.dataframe(df[df['总星级']>=8].drop(columns=['raw_data']), use_container_width=True)
        with t2: st.dataframe(df[(df['总星级']>=5)&(df['总星级']<8)].drop(columns=['raw_data']), use_container_width=True)
        with t3: st.dataframe(df.drop(columns=['raw_data']), use_container_width=True)

if __name__ == "__main__":
    main()
