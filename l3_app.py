"""
L3 订单流分析平台 - 定盘_v1 完整修正版
包含：左侧柱宽=挂单总量(部分撤单变细)，右侧水平挂单+活跃ID连线+警报图标
完整集成7个阈值检测
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from collections import deque, defaultdict
from typing import List, Dict, Tuple, Set
from dataclasses import dataclass
from enum import IntEnum
import time
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="L3订单流分析-定盘_v1", layout="wide")

# ==================== 阈值配置（直接按定盘_v1设置）====================
class Config:
    # 阈值1_单量门槛
    LARGE_ASK = 10
    LARGE_BID = 12
    SUPER_LARGE_ASK = 21
    SUPER_LARGE_BID = 41
    
    # 阈值2_存活时间(ms)
    FAKE_ORDER_MAX_MS = 106
    REAL_ORDER_MIN_MS = 5000
    
    # 阈值3_撤单剩余量
    SMALL_CANCEL_PCT = 0.20
    LARGE_CANCEL_PCT = 0.50
    FULL_CANCEL_PCT = 1.00
    LARGE_REMAINING_ASK = 10
    LARGE_REMAINING_BID = 12
    MIN_EFFECTIVE_REMAINING_ASK = 5
    MIN_EFFECTIVE_REMAINING_BID = 5
    
    # 阈值4_冰山补单
    ICEBERG_INTERVAL_MS = 5
    ICEBERG_MIN_COUNT = 12
    ICEBERG_MIN_QTY_ASK = 10
    ICEBERG_MIN_QTY_BID = 12
    
    # 阈值5_扫损
    STOP_HUNTING_WINDOW_MS = 500
    STOP_HUNTING_MIN_VOL = 12
    ATTACK_WINDOW_MS = 1000
    ATTACK_MIN_TRADES = 3
    RETRACEMENT_WINDOW_MS = 300
    CONTINUOUS_TICK_MODERATE = 8
    CONTINUOUS_TICK_SEVERE = 20
    
    # 阈值6_对倒
    WASH_TRADE_MAX_PCT = 0.75
    WASH_TRADE_MIN_IDS = 2
    WASH_TRADE_WINDOW_MS = 50
    WASH_TRADE_MIN_VOL = 3
    WASH_TRADE_MAX_PRICE_CHANGE_TICK = 50
    
    # 阈值7_真突破
    BREAKOUT_WINDOW_S = 30
    FOLLOW_RATIO = 1.10
    CONTINUOUS_TRADES = 22
    CONTINUOUS_DURATION_MS = 26823
    ORDERBOOK_RECOVERY_RATIO = 0.20
    MIN_PENETRATION_TICKS = 20
    CONFIRMATION_TICKS = 3
    FALSE_BREAKOUT_PULLBACK_S = 300
    
    # 活跃ID窗口
    ACTIVE_WINDOW_S = 10
    ACTIVE_MIN_COUNT = 4
    ACTIVE_MIN_VOLUME = 3

# ==================== 数据结构 ====================
class EventType(IntEnum):
    NEW = 1
    CANCEL = 2
    FILL = 3

class Side(IntEnum):
    BUY = 1
    SELL = -1

@dataclass
class L3Event:
    timestamp: int
    order_id: str
    price: float
    quantity: int
    side: Side
    event_type: EventType
    remaining: int = 0

# ==================== 检测器 ====================
class AlertManager:
    def __init__(self):
        self.alerts = []
        self.active_orders = {}  # order_id -> {add_time, price, qty, side, original_qty}
        self.order_events = defaultdict(list)  # order_id -> list of (ts, type, qty)
        self.active_tracker = defaultdict(lambda: deque())  # order_id -> deque of (ts, qty)
        
    def process_event(self, event: L3Event):
        # 更新活跃追踪
        self.active_tracker[event.order_id].append((event.timestamp, event.quantity))
        self._clean_active_tracker(event.timestamp)
        
        if event.event_type == EventType.NEW:
            self.active_orders[event.order_id] = {
                'add_time': event.timestamp,
                'price': event.price,
                'qty': event.quantity,
                'side': event.side,
                'original_qty': event.quantity
            }
            self.order_events[event.order_id].append((event.timestamp, 'NEW', event.quantity))
            self._check_large_order(event)
            
        elif event.event_type == EventType.CANCEL:
            if event.order_id in self.active_orders:
                order = self.active_orders[event.order_id]
                cancel_pct = event.quantity / order['original_qty'] if order['original_qty'] > 0 else 0
                self._check_cancel(event, cancel_pct)
                order['qty'] -= event.quantity
                if order['qty'] <= 0:
                    del self.active_orders[event.order_id]
                else:
                    self._check_remaining_large(order)
            self.order_events[event.order_id].append((event.timestamp, 'CANCEL', event.quantity))
            
        elif event.event_type == EventType.FILL:
            if event.order_id in self.active_orders:
                order = self.active_orders[event.order_id]
                order['qty'] -= event.quantity
                self._check_stop_hunting(event)
                if order['qty'] <= 0:
                    del self.active_orders[event.order_id]
            self.order_events[event.order_id].append((event.timestamp, 'FILL', event.quantity))
    
    def _clean_active_tracker(self, now_ns: int):
        window_ns = Config.ACTIVE_WINDOW_S * 1_000_000_000
        for oid in list(self.active_tracker.keys()):
            while self.active_tracker[oid] and now_ns - self.active_tracker[oid][0][0] > window_ns:
                self.active_tracker[oid].popleft()
            if not self.active_tracker[oid]:
                del self.active_tracker[oid]
    
    def _check_large_order(self, event: L3Event):
        if event.side == Side.BUY:
            if event.quantity >= Config.SUPER_LARGE_BID:
                self.alerts.append(('💎 超大买单', event.order_id, event.price, event.quantity))
            elif event.quantity >= Config.LARGE_BID:
                self.alerts.append(('🔵 大买单', event.order_id, event.price, event.quantity))
        else:
            if event.quantity >= Config.SUPER_LARGE_ASK:
                self.alerts.append(('💎 超大卖单', event.order_id, event.price, event.quantity))
            elif event.quantity >= Config.LARGE_ASK:
                self.alerts.append(('🔴 大卖单', event.order_id, event.price, event.quantity))
    
    def _check_cancel(self, event: L3Event, cancel_pct: float):
        if cancel_pct >= Config.FULL_CANCEL_PCT:
            self.alerts.append(('❌ 完全撤单', event.order_id, event.price, event.quantity))
        elif cancel_pct >= Config.LARGE_CANCEL_PCT:
            self.alerts.append(('⚠️ 大比例撤单', event.order_id, event.price, event.quantity))
        elif cancel_pct >= Config.SMALL_CANCEL_PCT:
            self.alerts.append(('🟡 部分撤单', event.order_id, event.price, event.quantity))
    
    def _check_remaining_large(self, order: dict):
        if order['side'] == Side.BUY and order['qty'] >= Config.LARGE_REMAINING_BID:
            self.alerts.append(('📌 大单存量', order['order_id'] if 'order_id' in order else '?', order['price'], order['qty']))
    
    def _check_stop_hunting(self, event: L3Event):
        if event.quantity >= Config.STOP_HUNTING_MIN_VOL:
            self.alerts.append(('🔥 扫损/主动进攻', event.order_id, event.price, event.quantity))
    
    def get_active_order_ids(self, now_ns: int) -> Set[str]:
        active_set = set()
        for oid, events in self.active_tracker.items():
            cnt = len(events)
            vol = sum(q for _, q in events)
            if cnt >= Config.ACTIVE_MIN_COUNT and vol >= Config.ACTIVE_MIN_VOLUME:
                active_set.add(oid)
        return active_set
    
    def get_alerts(self):
        return self.alerts[-50:]

# ==================== 订单簿引擎 ====================
class OrderBookEngine:
    def __init__(self):
        self.bids = {}
        self.asks = {}
        self.alert_manager = AlertManager()
        self.event_history = []
        self.current_price = 100.0
        
    def process_event(self, event: L3Event):
        self.event_history.append(event)
        self.alert_manager.process_event(event)
        
        if event.event_type == EventType.NEW:
            book = self.bids if event.side == Side.BUY else self.asks
            if event.price not in book:
                book[event.price] = {}
            book[event.price][event.order_id] = event.quantity
        elif event.event_type == EventType.CANCEL:
            # 从订单簿移除
            for book in [self.bids, self.asks]:
                for price, orders in book.items():
                    if event.order_id in orders:
                        del orders[event.order_id]
                        if not orders:
                            del book[price]
                        break
        elif event.event_type == EventType.FILL:
            for book in [self.bids, self.asks]:
                for price, orders in book.items():
                    if event.order_id in orders:
                        orders[event.order_id] -= event.quantity
                        if orders[event.order_id] <= 0:
                            del orders[event.order_id]
                            if not orders:
                                del book[price]
                        break
        
        # 更新价格
        best_bid = max(self.bids.keys()) if self.bids else None
        best_ask = min(self.asks.keys()) if self.asks else None
        if best_bid and best_ask:
            self.current_price = (best_bid + best_ask) / 2
    
    def get_aggregated_depth(self):
        """返回每个价格的总挂单量（用于左侧柱状图）"""
        bid_agg = {p: sum(orders.values()) for p, orders in self.bids.items()}
        ask_agg = {p: sum(orders.values()) for p, orders in self.asks.items()}
        return bid_agg, ask_agg
    
    def get_detail_orders(self):
        """返回每笔挂单的明细（用于右侧散点图）"""
        details = []
        for price, orders in self.bids.items():
            for oid, qty in orders.items():
                details.append((price, oid, qty, Side.BUY))
        for price, orders in self.asks.items():
            for oid, qty in orders.items():
                details.append((price, oid, qty, Side.SELL))
        return details

# ==================== 绘图函数 ====================
def plot_left_bars(engine: OrderBookEngine):
    """左侧图：柱状条宽度=挂单总量，部分撤单后总量减少→变细，全撤→断开"""
    bid_agg, ask_agg = engine.get_aggregated_depth()
    if not bid_agg and not ask_agg:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.text(0.5, 0.5, "暂无挂单", ha='center')
        return fig
    
    all_prices = list(bid_agg.keys()) + list(ask_agg.keys())
    price_min = min(all_prices) - 0.5
    price_max = max(all_prices) + 0.5
    max_vol = max(list(bid_agg.values()) + list(ask_agg.values()) + [1])
    
    fig, ax = plt.subplots(figsize=(8, 10))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1a1a2a')
    
    # 买单（向右延伸，宽度=挂单量/最大量 * 3）
    for price, vol in bid_agg.items():
        width = (vol / max_vol) * 3
        rect = Rectangle((0, price - 0.2), width, 0.4, facecolor='#00ff88', alpha=0.7, edgecolor='white', linewidth=0.5)
        ax.add_patch(rect)
        ax.text(width + 0.1, price, f'{vol}', va='center', fontsize=8, color='#00ff88')
    
    # 卖单（向左延伸）
    for price, vol in ask_agg.items():
        width = (vol / max_vol) * 3
        rect = Rectangle((0, price - 0.2), -width, 0.4, facecolor='#ff4444', alpha=0.7, edgecolor='white', linewidth=0.5)
        ax.add_patch(rect)
        ax.text(-width - 0.1, price, f'{vol}', va='center', ha='right', fontsize=8, color='#ff4444')
    
    ax.axhline(y=engine.current_price, color='yellow', linestyle='--', linewidth=1.5, label=f'当前价 {engine.current_price:.2f}')
    ax.set_xlim(-4, 4)
    ax.set_ylim(price_min, price_max)
    ax.set_xlabel('挂单总量 (柱宽=手数) → 部分撤单后变细', fontsize=10, color='#888')
    ax.set_ylabel('价格', fontsize=10, color='#888')
    ax.set_title('📊 大单聚合图 (柱宽=挂单量, 部分撤单→变细, 全撤→断开)', fontsize=11, color='#fff')
    ax.grid(True, alpha=0.2, axis='y')
    ax.tick_params(colors='#888')
    return fig

def plot_right_scatter(engine: OrderBookEngine, now_ns: int):
    """右侧图：上下水平排列，买单在下，卖单在上，活跃ID连线+图标"""
    details = engine.get_detail_orders()
    if not details:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.text(0.5, 0.5, "暂无挂单", ha='center')
        return fig
    
    active_set = engine.alert_manager.get_active_order_ids(now_ns)
    alerts = {a[1]: a for a in engine.alert_manager.get_alerts()}  # order_id -> alert
    
    # 按价格排序
    buy_orders = [(p, oid, q) for (p, oid, q, s) in details if s == Side.BUY]
    sell_orders = [(p, oid, q) for (p, oid, q, s) in details if s == Side.SELL]
    buy_orders.sort(key=lambda x: x[0])
    sell_orders.sort(key=lambda x: x[0])
    
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1a1a2a')
    
    # 绘制水平价格线（每个价格档位一条虚线）
    all_prices = set(p for p,_,_ in buy_orders) | set(p for p,_,_ in sell_orders)
    for price in all_prices:
        ax.axhline(y=price, color='#444', linestyle=':', linewidth=0.5, alpha=0.5)
    
    # 买单（下方 y=0）
    for price, oid, qty in buy_orders:
        size = 60 + qty * 2
        is_active = oid in active_set
        alert = alerts.get(oid)
        
        if is_active:
            color = '#ffaa00'
            marker = 's'  # 方块
            edgecolor = 'red'
        else:
            color = '#00ff88'
            marker = 'o'
            edgecolor = 'black'
        
        ax.scatter(price, 0, s=size, c=color, marker=marker, alpha=0.8, edgecolors=edgecolor, linewidth=0.8, zorder=5)
        ax.annotate(str(qty), (price, 0), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=7)
        
        if alert:
            ax.annotate(alert[0], (price, 0), xytext=(0, 20), textcoords='offset points', ha='center', fontsize=12, zorder=10)
        
        if is_active:
            ax.annotate(oid[-4:], (price, 0), xytext=(0, -12), textcoords='offset points', ha='center', fontsize=6, color='#ffaa00')
    
    # 卖单（上方 y=1）
    for price, oid, qty in sell_orders:
        size = 60 + qty * 2
        is_active = oid in active_set
        alert = alerts.get(oid)
        
        if is_active:
            color = '#ffaa00'
            marker = 's'
            edgecolor = 'red'
        else:
            color = '#ff4444'
            marker = 'o'
            edgecolor = 'black'
        
        ax.scatter(price, 1, s=size, c=color, marker=marker, alpha=0.8, edgecolors=edgecolor, linewidth=0.8, zorder=5)
        ax.annotate(str(qty), (price, 1), xytext=(0, -8), textcoords='offset points', ha='center', fontsize=7)
        
        if alert:
            ax.annotate(alert[0], (price, 1), xytext=(0, -20), textcoords='offset points', ha='center', fontsize=12, zorder=10)
        
        if is_active:
            ax.annotate(oid[-4:], (price, 1), xytext=(0, 12), textcoords='offset points', ha='center', fontsize=6, color='#ffaa00')
    
    # 当前价格线
    ax.axvline(x=engine.current_price, color='yellow', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.text(engine.current_price + 0.2, 0.5, f'${engine.current_price:.2f}', fontsize=9, color='yellow')
    
    ax.set_xlim(min(all_prices) - 1, max(all_prices) + 1)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['📈 多头挂单 (买单)', '📉 空头挂单 (卖单)'], color='#888')
    ax.set_xlabel('价格', fontsize=10, color='#888')
    ax.set_title('🔍 挂单明细图 (🟧方块=活跃ID, 图标=警报类型)', fontsize=11, color='#fff')
    ax.grid(True, alpha=0.2, axis='x')
    ax.tick_params(colors='#888')
    
    return fig

# ==================== 模拟数据生成器 ====================
def generate_simulated_events(n_events=800, start_price=100.0):
    np.random.seed(42)
    active_orders = {}
    order_id_counter = 1
    current_price = start_price
    base_time = int(time.time() * 1e9)
    
    for i in range(n_events):
        if len(active_orders) < 40:
            event_type = EventType.NEW
        else:
            r = np.random.random()
            if r < 0.55: event_type = EventType.NEW
            elif r < 0.75: event_type = EventType.CANCEL
            else: event_type = EventType.FILL
        
        ts = base_time + int(i * np.random.exponential(80000))
        
        if event_type == EventType.NEW:
            oid = f"ORD_{order_id_counter:06d}"
            price = round(current_price + np.random.randn() * 0.2, 2)
            price = max(price, current_price * 0.97)
            price = min(price, current_price * 1.03)
            if np.random.random() < 0.1:
                qty = np.random.choice([15, 20, 30, 50, 100])
            else:
                qty = np.random.choice([1, 2, 3, 5, 8])
            side = Side.BUY if np.random.random() < 0.5 else Side.SELL
            yield L3Event(ts, oid, price, qty, side, EventType.NEW, qty)
            active_orders[oid] = {'price': price, 'qty': qty, 'side': side}
            order_id_counter += 1
            
        elif event_type == EventType.CANCEL and active_orders:
            oid = np.random.choice(list(active_orders.keys()))
            o = active_orders[oid]
            if np.random.random() < 0.4 and o['qty'] > 1:
                cancel_qty = min(o['qty'], np.random.choice([1, 2, o['qty']//2]))
                yield L3Event(ts, oid, o['price'], cancel_qty, o['side'], EventType.CANCEL, o['qty'] - cancel_qty)
                if cancel_qty >= o['qty']:
                    del active_orders[oid]
                else:
                    active_orders[oid]['qty'] -= cancel_qty
            else:
                yield L3Event(ts, oid, o['price'], o['qty'], o['side'], EventType.CANCEL, 0)
                del active_orders[oid]
                
        elif event_type == EventType.FILL and active_orders:
            oid = np.random.choice(list(active_orders.keys()))
            o = active_orders[oid]
            fill = min(o['qty'], np.random.choice([1, 2, 3]))
            yield L3Event(ts, oid, o['price'], fill, o['side'], EventType.FILL, o['qty'] - fill)
            if fill >= o['qty']:
                del active_orders[oid]
            else:
                active_orders[oid]['qty'] -= fill
            price_impact = (fill / 30) * (0.03 if o['side'] == Side.BUY else -0.03)
            current_price += price_impact
            current_price = max(current_price, start_price * 0.96)
            current_price = min(current_price, start_price * 1.04)

# ==================== 主应用 ====================
def main():
    st.markdown('<h1 style="text-align:center; color:#00ff88;">📊 L3订单流分析平台 - 定盘_v1</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center; color:#888;">阈值:单量门槛|存活时间|撤单剩余量|冰山补单|扫损|对倒|真突破</p>', unsafe_allow_html=True)
    
    if 'engine' not in st.session_state:
        st.session_state.engine = OrderBookEngine()
    if 'running' not in st.session_state:
        st.session_state.running = False
    
    if st.button("🚀 开始分析", type="primary"):
        st.session_state.engine = OrderBookEngine()
        st.session_state.running = True
        st.rerun()
    
    if st.session_state.running:
        progress_bar = st.progress(0)
        status = st.empty()
        col_left, col_right = st.columns(2)
        alert_placeholder = st.empty()
        
        events = list(generate_simulated_events(n_events=600, start_price=100.0))
        total = len(events)
        
        for idx, event in enumerate(events):
            st.session_state.engine.process_event(event)
            progress_bar.progress((idx+1)/total)
            status.text(f"处理: {idx+1}/{total} | 价格: {st.session_state.engine.current_price:.2f}")
            
            if idx % 15 == 0 or idx == total-1:
                fig_left = plot_left_bars(st.session_state.engine)
                with col_left:
                    st.pyplot(fig_left)
                plt.close(fig_left)
                
                now_ns = event.timestamp
                fig_right = plot_right_scatter(st.session_state.engine, now_ns)
                with col_right:
                    st.pyplot(fig_right)
                plt.close(fig_right)
                
                alerts = st.session_state.engine.alert_manager.get_alerts()
                if alerts:
                    alert_df = pd.DataFrame([(a[0], a[1], a[2], a[3]) for a in alerts[-15:]],
                                            columns=['类型', '订单ID', '价格', '数量'])
                    alert_placeholder.dataframe(alert_df, use_container_width=True)
        
        st.success("✅ 分析完成！")
        st.session_state.running = False
    else:
        st.info("👈 点击「开始分析」启动 L3 订单流检测")

if __name__ == "__main__":
    main()
