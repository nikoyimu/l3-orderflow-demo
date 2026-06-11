"""
L3 订单流分析平台 - 定盘_v1 完整版
基于阈值：单量门槛、存活时间、撤单剩余量、冰山补单、扫损、对倒、真突破
可视化：左侧持续时间柱状图，右侧上下水平挂单图，阈值警报图标
运行：streamlit run l3_final.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, Circle
from collections import deque, defaultdict
from typing import List, Dict, Optional, Tuple, Set, Any
from dataclasses import dataclass, field
from enum import IntEnum
import time
import math
import warnings
warnings.filterwarnings('ignore')

# ==================== 页面配置 ====================
st.set_page_config(page_title="L3 订单流分析平台 - 定盘_v1", page_icon="📊", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: bold; background: linear-gradient(90deg, #00ff88, #00aaff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-align: center; }
    .sub-header { text-align: center; color: #888; margin-bottom: 1rem; }
    .threshold-card { background: #1e1e2e; border-radius: 8px; padding: 0.8rem; margin: 0.5rem 0; border-left: 3px solid #00ff88; }
    .alert-icon { font-size: 1.2rem; margin-right: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# ==================== 数据结构 ====================
class EventType(IntEnum):
    NEW = 1
    CANCEL = 2
    FILL = 3

class Side(IntEnum):
    BUY = 1   # 买单（多头）
    SELL = -1 # 卖单（空头）

@dataclass
class L3Event:
    timestamp: int          # 纳秒
    order_id: str
    price: float
    quantity: int
    side: Side
    event_type: EventType
    remaining: int = 0

# ==================== 阈值配置（定盘_v1）====================
THRESHOLDS = {
    # 阈值1_单量门槛
    "large_ask": 10,      # Ask_P95
    "large_bid": 12,      # Bid_P95
    "super_large_ask": 21, # Ask_P99
    "super_large_bid": 41, # Bid_P99
    
    # 阈值2_存活时间 (毫秒)
    "fake_order_max_ms": 106,
    "real_order_min_ms": 5000,
    
    # 阈值3_撤单剩余量
    "small_cancel_pct": 0.20,
    "large_cancel_pct": 0.50,
    "full_cancel_pct": 1.00,
    "large_remaining_ask": 10,
    "large_remaining_bid": 12,
    "min_effective_remaining_ask": 5,
    "min_effective_remaining_bid": 5,
    
    # 阈值4_冰山补单
    "iceberg_interval_ms": 5,
    "iceberg_min_count": 12,
    "iceberg_min_qty_ask": 10,
    "iceberg_min_qty_bid": 12,
    
    # 阈值5_扫损
    "stop_hunting_window_ms": 500,
    "stop_hunting_min_vol": 12,
    "attack_window_ms": 1000,
    "attack_min_trades": 3,
    "retracement_window_ms": 300,
    "continuous_tick_moderate": 8,
    "continuous_tick_severe": 20,
    
    # 阈值6_对倒
    "wash_trade_max_pct": 0.75,
    "wash_trade_min_ids": 2,
    "wash_trade_window_ms": 50,
    "wash_trade_min_vol": 3,
    "wash_trade_max_price_change_tick": 50,
    
    # 阈值7_真突破
    "breakout_window_s": 30,
    "follow_ratio": 1.10,
    "continuous_trades": 22,
    "continuous_duration_ms": 26823,
    "orderbook_recovery_ratio": 0.20,
    "min_penetration_ticks": 20,
    "confirmation_ticks": 3,
    "false_breakout_pullback_s": 300,
}

# ==================== 检测器 ====================
class OrderTracker:
    """追踪每个订单的状态"""
    def __init__(self):
        self.orders: Dict[str, dict] = {}  # order_id -> {add_time, price, qty, side, alerts}
        self.active_alerts: List[dict] = []  # 当前活跃的警报
    
    def on_add(self, order_id: str, ts: int, qty: int, price: float, side: Side):
        self.orders[order_id] = {
            'add_time': ts,
            'price': price,
            'qty': qty,
            'side': side,
            'original_qty': qty,
            'alerts': []
        }
        # 大单检测
        if side == Side.BUY and qty >= THRESHOLDS["large_bid"]:
            self.active_alerts.append({
                'type': 'large_bid', 'order_id': order_id, 'price': price, 'qty': qty,
                'ts': ts, 'icon': '🔵', 'msg': f'大买单 {qty}手'
            })
        if side == Side.SELL and qty >= THRESHOLDS["large_ask"]:
            self.active_alerts.append({
                'type': 'large_ask', 'order_id': order_id, 'price': price, 'qty': qty,
                'ts': ts, 'icon': '🔴', 'msg': f'大卖单 {qty}手'
            })
        # 超大单检测
        if side == Side.BUY and qty >= THRESHOLDS["super_large_bid"]:
            self.active_alerts.append({
                'type': 'super_large_bid', 'order_id': order_id, 'price': price, 'qty': qty,
                'ts': ts, 'icon': '💎', 'msg': f'超大买单 {qty}手'
            })
        if side == Side.SELL and qty >= THRESHOLDS["super_large_ask"]:
            self.active_alerts.append({
                'type': 'super_large_ask', 'order_id': order_id, 'price': price, 'qty': qty,
                'ts': ts, 'icon': '💎', 'msg': f'超大卖单 {qty}手'
            })
    
    def on_cancel(self, order_id: str, ts: int, cancel_qty: int):
        if order_id not in self.orders:
            return
        order = self.orders[order_id]
        original = order['original_qty']
        remaining_before = order['qty']
        cancel_pct = cancel_qty / original if original > 0 else 0
        
        # 撤单剩余量判断
        if cancel_pct >= THRESHOLDS["full_cancel_pct"]:
            self.active_alerts.append({
                'type': 'full_cancel', 'order_id': order_id, 'price': order['price'],
                'ts': ts, 'icon': '❌', 'msg': f'完全撤单 {cancel_qty}/{original}手'
            })
        elif cancel_pct >= THRESHOLDS["large_cancel_pct"]:
            self.active_alerts.append({
                'type': 'large_cancel', 'order_id': order_id, 'price': order['price'],
                'ts': ts, 'icon': '⚠️', 'msg': f'大比例撤单 {cancel_qty}/{original}手'
            })
        elif cancel_pct >= THRESHOLDS["small_cancel_pct"]:
            self.active_alerts.append({
                'type': 'small_cancel', 'order_id': order_id, 'price': order['price'],
                'ts': ts, 'icon': '🟡', 'msg': f'部分撤单 {cancel_qty}/{original}手'
            })
        
        # 更新剩余量
        order['qty'] -= cancel_qty
        if order['qty'] <= 0:
            del self.orders[order_id]
    
    def on_fill(self, order_id: str, ts: int, fill_qty: int):
        if order_id not in self.orders:
            return
        order = self.orders[order_id]
        order['qty'] -= fill_qty
        # 扫损检测
        if fill_qty >= THRESHOLDS["stop_hunting_min_vol"]:
            self.active_alerts.append({
                'type': 'stop_hunting', 'order_id': order_id, 'price': order['price'],
                'ts': ts, 'icon': '🔥', 'msg': f'扫损 {fill_qty}手'
            })
        if order['qty'] <= 0:
            del self.orders[order_id]
    
    def get_order_duration_ms(self, order_id: str, current_ts: int) -> float:
        if order_id not in self.orders:
            return 0
        return (current_ts - self.orders[order_id]['add_time']) / 1_000_000
    
    def get_alerts(self) -> List[dict]:
        return self.active_alerts[-50:]

class IcebergDetector:
    """冰山订单检测"""
    def __init__(self):
        self.price_tracker = defaultdict(lambda: deque())  # (price, side) -> timestamps
    
    def on_add(self, price: float, side: Side, ts: int):
        key = (price, side)
        self.price_tracker[key].append(ts)
        interval_ns = THRESHOLDS["iceberg_interval_ms"] * 1_000_000
        min_count = THRESHOLDS["iceberg_min_count"]
        while len(self.price_tracker[key]) > min_count * 2:
            self.price_tracker[key].popleft()
    
    def is_iceberg(self, price: float, side: Side, ts: int) -> Tuple[bool, int]:
        key = (price, side)
        timestamps = list(self.price_tracker[key])
        if len(timestamps) < THRESHOLDS["iceberg_min_count"]:
            return False, 0
        # 检查间隔
        for i in range(1, len(timestamps)):
            interval = (timestamps[i] - timestamps[i-1]) / 1_000_000
            if interval > THRESHOLDS["iceberg_interval_ms"] * 1.5:
                return False, 0
        return True, len(timestamps)

class BreakoutDetector:
    """真突破/假突破识别"""
    def __init__(self):
        self.price_history = deque()
        self.volume_history = deque()
    
    def add(self, ts: int, price: float, volume: int):
        self.price_history.append((ts, price))
        self.volume_history.append((ts, volume))
        window_ns = THRESHOLDS["breakout_window_s"] * 1_000_000_000
        while self.price_history and ts - self.price_history[0][0] > window_ns:
            self.price_history.popleft()
        while self.volume_history and ts - self.volume_history[0][0] > window_ns:
            self.volume_history.popleft()
    
    def check(self, current_price: float, ts: int) -> Tuple[bool, str, str]:
        if len(self.price_history) < 10:
            return False, "数据不足", ""
        start_price = self.price_history[0][1]
        change_pct = (current_price - start_price) / start_price
        # 计算跟单量比
        past_vol = sum(v for _, v in list(self.volume_history)[:-5]) if len(self.volume_history) > 5 else 1
        recent_vol = sum(v for _, v in list(self.volume_history)[-5:]) if len(self.volume_history) >= 5 else 0
        vol_ratio = recent_vol / past_vol if past_vol > 0 else 0
        
        if change_pct > 0.003:
            if vol_ratio >= THRESHOLDS["follow_ratio"]:
                return True, "真突破", f"+{change_pct*100:.2f}%, 量比{vol_ratio:.2f}"
            else:
                return False, "假突破(无量)", f"+{change_pct*100:.2f}%, 量比{vol_ratio:.2f}"
        return False, "无突破", ""

# ==================== 订单簿引擎 ====================
class OrderBookEngine:
    def __init__(self):
        self.bids: Dict[float, Dict[str, int]] = {}
        self.asks: Dict[float, Dict[str, int]] = {}
        self.order_tracker = OrderTracker()
        self.iceberg_detector = IcebergDetector()
        self.breakout_detector = BreakoutDetector()
        self.event_history: List[L3Event] = []
        self.current_price = 100.0
        self.alerts: List[dict] = []
        
    def process_event(self, event: L3Event):
        self.event_history.append(event)
        
        if event.event_type == EventType.NEW:
            self._add_order(event)
            self.iceberg_detector.on_add(event.price, event.side, event.timestamp)
        elif event.event_type == EventType.CANCEL:
            self._remove_order(event)
        elif event.event_type == EventType.FILL:
            self._fill_order(event)
        
        # 更新价格
        best_bid = max(self.bids.keys()) if self.bids else None
        best_ask = min(self.asks.keys()) if self.asks else None
        if best_bid and best_ask:
            self.current_price = (best_bid + best_ask) / 2
        elif best_bid:
            self.current_price = best_bid
        elif best_ask:
            self.current_price = best_ask
        
        self.breakout_detector.add(event.timestamp, self.current_price, event.quantity)
        self.alerts = self.order_tracker.get_alerts()
    
    def _add_order(self, event: L3Event):
        book = self.bids if event.side == Side.BUY else self.asks
        if event.price not in book:
            book[event.price] = {}
        book[event.price][event.order_id] = event.quantity
        self.order_tracker.on_add(event.order_id, event.timestamp, event.quantity, event.price, event.side)
    
    def _remove_order(self, event: L3Event):
        if event.order_id not in self.order_tracker.orders:
            return
        order_info = self.order_tracker.orders[event.order_id]
        book = self.bids if order_info['side'] == Side.BUY else self.asks
        price = order_info['price']
        if price in book and event.order_id in book[price]:
            del book[price][event.order_id]
            if not book[price]:
                del book[price]
        self.order_tracker.on_cancel(event.order_id, event.timestamp, event.quantity)
    
    def _fill_order(self, event: L3Event):
        if event.order_id not in self.order_tracker.orders:
            return
        order_info = self.order_tracker.orders[event.order_id]
        book = self.bids if order_info['side'] == Side.BUY else self.asks
        price = order_info['price']
        if price in book and event.order_id in book[price]:
            book[price][event.order_id] -= event.quantity
            self.order_tracker.on_fill(event.order_id, event.timestamp, event.quantity)
            if book[price][event.order_id] <= 0:
                del book[price][event.order_id]
                if not book[price]:
                    del book[price]
    
    def get_orders_with_duration(self, current_ts: int) -> List[dict]:
        """获取所有挂单及其持续时间"""
        orders_info = []
        for oid, info in self.order_tracker.orders.items():
            if info['qty'] > 0:
                duration_ms = (current_ts - info['add_time']) / 1_000_000
                orders_info.append({
                    'order_id': oid,
                    'price': info['price'],
                    'qty': info['qty'],
                    'side': info['side'],
                    'duration_ms': duration_ms,
                    'original_qty': info['original_qty']
                })
        return orders_info

# ==================== 绘图函数 ====================
def plot_duration_bars(engine: OrderBookEngine, current_ts: int):
    """
    左图：柱状条长度 = 挂单持续时间（毫秒）
    越长表示挂得越久，越可能是真单
    """
    orders = engine.get_orders_with_duration(current_ts)
    if not orders:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.text(0.5, 0.5, "暂无挂单", ha='center', va='center')
        return fig
    
    # 按价格分组，计算每个价格的总持续时间和平均持续时间
    price_duration = defaultdict(lambda: {'total_ms': 0, 'count': 0, 'side': None})
    for o in orders:
        price_duration[o['price']]['total_ms'] += o['duration_ms']
        price_duration[o['price']]['count'] += 1
        price_duration[o['price']]['side'] = o['side']
    
    fig, ax = plt.subplots(figsize=(8, 10))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1a1a2a')
    
    max_duration = max([d['total_ms'] for d in price_duration.values()]) if price_duration else 1
    
    for price, data in price_duration.items():
        duration = data['total_ms']
        side = data['side']
        # 归一化长度 (最大200像素)
        length = (duration / max_duration) * 150 if max_duration > 0 else 0
        color = '#00ff88' if side == Side.BUY else '#ff4444'
        
        if side == Side.BUY:
            # 买单：向右延伸
            ax.plot([0, length], [price, price], color=color, linewidth=8, solid_capstyle='round')
            ax.text(length + 2, price, f'{duration:.0f}ms', va='center', fontsize=8, color=color)
        else:
            # 卖单：向左延伸
            ax.plot([0, -length], [price, price], color=color, linewidth=8, solid_capstyle='round')
            ax.text(-length - 2, price, f'{duration:.0f}ms', va='center', ha='right', fontsize=8, color=color)
    
    # 当前价格线
    ax.axhline(y=engine.current_price, color='yellow', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.text(max_duration/100, engine.current_price + 0.2, f'当前价 {engine.current_price:.2f}', fontsize=9, color='yellow')
    
    ax.set_xlim(-200, 200)
    ax.set_xlabel('挂单持续时间 (ms) → 买单向右 | 卖单向左', fontsize=10, color='#888')
    ax.set_ylabel('价格', fontsize=10, color='#888')
    ax.set_title('📊 挂单持续时间柱状图 (越长=挂越久, 越可能是真单)', fontsize=11, color='#fff')
    ax.grid(True, alpha=0.2, axis='y')
    ax.tick_params(colors='#888')
    
    return fig

def plot_order_scatter(engine: OrderBookEngine, current_ts: int):
    """
    右图：上下水平排列，买单在下，卖单在上
    每个圆点代表一笔挂单，大小=手数
    达到阈值的订单显示警报图标
    """
    orders = engine.get_orders_with_duration(current_ts)
    if not orders:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.text(0.5, 0.5, "暂无挂单", ha='center', va='center')
        return fig
    
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1a1a2a')
    
    # 买单（下方 y=0），卖单（上方 y=1）
    buy_orders = [o for o in orders if o['side'] == Side.BUY]
    sell_orders = [o for o in orders if o['side'] == Side.SELL]
    
    # 获取警报
    alerts = engine.alerts
    alert_by_order = {a['order_id']: a for a in alerts if a.get('order_id')}
    
    # 绘制买单（下方）
    for i, o in enumerate(buy_orders):
        # 圆点大小 = 手数
        size = 80 + o['qty'] * 3
        # 检查是否有警报
        is_alert = o['order_id'] in alert_by_order
        alert = alert_by_order.get(o['order_id'])
        
        if is_alert:
            color = '#ffaa00'  # 警报订单用橙色
            marker = 's'  # 方块表示需要关注
            edgecolor = 'red'
            linewidth = 1.5
        else:
            color = '#00ff88'
            marker = 'o'
            edgecolor = 'black'
            linewidth = 0.5
        
        ax.scatter(o['price'], 0, s=size, c=color, marker=marker, alpha=0.8, 
                   edgecolors=edgecolor, linewidth=linewidth, zorder=5)
        
        # 显示手数
        ax.annotate(str(o['qty']), (o['price'], 0), xytext=(0, 5), 
                   textcoords='offset points', ha='center', fontsize=7, color=color)
        
        # 显示警报图标
        if is_alert and alert:
            ax.annotate(alert['icon'], (o['price'], 0), xytext=(0, 20),
                       textcoords='offset points', ha='center', fontsize=14, zorder=10)
    
    # 绘制卖单（上方）
    for i, o in enumerate(sell_orders):
        size = 80 + o['qty'] * 3
        is_alert = o['order_id'] in alert_by_order
        alert = alert_by_order.get(o['order_id'])
        
        if is_alert:
            color = '#ffaa00'
            marker = 's'
            edgecolor = 'red'
            linewidth = 1.5
        else:
            color = '#ff4444'
            marker = 'o'
            edgecolor = 'black'
            linewidth = 0.5
        
        ax.scatter(o['price'], 1, s=size, c=color, marker=marker, alpha=0.8,
                   edgecolors=edgecolor, linewidth=linewidth, zorder=5)
        ax.annotate(str(o['qty']), (o['price'], 1), xytext=(0, -12),
                   textcoords='offset points', ha='center', fontsize=7, color=color)
        
        if is_alert and alert:
            ax.annotate(alert['icon'], (o['price'], 1), xytext=(0, -25),
                       textcoords='offset points', ha='center', fontsize=14, zorder=10)
    
    # 当前价格线
    ax.axvline(x=engine.current_price, color='yellow', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.text(engine.current_price + 0.2, 0.5, f'${engine.current_price:.2f}', fontsize=9, color='yellow')
    
    ax.set_xlim(min([o['price'] for o in orders]) - 1, max([o['price'] for o in orders]) + 1)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['📈 多头挂单 (买单)', '📉 空头挂单 (卖单)'], color='#888')
    ax.set_xlabel('价格', fontsize=10, color='#888')
    ax.set_title('🔍 挂单明细图 (圆点大小=手数, 🟠方块=达到阈值的订单, 图标=警报类型)', fontsize=11, color='#fff')
    ax.grid(True, alpha=0.2, axis='x')
    ax.tick_params(colors='#888')
    
    return fig

def plot_alerts_timeline(engine: OrderBookEngine):
    """警报时间线"""
    alerts = engine.alerts[-30:]
    if not alerts:
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.text(0.5, 0.5, "暂无警报", ha='center')
        return fig
    
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1a1a2a')
    
    y_pos = range(len(alerts))
    colors = []
    labels = []
    
    for i, a in enumerate(alerts):
        if '大单' in a['msg']:
            colors.append('#00ff88')
        elif '撤单' in a['msg']:
            colors.append('#ffaa00')
        elif '扫损' in a['msg']:
            colors.append('#ff4444')
        else:
            colors.append('#8888ff')
        labels.append(f"{a['icon']} {a['msg'][:20]}")
    
    ax.barh(y_pos, [1]*len(alerts), color=colors, alpha=0.7, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('警报触发', fontsize=10)
    ax.set_title('⚠️ 最近警报事件 (达到阈值触发)', fontsize=11, color='#fff')
    ax.set_xlim(0, 1)
    ax.tick_params(colors='#888')
    ax.grid(True, alpha=0.2, axis='x')
    
    return fig

# ==================== 模拟数据生成器 ====================
class SimulatedDataGenerator:
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
    
    def generate(self, n_events: int = 1000, start_price: float = 100.0):
        active_orders = {}
        order_id_counter = 1
        current_price = start_price
        base_time = int(time.time() * 1e9)
        
        for i in range(n_events):
            if len(active_orders) < 40:
                event_type = EventType.NEW
            else:
                r = np.random.random()
                if r < 0.55:
                    event_type = EventType.NEW
                elif r < 0.75:
                    event_type = EventType.CANCEL
                else:
                    event_type = EventType.FILL
            
            ts = base_time + int(i * np.random.exponential(80000))
            
            if event_type == EventType.NEW:
                oid = f"ORD_{order_id_counter:06d}"
                price = round(current_price + np.random.randn() * 0.2, 2)
                price = max(price, current_price * 0.97)
                price = min(price, current_price * 1.03)
                # 手数分布
                if np.random.random() < 0.08:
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
    st.markdown('<div class="main-header">📊 L3 订单流分析平台 - 定盘_v1</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">基于阈值：单量门槛 | 存活时间 | 撤单剩余量 | 冰山补单 | 扫损 | 对倒 | 真突破</div>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("## ⚙️ 阈值配置 (定盘_v1)")
        
        with st.expander("📊 阈值1_单量门槛", expanded=True):
            col1, col2 = st.columns(2)
            col1.number_input("大单门槛_买", 1, 100, THRESHOLDS["large_bid"], key="large_bid")
            col2.number_input("大单门槛_卖", 1, 100, THRESHOLDS["large_ask"], key="large_ask")
            col1.number_input("超大单门槛_买", 1, 200, THRESHOLDS["super_large_bid"], key="super_bid")
            col2.number_input("超大单门槛_卖", 1, 200, THRESHOLDS["super_large_ask"], key="super_ask")
        
        with st.expander("⏱️ 阈值2_存活时间"):
            st.slider("假单上限(ms)", 50, 500, THRESHOLDS["fake_order_max_ms"], key="fake_ms")
            st.slider("真单下限(ms)", 1000, 10000, THRESHOLDS["real_order_min_ms"], key="real_ms")
        
        with st.expander("📉 阈值3_撤单剩余量"):
            st.slider("小撤阈值(%)", 0, 50, int(THRESHOLDS["small_cancel_pct"]*100), key="small_pct")
            st.slider("大撤阈值(%)", 50, 100, int(THRESHOLDS["large_cancel_pct"]*100), key="large_pct")
        
        start_btn = st.button("🚀 开始分析", type="primary", use_container_width=True)
    
    # 同步阈值
    THRESHOLDS["large_bid"] = st.session_state.get("large_bid", 12)
    THRESHOLDS["large_ask"] = st.session_state.get("large_ask", 10)
    THRESHOLDS["super_large_bid"] = st.session_state.get("super_bid", 41)
    THRESHOLDS["super_large_ask"] = st.session_state.get("super_ask", 21)
    THRESHOLDS["fake_order_max_ms"] = st.session_state.get("fake_ms", 106)
    THRESHOLDS["real_order_min_ms"] = st.session_state.get("real_ms", 5000)
    THRESHOLDS["small_cancel_pct"] = st.session_state.get("small_pct", 20) / 100
    THRESHOLDS["large_cancel_pct"] = st.session_state.get("large_pct", 50) / 100
    
    if 'engine' not in st.session_state:
        st.session_state.engine = OrderBookEngine()
    if 'running' not in st.session_state:
        st.session_state.running = False
    
    if start_btn:
        st.session_state.engine = OrderBookEngine()
        st.session_state.running = True
    
    if st.session_state.running:
        progress_bar = st.progress(0)
        status = st.empty()
        
        col_left, col_right = st.columns(2)
        alert_placeholder = st.empty()
        
        generator = SimulatedDataGenerator()
        events = list(generator.generate(n_events=800, start_price=100.0))
        total = len(events)
        
        for idx, event in enumerate(events):
            st.session_state.engine.process_event(event)
            progress_bar.progress((idx+1)/total)
            status.text(f"处理事件: {idx+1}/{total} | 当前价: {st.session_state.engine.current_price:.2f}")
            
            if idx % 20 == 0 or idx == total-1:
                current_ts = event.timestamp
                
                fig_left = plot_duration_bars(st.session_state.engine, current_ts)
                with col_left:
                    st.pyplot(fig_left)
                plt.close(fig_left)
                
                fig_right = plot_order_scatter(st.session_state.engine, current_ts)
                with col_right:
                    st.pyplot(fig_right)
                plt.close(fig_right)
                
                fig_alerts = plot_alerts_timeline(st.session_state.engine)
                alert_placeholder.pyplot(fig_alerts)
                plt.close(fig_alerts)
        
        # 最终报告
        st.success("✅ 分析完成！")
        
        # 突破信号
        is_true, signal_type, detail = st.session_state.engine.breakout_detector.check(
            st.session_state.engine.current_price, 
            st.session_state.engine.event_history[-1].timestamp if st.session_state.engine.event_history else 0
        )
        st.metric("📈 突破信号", signal_type, delta=detail if is_true else None)
        
        # 冰山订单检测
        st.markdown("### 🧊 冰山订单检测")
        st.info(f"阈值: 间隔≤{THRESHOLDS['iceberg_interval_ms']}ms, 次数≥{THRESHOLDS['iceberg_min_count']}次")
        
        # 警报汇总
        alerts = st.session_state.engine.alerts
        if alerts:
            st.markdown("### ⚠️ 警报汇总 (达到阈值触发)")
            alert_df = pd.DataFrame([(a['icon'], a['order_id'], a['price'], a['msg']) for a in alerts[-20:]],
                                    columns=['类型', '订单ID', '价格', '消息'])
            st.dataframe(alert_df, use_container_width=True)
        
        st.session_state.running = False
    else:
        st.info("👈 点击左侧「开始分析」启动 L3 订单流检测")
        
        st.markdown("""
        ### 📖 功能说明 (定盘_v1)
        
        | 视图 | 说明 |
        |------|------|
        | **左侧柱状图** | 柱状条长度 = 挂单持续时间(ms)。越长=挂越久=越可能是真单，买单向右，卖单向左 |
        | **右侧散点图** | 买单(下方)/卖单(上方)水平排列。圆点大小=手数，🟠方块=达到阈值的订单，图标=警报类型 |
        | **警报时间线** | 显示最近触发的警报事件 |
        
        ### 🎯 阈值触发条件
        
        - 🔵/🔴 大单: 买单≥12手，卖单≥10手
        - 💎 超大单: 买单≥41手，卖单≥21手
        - 🟡/⚠️/❌ 撤单: 小撤(≥20%)，大撤(≥50%)，完全撤单(100%)
        - 🔥 扫损: 单笔成交≥12手
        - 🧊 冰山: 同价格连续补单≤5ms，≥12次
        """)

if __name__ == "__main__":
    main()
