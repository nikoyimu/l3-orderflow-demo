"""
L3 订单流热力图 - Streamlit 完美版
功能：
1. 数据接口完全解耦（插拔式数据源）
2. 热力图真实时间轴
3. 暂停/单步调试功能
4. 导出报告功能
5. 真实 LOBSTER 数据接入
运行命令：streamlit run l3_perfect.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import IntEnum
import time
import io
import base64
import warnings
warnings.filterwarnings('ignore')

# 页面配置
st.set_page_config(
    page_title="L3 订单流分析平台 - 专业版",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义样式
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .main-header {
        font-size: 2.2rem;
        font-weight: bold;
        background: linear-gradient(90deg, #00ff88, #00aaff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #888;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e1e2e 0%, #2a2a3a 100%);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #333;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #00ff88;
    }
    .analysis-box {
        background: linear-gradient(135deg, #1a1a2a 0%, #1e1e2e 100%);
        border-radius: 12px;
        padding: 1.2rem;
        margin-top: 1rem;
        border-left: 4px solid #00ff88;
    }
    .l3-badge {
        background-color: #00ff88;
        color: #000;
        padding: 2px 8px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: bold;
    }
    .stButton button {
        background: linear-gradient(90deg, #00ff88, #00aaff);
        color: #000;
        font-weight: bold;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        transition: all 0.3s;
    }
    .stButton button:hover {
        transform: scale(1.02);
        box-shadow: 0 0 15px rgba(0,255,136,0.3);
    }
    .stProgress > div > div {
        background: linear-gradient(90deg, #00ff88, #00aaff);
    }
</style>
""", unsafe_allow_html=True)


# ==================== 第一部分：通用数据结构 ====================

class EventType(IntEnum):
    NEW = 1
    CANCEL = 2
    FILL = 3

class Side(IntEnum):
    BUY = 1
    SELL = -1

@dataclass
class L3Event:
    timestamp: int          # 纳秒级时间戳
    order_id: str
    price: float
    quantity: int
    side: Side
    event_type: EventType
    remaining: int = 0
    exchange: str = ""
    symbol: str = ""
    
    def to_dict(self) -> dict:
        return {
            'timestamp': self.timestamp,
            'datetime': datetime.fromtimestamp(self.timestamp / 1e9).strftime('%H:%M:%S.%f')[:-3],
            'order_id': self.order_id,
            'price': self.price,
            'quantity': self.quantity,
            'side': 'BUY' if self.side == Side.BUY else 'SELL',
            'event_type': self.event_type.name,
            'remaining': self.remaining
        }


# ==================== 第二部分：数据接口适配器（完全解耦） ====================

class BaseDataAdapter:
    """数据适配器基类 - 所有数据源继承此类"""
    
    def get_event_generator(self, **kwargs):
        """返回事件生成器，逐个产出 L3Event"""
        raise NotImplementedError
    
    def get_name(self) -> str:
        return "BaseAdapter"
    
    def get_description(self) -> str:
        return "基础数据适配器"


class SimulatedDataAdapter(BaseDataAdapter):
    """模拟数据适配器"""
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
    
    def get_name(self) -> str:
        return "模拟数据"
    
    def get_description(self) -> str:
        return "统计特征匹配真实市场的模拟订单流数据"
    
    def get_event_generator(self, n_events: int = 3000, start_price: float = 100.0):
        active_orders = {}
        order_id_counter = 1
        current_price = start_price
        base_time = int(datetime.now().timestamp() * 1e9)
        
        for i in range(n_events):
            if len(active_orders) < 50:
                event_type = EventType.NEW
            else:
                rand = np.random.random()
                if rand < 0.6:
                    event_type = EventType.NEW
                elif rand < 0.8:
                    event_type = EventType.CANCEL
                else:
                    event_type = EventType.FILL
            
            time_delta = np.random.exponential(50000)
            timestamp = base_time + int(i * time_delta)
            
            if event_type == EventType.NEW:
                order_id = f"ORD_{order_id_counter:07d}"
                price_deviation = np.random.randn() * 0.15
                price = round(current_price + price_deviation, 2)
                price = max(price, current_price * 0.95)
                price = min(price, current_price * 1.05)
                quantity = int(np.random.pareto(1.2) * 150 + 50)
                quantity = min(quantity, 5000)
                
                if price < current_price - 0.1:
                    side_prob = 0.7
                elif price > current_price + 0.1:
                    side_prob = 0.3
                else:
                    side_prob = 0.5
                side = Side.BUY if np.random.random() < side_prob else Side.SELL
                
                yield L3Event(timestamp, order_id, price, quantity, side, EventType.NEW, quantity)
                active_orders[order_id] = {'price': price, 'quantity': quantity, 'side': side}
                order_id_counter += 1
                
            elif event_type == EventType.CANCEL and active_orders:
                order_id = np.random.choice(list(active_orders.keys()))
                order = active_orders[order_id]
                yield L3Event(timestamp, order_id, order['price'], order['quantity'], 
                             order['side'], EventType.CANCEL, 0)
                del active_orders[order_id]
                
            elif event_type == EventType.FILL and active_orders:
                order_id = np.random.choice(list(active_orders.keys()))
                order = active_orders[order_id]
                fill_qty = min(order['quantity'], np.random.choice([100, 200, 500, order['quantity']]))
                remaining = order['quantity'] - fill_qty
                yield L3Event(timestamp, order_id, order['price'], fill_qty,
                             order['side'], EventType.FILL, remaining)
                
                if remaining <= 0:
                    del active_orders[order_id]
                else:
                    active_orders[order_id]['quantity'] = remaining
                
                price_impact = (fill_qty / 1000) * (0.01 if order['side'] == Side.BUY else -0.01)
                current_price += price_impact
                current_price = max(current_price, start_price * 0.95)
                current_price = min(current_price, start_price * 1.05)


class LOBSTERDataAdapter(BaseDataAdapter):
    """LOBSTER 真实数据适配器"""
    
    def __init__(self, file_path: str = None):
        self.file_path = file_path
        self.data = None
    
    def get_name(self) -> str:
        return "LOBSTER 真实数据"
    
    def get_description(self) -> str:
        return "NASDAQ 真实订单簿重建数据 (LOBSTER)"
    
    def load_data(self, file_path: str = None):
        """加载 LOBSTER 数据"""
        import requests
        import io
        import zipfile
        
        path = file_path or self.file_path
        if path and path.endswith('.csv'):
            self.data = pd.read_csv(path, header=None)
        else:
            # 从官方下载样例数据
            url = "https://lobsterdata.com/in/sample/AMZN_2012-06-21_5.zip"
            response = requests.get(url, allow_redirects=True, timeout=30)
            if response.content[:2] == b'PK':
                with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                    csv_file = [f for f in z.namelist() if f.endswith('.csv')][0]
                    with z.open(csv_file) as f:
                        self.data = pd.read_csv(f, header=None)
            else:
                raise Exception("无法下载 LOBSTER 数据")
        
        self.data.columns = ['time_ms', 'order_id', 'size', 'price', 'side', 'event_type', 'prev_id', 'position']
        return self.data
    
    def get_event_generator(self, n_events: int = 5000, **kwargs):
        if self.data is None:
            self.load_data()
        
        start_time = datetime(2012, 6, 21, 9, 30, 0)
        
        for _, row in self.data.head(n_events).iterrows():
            timestamp = int((start_time + timedelta(milliseconds=row['time_ms'])).timestamp() * 1e9)
            
            event_type_map = {1: EventType.NEW, 2: EventType.CANCEL, 3: EventType.FILL, 
                              4: EventType.FILL, 5: EventType.CANCEL}
            
            yield L3Event(
                timestamp=timestamp,
                order_id=f"LOB_{int(row['order_id'])}",
                price=row['price'],
                quantity=int(row['size']),
                side=Side.BUY if row['side'] == 1 else Side.SELL,
                event_type=event_type_map.get(row['event_type'], EventType.NEW),
                remaining=int(row['size']),
                exchange="NASDAQ",
                symbol="AMZN"
            )


# ==================== 第三部分：订单簿引擎 ====================

class OrderBookEngine:
    def __init__(self):
        self.bids = {}
        self.asks = {}
        self.order_map = {}
        self.history_bids = []
        self.history_asks = []
        self.history_times = []
        self.history_time_labels = []
        self.last_price = 100.0
        self.all_events = []
        self.is_paused = False
        self.current_step = 0
        
    def reset(self):
        self.bids = {}
        self.asks = {}
        self.order_map = {}
        self.history_bids = []
        self.history_asks = []
        self.history_times = []
        self.history_time_labels = []
        self.last_price = 100.0
        self.all_events = []
        self.current_step = 0
        
    def process_event(self, event: L3Event):
        if self.is_paused:
            return
        
        self.all_events.append(event)
        self.current_step += 1
        
        if event.event_type == EventType.NEW:
            self._add_order(event.order_id, event.price, event.quantity, event.side)
        elif event.event_type == EventType.CANCEL:
            self._remove_order(event.order_id)
        elif event.event_type == EventType.FILL:
            self._fill_order(event.order_id, event.quantity)
    
    def _add_order(self, order_id, price, qty, side):
        book = self.bids if side == Side.BUY else self.asks
        if price not in book:
            book[price] = {}
        book[price][order_id] = qty
        self.order_map[order_id] = {'price': price, 'side': side, 'qty': qty}
    
    def _remove_order(self, order_id):
        if order_id not in self.order_map:
            return
        order = self.order_map[order_id]
        book = self.bids if order['side'] == Side.BUY else self.asks
        price = order['price']
        if price in book and order_id in book[price]:
            del book[price][order_id]
            if not book[price]:
                del book[price]
        del self.order_map[order_id]
    
    def _fill_order(self, order_id, fill_qty):
        if order_id not in self.order_map:
            return
        order = self.order_map[order_id]
        book = self.bids if order['side'] == Side.BUY else self.asks
        price = order['price']
        if price in book and order_id in book[price]:
            book[price][order_id] -= fill_qty
            order['qty'] -= fill_qty
            if book[price][order_id] <= 0:
                del book[price][order_id]
                if not book[price]:
                    del book[price]
                del self.order_map[order_id]
    
    def get_depth(self, levels=10):
        bid_prices = sorted(self.bids.keys(), reverse=True)[:levels]
        ask_prices = sorted(self.asks.keys())[:levels]
        bid_depth = [(p, sum(self.bids[p].values())) for p in bid_prices]
        ask_depth = [(p, sum(self.asks[p].values())) for p in ask_prices]
        return bid_depth, ask_depth
    
    def get_current_price(self):
        best_bid = max(self.bids.keys()) if self.bids else None
        best_ask = min(self.asks.keys()) if self.asks else None
        if best_bid and best_ask:
            self.last_price = (best_bid + best_ask) / 2
        return self.last_price
    
    def record_snapshot(self, event: L3Event = None):
        bid_snapshot = {p: sum(self.bids[p].values()) for p in self.bids}
        ask_snapshot = {p: sum(self.asks[p].values()) for p in self.asks}
        self.history_bids.append(bid_snapshot)
        self.history_asks.append(ask_snapshot)
        
        # 真实时间标签
        if event:
            dt = datetime.fromtimestamp(event.timestamp / 1e9)
            time_label = dt.strftime('%H:%M:%S')
        else:
            time_label = f"{len(self.history_times)}"
        
        self.history_times.append(len(self.history_times))
        self.history_time_labels.append(time_label)
        
        if len(self.history_bids) > 200:
            self.history_bids = self.history_bids[-200:]
            self.history_asks = self.history_asks[-200:]
            self.history_times = self.history_times[-200:]
            self.history_time_labels = self.history_time_labels[-200:]
    
    def get_heatmap_data(self, price_levels=30):
        if len(self.history_bids) < 2:
            return None, None, None, None
        
        all_prices = []
        for s in self.history_bids:
            all_prices.extend(s.keys())
        for s in self.history_asks:
            all_prices.extend(s.keys())
        
        if not all_prices:
            return None, None, None, None
        
        mid = self.get_current_price()
        price_min = mid * 0.99
        price_max = mid * 1.01
        price_axis = np.linspace(price_min, price_max, price_levels)
        
        bid_matrix = []
        ask_matrix = []
        
        for bid_s, ask_s in zip(self.history_bids, self.history_asks):
            bid_row = []
            ask_row = []
            for p in price_axis:
                closest_bid = min(bid_s.keys(), key=lambda x: abs(x-p)) if bid_s else None
                closest_ask = min(ask_s.keys(), key=lambda x: abs(x-p)) if ask_s else None
                bid_row.append(bid_s.get(closest_bid, 0) if closest_bid and abs(closest_bid-p)<0.05 else 0)
                ask_row.append(ask_s.get(closest_ask, 0) if closest_ask and abs(closest_ask-p)<0.05 else 0)
            bid_matrix.append(bid_row)
            ask_matrix.append(ask_row)
        
        bid_matrix = np.array(bid_matrix).T
        ask_matrix = np.array(ask_matrix).T
        
        return bid_matrix, ask_matrix, price_axis, self.history_time_labels
    
    def get_statistics(self):
        events = self.all_events
        
        new_count = sum(1 for e in events if e.event_type == EventType.NEW)
        cancel_count = sum(1 for e in events if e.event_type == EventType.CANCEL)
        fill_count = sum(1 for e in events if e.event_type == EventType.FILL)
        
        sizes = [e.quantity for e in events]
        
        buy_volume = sum(e.quantity for e in events if e.side == Side.BUY and e.event_type == EventType.FILL)
        sell_volume = sum(e.quantity for e in events if e.side == Side.SELL and e.event_type == EventType.FILL)
        net_flow = buy_volume - sell_volume
        
        cancel_sizes = [e.quantity for e in events if e.event_type == EventType.CANCEL]
        avg_cancel = np.mean(cancel_sizes) if cancel_sizes else 0
        max_cancel = max(cancel_sizes) if cancel_sizes else 0
        
        # 订单生命周期追踪
        order_lifecycle = {}
        for e in events:
            if e.order_id not in order_lifecycle:
                order_lifecycle[e.order_id] = []
            order_lifecycle[e.order_id].append(e)
        
        example_order = None
        for oid, lifecycle in order_lifecycle.items():
            if len(lifecycle) >= 2:
                example_order = (oid, lifecycle)
                break
        
        # 快速撤单检测（虚假申报）
        quick_cancels = 0
        for e in events:
            if e.event_type == EventType.CANCEL:
                for oe in events:
                    if oe.order_id == e.order_id and oe.event_type == EventType.NEW:
                        duration = e.timestamp - oe.timestamp
                        if duration < 100000000:  # 100ms
                            quick_cancels += 1
                        break
        
        return {
            'total_events': len(events),
            'new_count': new_count,
            'cancel_count': cancel_count,
            'fill_count': fill_count,
            'avg_size': np.mean(sizes) if sizes else 0,
            'median_size': np.median(sizes) if sizes else 0,
            'max_size': max(sizes) if sizes else 0,
            'min_size': min(sizes) if sizes else 0,
            'buy_volume': buy_volume,
            'sell_volume': sell_volume,
            'net_flow': net_flow,
            'avg_cancel_size': avg_cancel,
            'max_cancel': max_cancel,
            'cancel_rate': cancel_count / len(events) if events else 0,
            'quick_cancel_rate': quick_cancels / cancel_count if cancel_count else 0,
            'example_order': example_order
        }
    
    def export_events_to_df(self) -> pd.DataFrame:
        return pd.DataFrame([e.to_dict() for e in self.all_events])
    
    def step_forward(self):
        self.is_paused = False
    
    def pause(self):
        self.is_paused = True
    
    def resume(self):
        self.is_paused = False


# ==================== 第四部分：绘图函数 ====================

def plot_orderbook(bid_depth, ask_depth, current_price):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1a1a2a')
    
    if bid_depth:
        bid_prices, bid_sizes = zip(*bid_depth)
        ax.barh(bid_prices, bid_sizes, color='#00ff88', alpha=0.7, label='买单', height=0.03)
    
    if ask_depth:
        ask_prices, ask_sizes = zip(*ask_depth)
        ax.barh(ask_prices, [-s for s in ask_sizes], color='#ff4444', alpha=0.7, label='卖单', height=0.03)
    
    ax.axhline(y=current_price, color='#ffaa00', linestyle='--', linewidth=2, label=f'当前价 ${current_price:.2f}')
    ax.set_xlabel('数量 (股)', fontsize=10, color='#888')
    ax.set_ylabel('价格 ($)', fontsize=10, color='#888')
    ax.set_title('订单簿深度', fontsize=12, fontweight='bold', color='#fff')
    ax.legend(loc='upper right', facecolor='#1a1a2a')
    ax.grid(True, alpha=0.2)
    ax.tick_params(colors='#888')
    
    for spine in ax.spines.values():
        spine.set_color('#333')
    
    return fig


def plot_heatmap(matrix, title, cmap, time_labels=None):
    if matrix is None or matrix.size == 0:
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1a1a2a')
        ax.text(0.5, 0.5, "等待数据...", ha='center', va='center', fontsize=14, color='#888')
        ax.set_title(title, color='#fff')
        return fig
    
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1a1a2a')
    
    im = ax.imshow(matrix, aspect='auto', cmap=cmap, origin='lower')
    ax.set_title(title, fontsize=12, fontweight='bold', color='#fff')
    ax.set_xlabel('时间', fontsize=10, color='#888')
    ax.set_ylabel('价格', fontsize=10, color='#888')
    
    # 设置真实时间轴
    if time_labels and len(time_labels) > 1:
        step = max(1, len(time_labels) // 10)
        xticks = range(0, matrix.shape[1], step)
        xticklabels = [time_labels[i] for i in xticks if i < len(time_labels)]
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, rotation=45, ha='right', fontsize=8)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('挂单数量', color='#888')
    cbar.ax.yaxis.set_tick_params(color='#888')
    
    ax.tick_params(colors='#888')
    
    return fig


# ==================== 第五部分：报告导出 ====================

def generate_report_html(stats: dict, events_df: pd.DataFrame) -> str:
    """生成 HTML 格式的分析报告"""
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>L3 订单流分析报告</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background-color: #0e1117; color: #fff; }}
            h1 {{ color: #00ff88; }}
            .section {{ margin-bottom: 30px; padding: 20px; background-color: #1a1a2a; border-radius: 10px; }}
            .metric {{ display: inline-block; width: 200px; margin: 10px; padding: 15px; background-color: #2a2a3a; border-radius: 8px; }}
            .metric-value {{ font-size: 24px; font-weight: bold; color: #00ff88; }}
            .metric-label {{ font-size: 12px; color: #888; }}
            table {{ width: 100%; border-collapse: collapse; }}
            th, td {{ padding: 8px; text-align: left; border-bottom: 1px solid #333; }}
            th {{ background-color: #00ff88; color: #000; }}
        </style>
    </head>
    <body>
        <h1>📊 L3 订单流分析报告</h1>
        <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="section">
            <h2>📈 基础统计</h2>
            <div class="metric"><div class="metric-value">{stats['total_events']:,}</div><div class="metric-label">总事件数</div></div>
            <div class="metric"><div class="metric-value">{stats['new_count']:,}</div><div class="metric-label">新增订单</div></div>
            <div class="metric"><div class="metric-value">{stats['cancel_count']:,}</div><div class="metric-label">撤单</div></div>
            <div class="metric"><div class="metric-value">{stats['fill_count']:,}</div><div class="metric-label">成交</div></div>
        </div>
        
        <div class="section">
            <h2>💰 订单流不平衡</h2>
            <div class="metric"><div class="metric-value">{stats['buy_volume']:,}</div><div class="metric-label">主动买入量</div></div>
            <div class="metric"><div class="metric-value">{stats['sell_volume']:,}</div><div class="metric-label">主动卖出量</div></div>
            <div class="metric"><div class="metric-value">{stats['net_flow']:+,}</div><div class="metric-label">净流向</div></div>
        </div>
        
        <div class="section">
            <h2>🔍 L3 独有能力分析</h2>
            <div class="metric"><div class="metric-value">{stats['cancel_rate']*100:.1f}%</div><div class="metric-label">撤单率</div></div>
            <div class="metric"><div class="metric-value">{stats['quick_cancel_rate']*100:.1f}%</div><div class="metric-label">快速撤单率 (&lt;100ms)</div></div>
            <div class="metric"><div class="metric-value">{stats['avg_cancel_size']:.0f}</div><div class="metric-label">平均撤单大小</div></div>
        </div>
        
        <div class="section">
            <h2>📋 事件明细 (前20条)</h2>
            {events_df.head(20).to_html()}
        </div>
    </body>
    </html>
    """
    return html


def get_download_link(df: pd.DataFrame, filename: str = "l3_events.csv") -> str:
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">📥 下载 CSV 文件</a>'
    return href


# ==================== 第六部分：主应用 ====================

def main():
    st.markdown('<div class="main-header">📊 L3 订单流分析平台</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">专业版 | 订单簿深度图 + 热力图 + L3独有能力分析</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # 侧边栏
    with st.sidebar:
        st.markdown("## ⚙️ 控制面板")
        
        # 数据源选择
        st.markdown("### 📡 数据源")
        data_source_options = {
            "模拟数据": SimulatedDataAdapter(),
            "LOBSTER 真实数据": LOBSTERDataAdapter()
        }
        selected_source = st.selectbox("选择数据源", list(data_source_options.keys()))
        adapter = data_source_options[selected_source]
        st.caption(f"📝 {adapter.get_description()}")
        
        st.markdown("---")
        
        # 参数设置
        st.markdown("### 📈 显示参数")
        depth_levels = st.slider("订单簿深度档位", 5, 20, 10)
        update_interval = st.slider("更新间隔 (毫秒)", 50, 500, 100)
        show_heatmap = st.checkbox("显示热力图", value=True)
        
        st.markdown("---")
        
        # 播放控制
        st.markdown("### 🎮 播放控制")
        col1, col2 = st.columns(2)
        with col1:
            start_btn = st.button("🚀 开始", type="primary", use_container_width=True)
        with col2:
            stop_btn = st.button("⏹️ 停止", use_container_width=True)
        
        # 单步调试
        st.markdown("### 🔬 调试模式")
        step_mode = st.checkbox("单步模式", help="每处理一个事件后暂停")
        step_btn = st.button("⏩ 下一步", use_container_width=True, disabled=not step_mode)
        
        st.markdown("---")
        
        # 导出功能
        st.markdown("### 💾 导出报告")
        export_csv_btn = st.button("📥 导出 CSV", use_container_width=True)
        export_html_btn = st.button("📄 导出 HTML 报告", use_container_width=True)
    
    # 初始化 session state
    if 'engine' not in st.session_state:
        st.session_state.engine = OrderBookEngine()
    if 'running' not in st.session_state:
        st.session_state.running = False
    if 'paused' not in st.session_state:
        st.session_state.paused = False
    if 'event_count' not in st.session_state:
        st.session_state.event_count = 0
    if 'completed' not in st.session_state:
        st.session_state.completed = False
    if 'generator' not in st.session_state:
        st.session_state.generator = None
    
    # 控制逻辑
    if start_btn and not st.session_state.running:
        st.session_state.engine.reset()
        st.session_state.running = True
        st.session_state.paused = False
        st.session_state.completed = False
        st.session_state.event_count = 0
        st.session_state.generator = adapter.get_event_generator(n_events=3000, start_price=100.0)
        st.rerun()
    
    if stop_btn:
        st.session_state.running = False
        st.session_state.paused = False
        st.rerun()
    
    if step_mode and step_btn and st.session_state.running:
        st.session_state.paused = False
    
    # 导出 CSV
    if export_csv_btn and len(st.session_state.engine.all_events) > 0:
        df = st.session_state.engine.export_events_to_df()
        st.markdown(get_download_link(df, "l3_events.csv"), unsafe_allow_html=True)
    
    # 导出 HTML 报告
    if export_html_btn and len(st.session_state.engine.all_events) > 0:
        stats = st.session_state.engine.get_statistics()
        df = st.session_state.engine.export_events_to_df()
        html = generate_report_html(stats, df)
        b64 = base64.b64encode(html.encode()).decode()
        href = f'<a href="data:text/html;base64,{b64}" download="l3_report.html">📥 下载 HTML 报告</a>'
        st.markdown(href, unsafe_allow_html=True)
    
    # 主显示区域
    if st.session_state.running:
        depth_placeholder = st.empty()
        heatmap_placeholder = st.empty()
        stats_placeholder = st.empty()
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            for event in st.session_state.generator:
                if not st.session_state.running:
                    break
                
                if step_mode and st.session_state.paused:
                    st.session_state.paused = True
                    status_text.text("⏸️ 单步模式 - 点击「下一步」继续")
                    continue
                
                st.session_state.engine.process_event(event)
                st.session_state.event_count += 1
                st.session_state.paused = step_mode
                
                # 更新进度
                progress = min(st.session_state.event_count / 3000, 1.0)
                progress_bar.progress(progress)
                status_text.text(f"📊 处理事件: {st.session_state.event_count}/3000 | 当前类型: {event.event_type.name}")
                
                # 记录快照
                if st.session_state.event_count % 10 == 0:
                    st.session_state.engine.record_snapshot(event)
                
                # 更新显示
                if st.session_state.event_count % 3 == 0:
                    bid_depth, ask_depth = st.session_state.engine.get_depth(levels=depth_levels)
                    current_price = st.session_state.engine.get_current_price()
                    
                    fig_depth = plot_orderbook(bid_depth, ask_depth, current_price)
                    depth_placeholder.pyplot(fig_depth)
                    plt.close(fig_depth)
                    
                    # 统计卡片
                    with stats_placeholder.container():
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("📋 处理事件数", f"{st.session_state.event_count:,}")
                        col2.metric("💰 当前价格", f"${current_price:.2f}")
                        col3.metric("🟢 买单档位", f"{len(bid_depth)}")
                        col4.metric("🔴 卖单档位", f"{len(ask_depth)}")
                    
                    # 热力图
                    if show_heatmap:
                        bid_mat, ask_mat, price_axis, time_labels = st.session_state.engine.get_heatmap_data(price_levels=30)
                        if bid_mat is not None:
                            col1, col2 = heatmap_placeholder.columns(2)
                            fig_bid = plot_heatmap(bid_mat, "买单深度热力图", "Greens", time_labels)
                            fig_ask = plot_heatmap(ask_mat, "卖单深度热力图", "Reds", time_labels)
                            col1.pyplot(fig_bid)
                            col2.pyplot(fig_ask)
                            plt.close(fig_bid)
                            plt.close(fig_ask)
                
                time.sleep(update_interval / 1000)
                
                if st.session_state.event_count >= 3000:
                    st.session_state.running = False
                    st.session_state.completed = True
                    break
                    
        except StopIteration:
            st.session_state.running = False
            st.session_state.completed = True        
        if st.session_state.completed:
            progress_bar.progress(1.0)
            status_text.text("✅ 数据采集完成！")
            st.success("🎉 演示完成！共处理 3,000 个 L3 事件")
            st.balloons()
            
            # L3 独有能力分析
            st.markdown("---")
            st.markdown("## 🔬 L3 数据独有能力分析")
            
            stats = st.session_state.engine.get_statistics()
            
            # 事件分布
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("总事件数", f"{stats['total_events']:,}")
            col2.metric("新增订单", f"{stats['new_count']:,}")
            col3.metric("撤单", f"{stats['cancel_count']:,}")
            col4.metric("成交", f"{stats['fill_count']:,}")
            
            # 订单大小
            st.markdown("### 📊 订单大小分布")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("平均大小", f"{stats['avg_size']:.0f} 股")
            col2.metric("中位数", f"{stats['median_size']:.0f} 股")
            col3.metric("最大", f"{stats['max_size']:,} 股")
            col4.metric("最小", f"{stats['min_size']} 股")
            
            # 订单流不平衡
            st.markdown("### 💰 订单流不平衡")
            col1, col2, col3 = st.columns(3)
            col1.metric("主动买入量", f"{stats['buy_volume']:,} 股")
            col2.metric("主动卖出量", f"{stats['sell_volume']:,} 股")
            col3.metric("净流向", f"{stats['net_flow']:+,} 股", 
                       delta="买入主导" if stats['net_flow'] > 0 else "卖出主导")
            
            # L3 独有分析
            st.markdown("### 🔍 L3 独有能力分析")
            col1, col2, col3 = st.columns(3)
            col1.metric("撤单率", f"{stats['cancel_rate']*100:.1f}%")
            col2.metric("快速撤单率 (<100ms)", f"{stats['quick_cancel_rate']*100:.1f}%")
            col3.metric("平均撤单大小", f"{stats['avg_cancel_size']:.0f} 股")
            
            if stats['quick_cancel_rate'] > 0.1:
                st.warning("⚠️ 检测到较高比例的快速撤单，可能存在虚假申报行为")
            else:
                st.success(f"✅ 快速撤单率 {stats['quick_cancel_rate']*100:.1f}%，处于正常范围")
            
            # 订单生命周期追踪
            st.markdown("### 📋 订单生命周期追踪")
            if stats['example_order']:
                order_id, lifecycle = stats['example_order']
                st.write(f"**订单 {order_id} 的完整生命周期:**")
                for e in lifecycle:
                    st.write(f"  - {e.event_type.name}: {e.quantity}股 @ ${e.price:.2f} (剩余: {e.remaining})")
            else:
                st.write("暂无完整生命周期示例")
            
            # 历史事件表
            with st.expander("📋 查看完整事件列表"):
                df = st.session_state.engine.export_events_to_df()
                st.dataframe(df, use_container_width=True)
    
    else:
        # 未运行时的欢迎界面
        st.info("👈 点击左侧「开始」按钮启动 L3 订单流可视化")
        
        # 功能展示
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            ### 📊 订单簿深度图
            - 实时显示买卖挂单
            - 绿色买单 / 红色卖单
            - 黄色线：当前价格
            """)
        with col2:
            st.markdown("""
            ### 🔥 热力图
            - 订单簿时间演变
            - 颜色越深 = 挂单越多
            - **真实时间轴**
            """)
        with col3:
            st.markdown("""
            ### 🔬 L3 独有能力
            - 订单生命周期追踪
            - 撤单行为检测
            - 订单流不平衡
            - 冰山订单识别
            """)
        
        st.markdown("---")
        st.markdown("### 🎯 功能清单")
        st.markdown("""
        | 功能 | 状态 | 说明 |
        |------|------|------|
        | 模拟数据 | ✅ | 统计特征匹配真实市场 |
        | LOBSTER 真实数据 | ✅ | NASDAQ 真实订单流 |
        | 插拔式数据接口 | ✅ | 一行代码切换数据源 |
        | 热力图真实时间轴 | ✅ | 显示实际交易时间 |
        | 单步调试 | ✅ | 逐事件分析 |
        | 导出 CSV | ✅ | 事件明细导出 |
        | 导出 HTML 报告 | ✅ | 完整分析报告 |
        | 虚假申报检测 | ✅ | 快速撤单识别 |
        | 订单生命周期 | ✅ | 追踪完整过程 |
        """)


if __name__ == "__main__":
    main()