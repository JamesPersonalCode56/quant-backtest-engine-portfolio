# Portfolio Backtesting Framework

## Mục đích của Framework

Framework này được thiết kế để cung cấp một hệ thống **backtesting portfolio** toàn diện, đặc biệt tối ưu hóa cho **cryptocurrency futures** và các tài sản tương tự. Mục đích chính bao gồm:

- **Backtesting hiệu quả**: Kiểm tra hiệu suất của các chiến lược đầu tư theo thời gian thực tế
- **Mô phỏng phí giao dịch**: Tích hợp tính toán phí giao dịch realistic cho việc rebalancing thường xuyên
- **Quản lý data**: Kết nối và truy vấn dữ liệu market từ remote database thông qua SSH tunnel
- **Phân tích performance**: Cung cấp các metrics và visualization chi tiết cho việc đánh giá chiến lược

## Phân tích Chức năng Chính

### 1. Core Backtesting Engine (`backtest.py`)

**Class chính: `BacktestInformation`**

#### Hai chiến lược phân bổ vốn:

**a) `full_equal` Mode:**
- Phân bổ đều trên **toàn bộ universe** của symbols
- Mỗi symbol active nhận weight = `allocation_fraction / n_symbols`
- Phù hợp cho strategies muốn exposure cố định per symbol
- Ví dụ: Universe 100 symbols, allocation_fraction=1.0 → mỗi symbol 1%

**b) `partial_equal` Mode:**
- Phân bổ đều chỉ trên **các symbols active** (positions ≠ 0)
- Weight per active symbol = `allocation_fraction / num_active`
- Có thể set `target_active` để warning nếu số lượng active khác expected
- Ideal cho top-N strategies (VD: top-10 long/short)

#### Tính năng backtesting:
- **Fee Calculation**: Áp dụng fee rate đồng nhất (default 0.05%) lên turnover
- **Performance Metrics**: Total profit, annual return, Sharpe ratio, turnover, fitness, max drawdown, Calmar ratio, hit rate, margin
- **Exposure Analysis**: Average long, short, net và total exposure
- **Visualization**: Cumulative PnL, yearly metrics table, symbol contributions

### 2. Data Management System (`data/querylib.py`)

#### Chức năng truy vấn dữ liệu:
- **OHLCV Data**: Query dữ liệu giá theo thời gian, interval, symbols
- **Funding Rate**: Truy vấn funding rate cho futures contracts
- **Symbol Management**: List và filter available symbols theo exchange/contract type
- **Multi-threading**: Hỗ trợ parallel queries cho performance tốt hơn
- **Time Range Support**: Query theo khoảng thời gian linh hoạt

#### Supported exchanges và contract types:
- Exchanges: Binance và các exchanges khác
- Contract types: `spot`, `usdm` (USD-M futures), `coinm` (Coin-M futures)
- Intervals: 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M

### 3. SSH Tunnel Database Connection (`data/tunnel.py`)

#### Tính năng kết nối:
- **Secure Connection**: Kết nối database remote qua SSH tunnel
- **Connection Pooling**: Quản lý pool connections hiệu quả
- **Multi-database Support**: Hỗ trợ cả historical và live database
- **Auto Cleanup**: Tự động cleanup resources khi thoát
- **Thread-safe**: An toàn cho multi-threading environment

#### Database configuration:
- **Historical DB**: Port 5432, chứa dữ liệu lịch sử
- **Live DB**: Port 65432, chứa dữ liệu real-time

### 4. Configuration Management (`data/config.py`)

- **Centralized Config**: Quản lý tất cả config ở một nơi
- **Environment Override**: Support environment variables override
- **Docker Support**: Specific config cho Docker deployment
- **Validation**: Validate config trước khi sử dụng

## Cách Sử dụng

### 1. Cài đặt Dependencies

```bash
pip install -r requirements.txt
```

### 2. Cấu hình Database Connection

Chỉnh sửa `data/config.py`:

```python
SSH_CONFIG = {
    'host': 'your-ssh-server.com',
    'username': 'your-username',
    'key_path': '~/.ssh/id_ed25519',
    'password': None,
}

DATABASE_CONFIG = {
    'historical': {
        'remote_port': 5432,
        'db_name': 'quant',
        'db_user': 'postgres',
        'db_password': 'your-password',
        'max_conn': 16
    }
}
```

### 3. Basic Usage - Import Framework

```python
# Import main components
from backtest import BacktestInformation
from data.querylib import *
import pandas as pd
```

### 4. Query Data

```python
# Query OHLCV data
df_ohlcv = query_ohlcv_time(
    symbol='BTCUSDT',
    exchange='binance',
    contract_type='usdm',
    interval='1h',
    start_time='2024-01-01T00:00:00',
    end_time='2024-01-31T23:59:59'
)

# Query multiple symbols
symbols = ['BTCUSDT', 'ETHUSDT', 'ADAUSDT']
data_dict = query_ohlcv_multiple_symbols(
    symbols=symbols,
    exchange='binance',
    contract_type='usdm',
    interval='1d',
    start_time='2024-01-01T00:00:00',
    end_time='2024-12-31T23:59:59'
)

# Create close price DataFrame
close_prices = {}
for symbol, df in data_dict.items():
    close_prices[symbol] = df.set_index('datetime')['close']
daily_close = pd.DataFrame(close_prices)
```

### 5. Create Positions Signal

```python
# Example: Simple momentum strategy
def create_momentum_positions(close_df, lookback=14, top_n=5):
    returns = close_df.pct_change(lookback)
    positions = pd.DataFrame(0, index=close_df.index, columns=close_df.columns)
    
    for date in returns.index[lookback:]:
        # Long top performers, short bottom performers
        daily_returns = returns.loc[date].dropna()
        if len(daily_returns) >= top_n * 2:
            top_long = daily_returns.nlargest(top_n).index
            top_short = daily_returns.nsmallest(top_n).index
            
            positions.loc[date, top_long] = 1
            positions.loc[date, top_short] = -1
    
    return positions

# Generate positions
positions = create_momentum_positions(daily_close, lookback=14, top_n=5)
```

### 6. Run Backtesting

#### Partial Equal Mode (Top-N Strategy):

```python
# Run backtest với partial_equal mode
backtest = BacktestInformation(
    df_pos=positions,
    df_close=daily_close,
    fee_rate=0.0005,  # 0.05% fee
    strategy_type='partial_equal',
    allocation_fraction=1.0,  # 100% capital allocation
    target_active=10  # Expect 10 active positions (5 long + 5 short)
)

# Print results
backtest.print_allocation_summary()
backtest.print_metrics()

# Visualizations
backtest.plot_pnl(figsize=(14, 7))
backtest.plot_exposure(figsize=(14, 10))
backtest.plot_yearly_metrics_table()
backtest.plot_symbol_contributions(max_symbols=15)
```

#### Full Equal Mode:

```python
# Full equal allocation across universe
backtest_full = BacktestInformation(
    df_pos=positions,
    df_close=daily_close,
    fee_rate=0.0005,
    strategy_type='full_equal',
    allocation_fraction=0.5  # 50% capital allocation
)

# Compare results
print("=== Full Equal Results ===")
backtest_full.print_metrics()
```

### 7. Advanced Features

#### Portfolio Analysis:

```python
# Access detailed metrics
metrics = backtest.metrics
print(f"Annual Return: {metrics['annual_return_perc']:.2f}%")
print(f"Sharpe Ratio: {metrics['sharpe']:.2f}")
print(f"Max Drawdown: {metrics['max_drawdown_perc']:.2f}%")
print(f"Daily Turnover: {metrics['daily_turnover_perc']:.2f}%")

# Get exposure details
print(f"Avg Long Exposure: {backtest.avg_long_exposure*100:.1f}%")
print(f"Avg Short Exposure: {backtest.avg_short_exposure*100:.1f}%")
print(f"Avg Net Exposure: {backtest.avg_net_exposure*100:.1f}%")
```

#### Export Results:

```python
# Export positions for further analysis
positions.to_csv('strategy_positions.csv')

# Export cumulative PnL
backtest.cum_pnl.to_csv('strategy_cumulative_pnl.csv')

# Export weight allocations
backtest.weight_df.to_csv('strategy_weights.csv')
```

### 8. Real-time Data Integration

```python
# Query latest data for live trading
latest_prices = query_live_ohlcv(
    symbol='BTCUSDT',
    contract_type='usdm',
    interval='1h',
    limit=100
)

# Query latest funding rates
funding_rates = query_lastest_funding(
    symbol='BTCUSDT',
    exchange='binance',
    contract_type='usdm'
)
```

### 9. Multi-Asset Universe Setup

```python
# Get all available symbols for an exchange
available_symbols = list_available_symbols('binance', 'usdm')
print(f"Available USDM futures: {len(available_symbols)}")

# Filter by criteria (example: volume, market cap)
liquid_symbols = available_symbols.head(50)['symbol'].tolist()

# Query data for entire universe
universe_data = query_ohlcv_multiple_symbols(
    symbols=liquid_symbols,
    exchange='binance',
    contract_type='usdm',
    interval='1d',
    start_time='2024-01-01T00:00:00',
    end_time='2024-12-31T23:59:59',
    num_threads=8  # Parallel processing
)
```

## Performance Tips

1. **Multi-threading**: Sử dụng `num_threads` parameter cho queries lớn
2. **Data Caching**: Cache dữ liệu đã query để tránh truy vấn lại
3. **Memory Management**: Đối với universe lớn, xem xét chunking data
4. **Connection Pooling**: Framework tự động quản lý connection pools

## Troubleshooting

### Common Issues:

1. **SSH Connection Failed**: Kiểm tra SSH key path và permissions
2. **Database Timeout**: Tăng connection timeout hoặc giảm concurrent queries  
3. **Memory Issues**: Giảm số symbols hoặc time range trong một query
4. **Data Missing**: Verify symbol names và contract types

### Debugging:

```python
# Test SSH connection
from data.tunnel import test_connection
test_connection()

# Test data integration
from data.querylib import test_ssh_integration  
test_ssh_integration()
```

## Structure Summary

```
portfolio_framework/
├── backtest.py              # Core backtesting engine
├── data/
│   ├── __init__.py         # Package initialization
│   ├── config.py           # Configuration management  
│   ├── tunnel.py           # SSH tunnel database manager
│   └── querylib.py         # Data querying functions
├── requirements.txt         # Dependencies
└── README.md               # This documentation
```

Framework này cung cấp một solution complete cho việc research, backtest và analyze các portfolio strategies, đặc biệt tối ưu cho cryptocurrency markets với khả năng scale và performance cao.