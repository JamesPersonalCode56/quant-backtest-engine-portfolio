# portfolio_bt

## Tổng quan
`portfolio_bt` cung cấp bộ công cụ backtest danh mục dạng vector hóa, tập trung cho các chiến lược crypto futures nhưng có thể áp dụng cho mọi tập dữ liệu giá dạng bảng. Thư viện nhận vào dataframe vị thế (`Position`) và dataframe giá đóng cửa (`Close`), tự căn chỉnh thời gian, tính phí giao dịch dựa trên turnover và xuất ra các metric hiệu suất cũng như biểu đồ phân tích.

- Xử lý được universe lớn nhờ toàn bộ phép toán đều vector hóa trên `pandas`/`numpy`
- Hai chế độ phân bổ vốn `full_equal` và `partial_equal` phục vụ chiến lược equal-weight toàn tập hoặc top-N
- Tính toán phí chuẩn hóa theo turnover để mô phỏng chi phí vào/ra vị thế futures
- Tự động resample lợi nhuận về daily, thống kê thanh khoản giao dịch, drawdown, fitness, margin …
- Cung cấp tập phương thức `plot_*` để trực quan hóa PnL, exposure, đóng góp từng symbol và turnover

## Cấu trúc gói
```
portfolio_bt/
├── __init__.py              # Alias: VectorizeBT → BacktestInformation
├── backtest.py              # BacktestInformation (lõi tính toán + plot)
├── pyproject.toml           # Metadata và dependencies
└── README.md
```

## Thành phần chính
### `backtest.BacktestInformation`
- API chính được export qua `portfolio_bt.VectorizeBT` (cùng alias với single-asset engine)
- Tham số đồng bộ với single-asset engine: `Position`, `Close`, `round_trip_fee` (chia đôi thành `self.fee` one-way), `periods_per_year`; chuỗi phí theo bar là `fee_cost`
- Align vị thế và giá, đảm bảo index thời gian chuẩn `datetime`; vị thế NaN được coi là flat
- Vị thế tại bar t được quyết định ở close của t và ăn lợi nhuận của bar t+1
- Tính weight theo chế độ `strategy_type` (`full_equal` hoặc `partial_equal`)
- Tính gross return, turnover, fee từng symbol, net return và cumulative PnL
- Tổng hợp metric và trade stats ngay khi khởi tạo (dict `metrics_dict` / `get_metrics()`; `metrics()` in báo cáo như single-asset engine); hỗ trợ `print_metrics()` và `print_allocation_summary()`
- Phần lõi (weight, turnover, fee, trade stats) chạy trên numpy; trade stats không dùng vòng lặp theo symbol
- Bộ hàm `plot_*` để vẽ PnL, exposure, bảng metric năm, đóng góp symbol và heatmap turnover

## Metric trả về
`BacktestInformation.metrics_dict` (hoặc `get_metrics()`) cung cấp các khóa chính:
- `total_profit_perc`: Tổng lợi nhuận tính theo % trên toàn khoảng backtest
- `annual_return_perc`: Lợi nhuận thường niên hoá dựa trên 365 ngày
- `sharpe`: Sharpe ratio sử dụng daily return
- `daily_turnover_perc`: Turnover trung bình theo ngày
- `fitness`: Thước đo fitness (Sharpe * sqrt(|return|/turnover)) với ngưỡng turnover tối thiểu 12.5%
- `max_drawdown_perc`: Max drawdown theo %, equity bắt đầu từ 1.0 (tính cả lỗ ngay từ đầu kỳ)
- `calmar`: Calmar ratio
- `hit_rate_perc`: Tỷ lệ ngày có lợi nhuận dương
- `margin_bps`: Net PnL trên tổng turnover (bps trên mỗi đơn vị notional giao dịch)
- `avg_profit_per_win_trade_perc` / `avg_loss_per_loss_trade_perc`: Lợi nhuận/lỗ trung bình mỗi trade (% NAV, đã trừ phí; tổng PnL các trade bằng tổng net PnL)
- `num_trades`: (thuộc tính riêng, không nằm trong dict) số giao dịch được suy ra từ thay đổi vị thế

Ngoài ra class còn lưu trữ `weight_df`, `turnover_by_symbol`, `cum_pnl`, các thước đo exposure trung bình (`avg_long_exposure`, `avg_short_exposure`, …) để tái sử dụng.

## API đồng bộ với single-asset engine
- Dữ liệu: `df` (timeline theo bar: `gain`, `fee_cost`, `total_gain_after_fee`, `equity`...), `df2` (chỉ các bar có giao dịch), `trades` (sổ lệnh theo từng mã: `symbol`, `side`, `entry_time`, `exit_time`, `net_pnl`, `is_open`...). PnL tính theo phân số vốn gốc.
- Metric: `MDD()`, `Ulcer_Index()`, `CDaR()`, `Return()`, `CAGR_MDD_Ratio()`, `Total_Return_Percent[_After_Fee]()`, `Sharpe[_after_fee]()`, `Hitrate[_long/_short/_per_day/_per_week/_per_month]()`, `AvgWinLoss()`, `Kelly_Criterion()`, `Profit_per_trade/day/year()`, `Trading_per_day()`, `Margin[_after_fee]()`, `Count_day_trade()`, `Overnight_holding()`, `Longest_consecutive_losing_days()`, `Number_of_trade()`.
- Báo cáo/plot: `analyze()`, `metrics()`, `plot_dashboard()`, `plot_monthly_returns_heatmap()`; tiện ích `normalize_df`, `resample`.
- Khác biệt do là danh mục: lệnh là một chuỗi cùng chiều của một mã; benchmark là long đều toàn universe; exposure thay cho position size; không có `initial_capital` nên PnL là phân số vốn.

## Phương thức trực quan hoá
- `plot_pnl()`: Đường PnL tích luỹ sau phí
- `plot_exposure()`: Biểu đồ long/short/net exposure theo thời gian
- `plot_yearly_metrics_table()`: Bảng metric theo từng năm (Sharpe, MDD, Turnover, Return, Fitness)
- `plot_symbol_contributions()`: Cột đóng góp % của từng symbol; tự động giới hạn top/bottom khi universe lớn
- `plot_yearly_symbol_contributions()`: Cột đóng góp từng năm, bố trí dạng lưới
- `plot_symbol_turnover_table()`: Heatmap turnover theo symbol/thời gian với tuỳ chọn tần suất và top-N

## Dependencies
Các module lõi chỉ phụ thuộc vào:
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`


## Ví dụ sử dụng nhanh
```python
import numpy as np
import pandas as pd
from portfolio_bt.backtest import BacktestInformation

# Giả lập dữ liệu 3 symbol với bar 15 phút
index = pd.date_range("2024-01-01", periods=96, freq="15T")
symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

# Vị thế chuẩn hoá [-1, 0, 1]
positions = pd.DataFrame(
    np.random.choice([-1, 0, 1], size=(len(index), len(symbols))),
    index=index, columns=symbols
)

# Giá đóng cửa giả lập
prices = pd.DataFrame(
    20000 + np.cumsum(np.random.randn(len(index), len(symbols)), axis=0),
    index=index, columns=symbols
)

bt = BacktestInformation(
    Position=positions,
    Close=prices,
    round_trip_fee=0.001,
    strategy_type="partial_equal",
    allocation_fraction=0.5,
    target_active=2,
)

bt.print_metrics()
bt.plot_pnl()
```

## Lưu ý
- Thư viện không bao gồm tầng lấy dữ liệu. Bạn cần chuẩn bị `Position` và `Close` (vx: truy vấn từ database riêng hoặc file csv).
- Các phương thức plot sử dụng `matplotlib` và `seaborn`; ensure môi trường notebook hoặc backend phù hợp.
- Khi tái sử dụng trong packages khác, có thể import qua `portfolio_bt.VectorizeBT` (trỏ về `backtest.BacktestInformation`).

Framework được tối ưu để cắm vào pipeline backtest nội bộ, nhưng vẫn đủ nhẹ để nhúng vào notebook khám phá chiến lược.
