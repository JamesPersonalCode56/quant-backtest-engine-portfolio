from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import seaborn as sns
from matplotlib.ticker import MaxNLocator

MIN_TURNOVER_FOR_FITNESS = 0.125
BASIS_POINTS_MULTIPLIER = 10000


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize and format date/time columns without mutating the input DataFrame."""
    out = df.copy()
    out['Datetime'] = pd.to_datetime(out['Date'])
    out = out.sort_values(by='Datetime').reset_index(drop=True)
    out['Date'] = out['Datetime'].dt.strftime("%Y-%m-%d")
    out['time'] = out['Datetime'].dt.strftime('%H:%M:%S')
    return out


def resample(df: pd.DataFrame, sample_duration: int, type_data: str) -> pd.DataFrame:
    """Resample OHLCV data by a given duration and frequency unit without mutating input."""
    out = df.copy()
    out['Date'] = pd.to_datetime(out['Date'])
    ohlc_dict = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}
    return (
        out.resample(f'{sample_duration}{type_data}', on='Date', label='left')
        .apply(ohlc_dict)
        .dropna()
        .reset_index()
    )


def _cum_pnl(daily_ret, compounding):
    """Cumulative PnL as equity - 1; compounded equity is floored at zero (ruin)."""
    if compounding:
        return np.maximum(1.0 + daily_ret, 0.0).cumprod() - 1.0
    return daily_ret.cumsum()


def _max_drawdown(cum_pnl):
    """Max drawdown as a positive fraction; equity starts at 1.0 before the first PnL."""
    equity = np.concatenate(([1.0], 1.0 + np.asarray(cum_pnl, dtype=float)))
    peak = np.maximum.accumulate(equity)
    return float((1.0 - equity / peak).max())


class BacktestInformation:
    def __init__(self, Position, Close, round_trip_fee=0.001, strategy_type='full_equal',
                 allocation_fraction=1.0, target_active=None,
                 warn_threshold=True, compounding=False, periods_per_year=365):
        """
        Vectorized portfolio backtest. Position/Close are DataFrames (time x symbol).
        round_trip_fee is split in half into the one-way fee `self.fee` (default 0.1% -> 0.05%).
        Fee is charged on turnover, including weight drift, as in real futures rebalancing.
        Position at bar t is decided at the close of t and earns the return of bar t+1.
        compounding=False: fixed capital, PnL adds up. True: daily returns compound (CAGR),
        but position sizes stay a fixed fraction of the initial capital.
        """
        if strategy_type not in ('full_equal', 'partial_equal'):
            raise ValueError("strategy_type must be 'full_equal' or 'partial_equal'")

        self.fee = float(round_trip_fee) / 2.0
        self.periods_per_year = int(periods_per_year)
        self.strategy_type = strategy_type
        self.allocation_fraction = allocation_fraction
        self.target_active = target_active
        self.warn_threshold = warn_threshold
        self.compounding = compounding

        self._prepare_data(Position, Close)
        self._compute_weights()
        self._compute_returns_and_fees()
        self._resample_to_daily()
        self.cum_pnl = _cum_pnl(self.net_ret_daily, self.compounding)
        self._compute_trade_stats()
        self._build_timeline()
        self.compute_metrics()

    def _prepare_data(self, Position, Close):
        pos, close = Position.align(Close, join='inner')
        pos.index = pd.to_datetime(pos.index)
        close.index = pd.to_datetime(close.index)
        pos, close = pos.sort_index(), close.sort_index()

        # Drop the same rows from both frames so they stay aligned
        keep = pos.notna().any(axis=1) & close.notna().any(axis=1)
        if not keep.any():
            raise ValueError("Position and Close have no overlapping data")

        # NaN position means flat
        self.df_pos = pos[keep].fillna(0.0).astype(float)
        self.df_close = close[keep]
        self.symbols = self.df_pos.columns
        self.df_ret = self.df_close.pct_change(fill_method=None).fillna(0)

    def _compute_weights(self):
        """Equal weight across active symbols, signed by position."""
        sign = np.sign(self.df_pos)
        num_active = (sign != 0).sum(axis=1)

        if self.strategy_type == 'full_equal':
            self.weight_df = sign * (self.allocation_fraction / len(self.symbols))
            return

        if self.warn_threshold and self.target_active is not None:
            mismatch = num_active != self.target_active
            if mismatch.any():
                first = mismatch.idxmax()
                print(f"Warning: active symbols != target {self.target_active} "
                      f"on {int(mismatch.sum())} bars (first at {first}: {num_active[first]})")

        scale = self.allocation_fraction / num_active.where(num_active > 0, 1)
        self.weight_df = sign.mul(scale, axis=0)

    def _compute_returns_and_fees(self):
        w = self.weight_df.to_numpy()
        r = self.df_ret.to_numpy()
        pre_w = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])

        contrib = pre_w * r
        gross = contrib.sum(axis=1)

        # Weights after price drift, as a fraction of the new NAV
        with np.errstate(divide='ignore', invalid='ignore'):
            w_tilde = pre_w * (1 + r) / (1 + gross)[:, None]
        w_tilde = np.nan_to_num(w_tilde, nan=0.0, posinf=0.0, neginf=0.0)

        turnover = np.abs(w - w_tilde)
        fee = self.fee * turnover
        index, cols = self.weight_df.index, self.weight_df.columns

        self.symbol_contrib = pd.DataFrame(contrib, index, cols)
        self.symbol_net_contrib = pd.DataFrame(contrib - fee, index, cols)
        self.turnover_by_symbol = pd.DataFrame(turnover, index, cols)
        self.gross_ret = pd.Series(gross, index)
        self.turnover = pd.Series(turnover.sum(axis=1), index)
        self.fee_cost = pd.Series(fee.sum(axis=1), index)
        self.net_ret = self.gross_ret - self.fee_cost
        self._fee_arr = fee

    @property
    def fee_by_symbol(self):
        return self.fee * self.turnover_by_symbol

    def _resample_to_daily(self):
        self.net_ret_daily = self.net_ret.resample('1D').sum()
        self.turnover_daily = self.turnover.resample('1D').sum()

    def _compute_trade_stats(self):
        """PnL per trade (as % of portfolio NAV), a trade being a run of the same sign in one symbol.
        Entry fees go to the new trade, exit and rebalance fees to the open trade."""
        side = np.sign(self.df_pos.to_numpy())
        n_cols = side.shape[1]
        prev = np.vstack([np.zeros((1, n_cols)), side[:-1]])
        entry = (side != prev) & (side != 0)

        tid = np.cumsum(entry, axis=0)
        total = int(tid[-1].sum())
        offset = np.concatenate(([0], np.cumsum(tid[-1])[:-1]))
        open_id = np.where(side != 0, tid + offset, 0)
        held_id = np.vstack([np.zeros((1, n_cols), dtype=open_id.dtype), open_id[:-1]])
        fee_id = np.where(entry, open_id, held_id)

        pnl = np.bincount(held_id.ravel(), weights=self.symbol_contrib.to_numpy().ravel(),
                          minlength=total + 1)
        pnl -= np.bincount(fee_id.ravel(), weights=self._fee_arr.ravel(), minlength=total + 1)
        trade_pnls = pnl[1:]

        self.trade_pnls = trade_pnls
        self.num_trades = trade_pnls.size

        # Ids are numbered column by column, matching the order of np.nonzero on entry.T
        entry_cols, entry_rows = np.nonzero(entry.T)
        duration = np.bincount(open_id.ravel(), minlength=total + 1)[1:]
        n_bars = len(self.df_pos.index)
        exit_rows = np.minimum(entry_rows + duration, n_bars - 1)
        gross_pnl = np.bincount(held_id.ravel(), weights=self.symbol_contrib.to_numpy().ravel(),
                                minlength=total + 1)[1:]
        self.trades = pd.DataFrame({
            'symbol': np.asarray(self.symbols)[entry_cols],
            'side': np.where(side[entry_rows, entry_cols] > 0, 'Long', 'Short'),
            'entry_time': self.df_pos.index[entry_rows],
            'exit_time': self.df_pos.index[exit_rows],
            'gross_pnl': gross_pnl,
            'fee': gross_pnl - trade_pnls,
            'net_pnl': trade_pnls,
            'net_return_pct': trade_pnls * 100,
            'is_open': entry_rows + duration >= n_bars,
        })

        wins = trade_pnls[trade_pnls > 0]
        losses = trade_pnls[trade_pnls < 0]
        self.avg_profit_per_win_trade_perc = wins.mean() * 100 if wins.size else 0
        self.avg_loss_per_loss_trade_perc = losses.mean() * 100 if losses.size else 0

    def _build_timeline(self):
        """df: full bar timeline (PnL as a fraction of initial capital); df2: bars with trading."""
        df = pd.DataFrame({
            'gain': self.gross_ret,
            'fee_cost': self.fee_cost,
            'gain_after_fee': self.net_ret,
            'turnover': self.turnover,
        })
        df['total_gain'] = _cum_pnl(df['gain'], self.compounding)
        df['total_gain_after_fee'] = _cum_pnl(df['gain_after_fee'], self.compounding)
        df['equity_before_fee'] = 1.0 + df['total_gain']
        df['equity'] = 1.0 + df['total_gain_after_fee']
        df['return_pct_before_fee'] = df['total_gain'] * 100.0
        df['return_pct'] = df['total_gain_after_fee'] * 100.0
        self.df = df
        self.df2 = df[df['turnover'] > 0].copy()

    @staticmethod
    def _sharpe(ret, periods_per_year):
        std = ret.std()
        return float(ret.mean() / std * np.sqrt(periods_per_year)) if len(ret) > 1 and std > 0 else 0.0

    def compute_metrics(self):
        w = self.weight_df
        self.long_exposure = w.clip(lower=0).sum(axis=1)
        self.short_exposure = -w.clip(upper=0).sum(axis=1)
        self.net_exposure = self.long_exposure - self.short_exposure
        total_exposure = self.long_exposure + self.short_exposure

        self.avg_long_exposure = self.long_exposure.mean()
        self.avg_short_exposure = self.short_exposure.mean()
        self.avg_net_exposure = self.net_exposure.mean()
        self.avg_total_exposure = total_exposure.mean()

        final_pnl = self.cum_pnl.iloc[-1]
        self.total_profit_perc = final_pnl * 100

        total_days = (self.cum_pnl.index[-1] - self.cum_pnl.index[0]).days + 1
        total_years = total_days / self.periods_per_year
        if self.compounding:
            self.annual_return_perc = ((1 + final_pnl) ** (1 / total_years) - 1) * 100
        else:
            self.annual_return_perc = final_pnl / total_years * 100

        self.sharpe = self._sharpe(self.net_ret_daily, self.periods_per_year)

        avg_daily_turnover = self.turnover_daily.mean()
        self.daily_turnover_perc = avg_daily_turnover * 100

        turnover_for_fitness = max(avg_daily_turnover, MIN_TURNOVER_FOR_FITNESS)
        self.fitness = self.sharpe * np.sqrt(abs(self.annual_return_perc / 100) / turnover_for_fitness)

        mdd = _max_drawdown(self.cum_pnl)
        self.max_drawdown_perc = mdd * 100
        self.calmar = (self.annual_return_perc / 100) / mdd if mdd > 0 else 0

        self.hit_rate_perc = (self.net_ret_daily > 0).mean() * 100

        # Net PnL per unit of traded notional
        total_turnover = self.turnover.sum()
        self.margin_bps = final_pnl / total_turnover * BASIS_POINTS_MULTIPLIER if total_turnover > 0 else 0

        self.metrics_dict = {
            'total_profit_perc': self.total_profit_perc,
            'annual_return_perc': self.annual_return_perc,
            'sharpe': self.sharpe,
            'daily_turnover_perc': self.daily_turnover_perc,
            'fitness': self.fitness,
            'max_drawdown_perc': self.max_drawdown_perc,
            'calmar': self.calmar,
            'hit_rate_perc': self.hit_rate_perc,
            'margin_bps': self.margin_bps,
            'avg_profit_per_win_trade_perc': self.avg_profit_per_win_trade_perc,
            'avg_loss_per_loss_trade_perc': self.avg_loss_per_loss_trade_perc,
        }

    def get_metrics(self):
        return self.metrics_dict

    # Metric helpers, named as in single-asset-backtest-engine.
    # PnL and drawdown are fractions of initial capital (1.0 = 100%).
    def _daily_gain(self, after_fee=True):
        return self.net_ret_daily if after_fee else self.gross_ret.resample('1D').sum()

    def _daily_equity(self, after_fee=True):
        return 1.0 + _cum_pnl(self._daily_gain(after_fee), self.compounding)

    def _dd_pct(self, after_fee=True):
        eq = np.concatenate(([1.0], self._daily_equity(after_fee).to_numpy()))
        peak = np.maximum.accumulate(eq)
        return np.where(peak > 0, (peak - eq) / peak * 100.0, 0.0)

    def _total_days(self):
        return (self.df.index[-1] - self.df.index[0]).total_seconds() / 86400.0

    def MDD(self) -> Tuple[float, float]:
        """Max drawdown: (absolute, fraction of initial capital; percent of peak)."""
        eq = np.concatenate(([1.0], self._daily_equity().to_numpy()))
        return float((np.maximum.accumulate(eq) - eq).max()), float(self._dd_pct().max())

    def Ulcer_Index(self) -> float:
        return float(np.round(np.sqrt(np.mean(self._dd_pct() ** 2)), 2))

    def CDaR(self, alpha: float = 0.95) -> float:
        """Conditional Drawdown at Risk (%) on the daily equity curve."""
        sorted_dd = np.sort(self._dd_pct())[::-1]
        cutoff = max(0, min(len(sorted_dd) - 1, int(np.floor(len(sorted_dd) * (1.0 - alpha)))))
        return float(np.round(sorted_dd[sorted_dd >= sorted_dd[cutoff]].mean(), 2))

    def Return(self) -> float:
        """Annual return as a decimal (CAGR when compounding=True)."""
        return float(self.annual_return_perc / 100)

    def CAGR_MDD_Ratio(self) -> float:
        mdd_pct = self.MDD()[1] / 100.0
        return float(self.Return() / mdd_pct) if mdd_pct > 0 else np.inf

    def Total_Return_Percent(self) -> float:
        return float(_cum_pnl(self._daily_gain(False), self.compounding).iloc[-1] * 100.0)

    def Total_Return_Percent_After_Fee(self) -> float:
        return float(self.total_profit_perc)

    def Sharpe(self) -> float:
        return self._sharpe(self._daily_gain(False), self.periods_per_year)

    def Sharpe_after_fee(self) -> float:
        return float(self.sharpe)

    def Longest_consecutive_losing_days(self) -> int:
        active = self.net_ret_daily[self.net_ret_daily != 0]
        if active.empty:
            return 0
        is_loss = active < 0
        return int(is_loss.astype(int).groupby((~is_loss).cumsum()).sum().max())

    def Number_of_trade(self) -> int:
        return int(self.num_trades)

    def Hitrate(self) -> float:
        return float((self.trades['net_pnl'] > 0).mean()) if self.num_trades else 0.0

    def _hitrate_side(self, side) -> Tuple[float, int]:
        t = self.trades[self.trades['side'] == side]
        return (float((t['net_pnl'] > 0).mean()), int(len(t))) if len(t) else (0.0, 0)

    def Hitrate_long(self) -> Tuple[float, int]:
        return self._hitrate_side('Long')

    def Hitrate_short(self) -> Tuple[float, int]:
        return self._hitrate_side('Short')

    def AvgWinLoss(self) -> Tuple[float, float]:
        """Average win and average loss per trade, in % of NAV after fee."""
        return float(self.avg_profit_per_win_trade_perc), float(self.avg_loss_per_loss_trade_perc)

    def Kelly_Criterion(self, fractional: float = 1.0) -> float:
        p = self.Hitrate()
        if p <= 0.0 or p >= 1.0:
            return 0.0
        avg_win, avg_loss = self.AvgWinLoss()
        W, L = abs(avg_win) / 100.0, abs(avg_loss) / 100.0
        if L == 0.0:
            return float(np.round(min(p * fractional, 1.0), 4))
        if W == 0.0:
            return 0.0
        return float(np.round(max(p - (1.0 - p) / (W / L), 0.0) * fractional, 4))

    def Profit_after_fee(self) -> float:
        return float(self.cum_pnl.iloc[-1])

    def Profit_per_trade(self) -> float:
        return float(self.Profit_after_fee() / self.num_trades) if self.num_trades else 0.0

    def Profit_per_day(self) -> float:
        n_days = len(self.net_ret_daily)
        return float(self.Profit_after_fee() / n_days) if n_days > 0 else 0.0

    def Profit_per_year(self) -> float:
        total_days = self._total_days()
        if total_days <= 0:
            return self.Profit_after_fee()
        return float(self.Profit_after_fee() * self.periods_per_year / total_days)

    def Trading_per_day(self) -> float:
        n_days = len(self.net_ret_daily)
        return float(self.num_trades / n_days) if n_days > 0 else 0.0

    def Count_day_trade(self) -> float:
        """Percent of days with any trading."""
        return float(np.round((self.turnover_daily != 0).mean() * 100.0, 2))

    def Overnight_holding(self) -> float:
        """Percent of days ending with an open position."""
        eod = self.weight_df.abs().sum(axis=1).resample('1D').last().dropna()
        return float(np.round((eod != 0).mean() * 100.0, 2)) if len(eod) else 0.0

    def Margin(self) -> float:
        """Gross PnL per unit of traded notional (bps)."""
        total = self.turnover.sum()
        return float(self.gross_ret.sum() / total * BASIS_POINTS_MULTIPLIER) if total > 0 else 0.0

    def Margin_after_fee(self) -> float:
        return float(self.margin_bps)

    def _hitrate_per(self, freq) -> float:
        gain = self.net_ret.resample(freq).sum()
        active = gain[gain != 0]
        return float((active > 0).mean()) if len(active) else 0.0

    def Hitrate_per_day(self) -> float:
        return self._hitrate_per('1D')

    def Hitrate_per_week(self) -> float:
        return self._hitrate_per('1W')

    def Hitrate_per_month(self) -> float:
        return self._hitrate_per('ME')

    def _calculate_buy_hold(self) -> Tuple[pd.Series, float]:
        """Benchmark: equal-weight long on the whole universe, daily return, no fee."""
        daily = (self.df_ret.mean(axis=1) * self.allocation_fraction).resample('1D').sum()
        return _cum_pnl(daily, self.compounding) * 100.0, self._sharpe(daily, self.periods_per_year)

    def metrics(self, plot: bool = True) -> None:
        """Print the summary report."""
        if not plot:
            return
        mdd_abs, mdd_pct = self.MDD()
        avg_win, avg_loss = self.AvgWinLoss()
        long_hr, long_cnt = self.Hitrate_long()
        short_hr, short_cnt = self.Hitrate_short()
        print('Turnover Margin (bps):', np.round(self.Margin(), 2))
        print('Turnover Margin after fee (bps):', np.round(self.Margin_after_fee(), 2))
        print(f"MDD: {np.round(mdd_abs * 100, 2)}% of capital ({np.round(mdd_pct, 2)}% of peak)")
        print("CAGR:" if self.compounding else "Annual return:", f"{np.round(self.Return() * 100, 2)}%")
        print("Calmar (CAGR/MDD):", np.round(self.CAGR_MDD_Ratio(), 2))
        print("Sharpe after fee:", np.round(self.Sharpe_after_fee(), 2))
        data = [
            ('Total trades', self.Number_of_trade()),
            ('Profit per trade', f"{np.round(self.Profit_per_trade() * 100, 4)}%"),
            ('Total Profit', f"{np.round(self.Total_Return_Percent(), 2)}%"),
            ('Profit after fee', f"{np.round(self.Total_Return_Percent_After_Fee(), 2)}%"),
            ('Trades per day', np.round(self.Trading_per_day(), 2)),
            ('Profit per year', f"{np.round(self.Profit_per_year() * 100, 2)}%"),
            ('HitRate', f"{np.round(self.Hitrate() * 100, 2)}%"),
            ('Daily HitRate', f"{np.round(self.Hitrate_per_day() * 100, 2)}%"),
            ('Average profit when winning', f"{np.round(avg_win, 4)}%"),
            ('Average loss when losing', f"{np.round(avg_loss, 4)}%"),
            ('Long', long_cnt),
            ('Short', short_cnt),
            ('Hitrate long', f"{np.round(long_hr * 100, 2)}%"),
            ('Hitrate short', f"{np.round(short_hr * 100, 2)}%"),
            ('Longest consecutive losing days', self.Longest_consecutive_losing_days()),
            ('Ulcer Index', self.Ulcer_Index()),
            ('CDaR (95%)', self.CDaR()),
            ('Kelly Criterion', self.Kelly_Criterion()),
        ]
        for row in data:
            print('{:>32}: {:>1}'.format(*row))

    def analyze(self, figsize: Tuple[int, int] = (15, 8), show_buy_hold: bool = True) -> None:
        """Print metrics, then show the dashboard and the monthly heatmap."""
        self.metrics(plot=True)
        print("\n" + "=" * 50 + "\n")
        self.plot_dashboard(figsize=figsize, show_buy_hold=show_buy_hold)
        print("\n" + "=" * 30 + " Monthly Returns Analysis " + "=" * 30 + "\n")
        self.plot_monthly_returns_heatmap()

    def plot_dashboard(self, figsize: Tuple[int, int] = (15, 8), show_buy_hold: bool = True) -> None:
        """Return % (after/before fee, benchmark), drawdown %, long/short exposure."""
        after = _cum_pnl(self._daily_gain(True), self.compounding) * 100.0
        before = _cum_pnl(self._daily_gain(False), self.compounding) * 100.0
        dd = pd.Series(-self._dd_pct()[1:], index=after.index)

        fig, axs = plt.subplots(3, 1, figsize=figsize, gridspec_kw={"height_ratios": [3, 1, 1]}, sharex=True)
        axs[0].plot(after.index, after, color="orange", linewidth=1.5,
                    label=f"Return % after fee (Sharpe: {self.Sharpe_after_fee():.2f})")
        axs[0].plot(before.index, before, color="tab:blue", linewidth=1.2,
                    label=f"Return % before fee (Sharpe: {self.Sharpe():.2f})")
        if show_buy_hold:
            bh, bh_sharpe = self._calculate_buy_hold()
            axs[0].plot(bh.index, bh, color="gray", linewidth=1.2, linestyle="--",
                        label=f"Equal-weight long (Sharpe: {bh_sharpe:.2f})")
        axs[0].plot(after.index, after.cummax(), color='gray', linewidth=0.8, alpha=0.7, label="High-water mark")
        axs[0].set_ylabel("Return (%)")
        axs[0].legend()
        axs[0].grid(True, alpha=0.3)

        axs[1].fill_between(dd.index, dd, 0, color='red', alpha=0.4, label='Drawdown %')
        axs[1].plot(dd.index, dd, color='darkred', linewidth=1)
        axs[1].set_ylabel("Drawdown (%)")
        axs[1].legend()
        axs[1].grid(True, alpha=0.3)

        lo = self.long_exposure.resample('1D').last().dropna() * 100
        sh = self.short_exposure.resample('1D').last().dropna() * 100
        axs[2].fill_between(lo.index, 0, lo, color='#2ca02c', alpha=0.6, label='Long', step='post')
        axs[2].fill_between(sh.index, 0, -sh, color='#d62728', alpha=0.6, label='Short', step='post')
        axs[2].axhline(0, color='black', linewidth=0.8, alpha=0.5)
        axs[2].set_ylabel("Exposure (%)")
        axs[2].set_xlabel("Date")
        axs[2].yaxis.set_major_locator(MaxNLocator(nbins=6))
        axs[2].legend(title="Position")
        axs[2].grid(True, alpha=0.3)

        axs[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
        axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        fig.tight_layout()
        plt.show()

    def plot_monthly_returns_heatmap(self, figsize: Tuple[int, int] = (12, 6)) -> None:
        """Monthly net returns (%) on initial capital."""
        monthly = self.net_ret_daily.resample('ME')
        monthly_returns = ((1 + self.net_ret_daily).resample('ME').prod() - 1 if self.compounding
                           else monthly.sum()) * 100.0

        years = sorted(set(monthly_returns.index.year))
        heatmap_data = pd.DataFrame(0.0, index=years, columns=range(1, 13), dtype=float)
        for idx, value in monthly_returns.items():
            heatmap_data.loc[idx.year, idx.month] = float(value)

        fig, ax = plt.subplots(figsize=figsize)
        cmap = mcolors.LinearSegmentedColormap.from_list('red_white_green', ['#d62728', '#ffffff', '#2ca02c'], N=256)
        sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap=cmap, center=0, ax=ax,
                    cbar_kws={'label': 'Monthly Return (%)'})
        ax.set_title('Monthly Returns Heatmap (%)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Month')
        ax.set_ylabel('Year')
        ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        plt.tight_layout()
        plt.show()

    def print_metrics(self):
        """Print performance metrics"""
        print("=== Performance Metrics ===")
        for key, value in self.metrics_dict.items():
            display_name = key.replace('_perc', ' (%)').replace('_bps', ' (bps)').replace('_', ' ').title()
            print(f"{display_name}: {value:.6f}")

    def print_allocation_summary(self):
        """Print allocation summary"""
        n_symbols = len(self.symbols)
        if self.strategy_type == 'full_equal':
            equal_weight = self.allocation_fraction * 100 / n_symbols
            print(f"\n=== Full Equal Allocation Summary ===")
            print(f"Universe size: {n_symbols} symbols")
            print(f"Equal weight per symbol: {equal_weight:.2f}%")
        elif self.strategy_type == 'partial_equal':
            print(f"\n=== Partial Equal Allocation Summary ===")
            print(f"Allocation fraction: {self.allocation_fraction*100:.2f}%")
            if self.target_active:
                print(f"Target active symbols: {self.target_active}")

    def plot_pnl(self, figsize=(12, 6)):
        """Plot cumulative PnL"""
        plt.figure(figsize=figsize)
        plt.plot(self.cum_pnl.index, self.cum_pnl * 100, label='Cumulative PnL after Fee (%)', color='blue')
        plt.xlabel('Date')
        plt.ylabel('Return (%)')
        plt.title('Portfolio PnL after Fees')
        plt.legend()
        plt.grid(True)
        plt.show()

    def plot_exposure(self, figsize=(12, 8)):
        """Plot portfolio exposure over time"""
        long_exposure = self.long_exposure * 100
        short_exposure = self.short_exposure * 100
        net_exposure = self.net_exposure * 100

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

        ax1.plot(long_exposure.index, long_exposure, label='Long Exposure (%)', color='green', alpha=0.7)
        ax1.plot(short_exposure.index, short_exposure, label='Short Exposure (%)', color='red', alpha=0.7)
        ax1.fill_between(long_exposure.index, 0, long_exposure, color='green', alpha=0.3)
        ax1.fill_between(short_exposure.index, 0, short_exposure, color='red', alpha=0.3)
        ax1.set_ylabel('Exposure (%)')
        ax1.set_title('Portfolio Long/Short Exposure')
        ax1.legend()
        ax1.grid(True)

        ax2.plot(net_exposure.index, net_exposure, label='Net Exposure (%)', color='blue')
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax2.fill_between(net_exposure.index, 0, net_exposure, color='blue', alpha=0.3)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Net Exposure (%)')
        ax2.set_title('Portfolio Net Exposure')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

    def plot_yearly_metrics_table(self, figsize=(12, 4)):
        """Plot yearly performance metrics table"""
        turnover_by_year = self.turnover_daily.groupby(self.turnover_daily.index.year).mean() * 100
        years, data = [], []
        for year, net_ret_year in self.net_ret_daily.groupby(self.net_ret_daily.index.year):
            cum_year = _cum_pnl(net_ret_year, self.compounding)
            ret_year = cum_year.iloc[-1]
            n_days = (net_ret_year.index[-1] - net_ret_year.index[0]).days + 1

            std_year = net_ret_year.std()
            sharpe_year = net_ret_year.mean() / std_year * np.sqrt(self.periods_per_year) if std_year > 0 else 0
            mdd_year = _max_drawdown(cum_year) * 100
            turnover_year = turnover_by_year[year]

            # Annualize so partial years are comparable with the overall fitness
            if self.compounding:
                annualized = abs((1 + ret_year) ** (self.periods_per_year / n_days) - 1)
            else:
                annualized = abs(ret_year * self.periods_per_year / n_days)
            to_year = max(turnover_year / 100, MIN_TURNOVER_FOR_FITNESS)
            fitness_year = sharpe_year * np.sqrt(annualized / to_year)

            years.append(year)
            data.append([sharpe_year, mdd_year, turnover_year, ret_year * 100, fitness_year])

        df_yearly = pd.DataFrame(data, index=years,
                                 columns=['Sharpe', 'MDD (%)', 'Turnover (%)', 'Return (%)', 'Fitness'])
        df_yearly = df_yearly.round(2)

        fig, ax = plt.subplots(figsize=figsize)
        ax.axis('tight')
        ax.axis('off')
        table = ax.table(cellText=df_yearly.values, colLabels=df_yearly.columns,
                         rowLabels=df_yearly.index, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.2)
        plt.title('Yearly Performance Metrics')
        plt.show()

    def plot_symbol_contributions(self, figsize=(12, 6), max_symbols=20):
        """Plot bar chart of cumulative net contributions per symbol (% return)"""
        per_symbol_pnl = self.symbol_net_contrib.sum() * 100
        per_symbol_pnl = per_symbol_pnl.sort_values(ascending=False)

        if len(per_symbol_pnl) > max_symbols:
            top_pos = per_symbol_pnl.head(max_symbols // 2)
            bottom_neg = per_symbol_pnl.tail(max_symbols // 2)
            per_symbol_pnl = pd.concat([top_pos, bottom_neg])
            title = f'Top/Bottom Symbol Contributions (%) - Showing {max_symbols} out of {len(self.symbols)}'
        else:
            title = 'Symbol Contributions to Total PnL (%)'

        plt.figure(figsize=figsize)
        per_symbol_pnl.plot(kind='bar', color=['green' if x > 0 else 'red' for x in per_symbol_pnl])
        plt.title(title)
        plt.xlabel('Symbols')
        plt.ylabel('Cumulative Contribution (%)')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, axis='y')
        plt.tight_layout()
        plt.show()

    def plot_yearly_symbol_contributions(self, max_symbols=20, figsize=(15, 12)):
        """Plot bar charts of net symbol contributions per year (% return), 2 per row"""
        yearly_contrib = self.symbol_net_contrib.groupby(self.symbol_net_contrib.index.year).sum()
        years = yearly_contrib.index
        n_years = len(years)

        nrows = (n_years + 1) // 2
        ncols = 2
        fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, squeeze=False)
        axs = axs.flatten()

        for i, year in enumerate(years):
            per_year = (yearly_contrib.loc[year] * 100).sort_values(ascending=False)

            if len(per_year) > max_symbols:
                per_year_limited = pd.concat([per_year.head(max_symbols // 2),
                                              per_year.tail(max_symbols // 2)])
                title = f'Top/Bottom {year} Contributions (%) - {max_symbols} out of {len(self.symbols)}'
            else:
                per_year_limited = per_year
                title = f'Symbol Contributions {year} (%)'

            per_year_limited.plot(kind='bar', ax=axs[i], color=['green' if x > 0 else 'red' for x in per_year_limited])
            axs[i].set_title(title)
            axs[i].set_xlabel('Symbols')
            axs[i].set_ylabel('Contribution (%)')
            axs[i].tick_params(axis='x', rotation=45)
            axs[i].grid(True, axis='y')

        for j in range(n_years, nrows * ncols):
            axs[j].axis('off')

        plt.suptitle('Yearly Symbol Contributions to PnL')
        plt.tight_layout()
        plt.show()

    def plot_symbol_turnover_table(self, freq='ME', top_n=None, figsize=(12, 12), annot=False, orientation='time'):
        turnover = self.turnover_by_symbol.resample(freq).sum()

        if top_n:
            keep = turnover.sum().nlargest(top_n).index
            turnover = turnover[keep]

        if freq.upper().startswith('M'):
            time_labels = turnover.index.strftime('%Y-%m')
        elif freq.upper().startswith('Q'):
            time_labels = turnover.index.to_period('Q').astype(str)
        elif freq.upper().startswith('Y'):
            time_labels = turnover.index.year.astype(str)
        else:
            time_labels = turnover.index.strftime('%Y-%m-%d')

        if orientation == 'symbols':
            pivot = turnover.T
            pivot.columns = time_labels
            x_label, y_label = 'Datetime', 'Symbol'
        else:
            pivot = turnover
            pivot.index = time_labels
            x_label, y_label = 'Symbol', 'Datetime'

        plt.figure(figsize=figsize)
        sns.heatmap(pivot, cmap='Blues', annot=annot, fmt='.3f',
                    cbar_kws={'label': 'Turnover'})
        plt.title(f'Turnover in all symbol ({freq})')
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.tight_layout()
        plt.show()
