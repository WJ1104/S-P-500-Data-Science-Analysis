import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

# ── Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv('sp500_historical_1980_2026.csv')  # update path if needed
df['Date'] = pd.to_datetime(df['Date'])

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df[['Close', 'Volume', 'Daily_Return_Pct', 'Volatility_21D']].describe())


# ── Question 1: Highest Average Closing Prices (2020–2026) ────────────────
last5 = df[df['Date'] >= '2020-01-01']
yearly_avg = last5.groupby('Year')['Close'].mean().reset_index()

print("\nAverage Closing Price by Year (2020-2026):")
print(yearly_avg.to_string(index=False))

plt.style.use('fivethirtyeight')
plt.figure(figsize=(11, 6))
bars = plt.bar(yearly_avg['Year'].astype(str), yearly_avg['Close'], color='#1F4E79', width=0.6)

for bar, val in zip(bars, yearly_avg['Close']):
    plt.text(bar.get_x() + bar.get_width()/2, val + 60,
             f'${val:,.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.title('Average S&P 500 Closing Price by Year (2020-2026)', fontsize=16)
plt.ylabel('Average Closing Price (USD)')
plt.xlabel('Year')
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
plt.tight_layout()
plt.show()


# ── Question 2: S&P 500 Long-Term Trend (1980–2026) ───────────────────────
fig, ax = plt.subplots(figsize=(15, 6))

ax.fill_between(df['Date'], df['Close'], alpha=0.15, color='#1F4E79')
ax.plot(df['Date'], df['Close'], color='#1F4E79', linewidth=1.3)

events = {
    'Black Monday\n(1987)':    '1987-10-19',
    'Dot-com\nCrash (2000)':   '2000-03-10',
    '2008 Financial\nCrisis':  '2008-09-15',
    'COVID-19\n(2020)':        '2020-03-23',
}

for label, date in events.items():
    d = pd.Timestamp(date)
    y_val = df.loc[df['Date'] >= d, 'Close'].iloc[0]
    ax.axvline(d, color='#C9A84C', linestyle='--', linewidth=1.2, alpha=0.85)
    ax.text(d, y_val + 300, label, fontsize=8.5, color='#C9A84C', ha='center', fontweight='bold')

ax.set_title('S&P 500 Index - Full Historical Trend (1980-2026)', fontsize=16)
ax.set_ylabel('Closing Price (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
plt.tight_layout()
plt.show()


# ── Question 3: Most Volatile Decades ─────────────────────────────────────
df['Decade'] = (df['Year'] // 10 * 10).astype(str) + 's'
vol_decade = df.groupby('Decade')['Volatility_21D'].mean().reset_index()

print("\nAverage Volatility by Decade:")
print(vol_decade.to_string(index=False))

plt.figure(figsize=(11, 6))
threshold = vol_decade['Volatility_21D'].quantile(0.6)
colors = ['#C0392B' if v >= threshold else '#1F4E79' for v in vol_decade['Volatility_21D']]
bars = plt.bar(vol_decade['Decade'], vol_decade['Volatility_21D'], color=colors, width=0.6)

for bar, val in zip(bars, vol_decade['Volatility_21D']):
    plt.text(bar.get_x() + bar.get_width()/2, val + 0.01,
             f'{val:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.title('Average Market Volatility by Decade (S&P 500)', fontsize=16)
plt.ylabel('Avg 21-Day Rolling Volatility (%)')
plt.xlabel('Decade')
low_patch = mpatches.Patch(color='#1F4E79', label='Lower volatility')
high_patch = mpatches.Patch(color='#C0392B', label='Higher volatility')
plt.legend(handles=[low_patch, high_patch])
plt.tight_layout()
plt.show()


# ── Question 4: Best & Worst Months to Invest ─────────────────────────────
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
month_ret = df.groupby('Month')['Daily_Return_Pct'].mean() * 21

print("\nEstimated Average Monthly Returns:")
for name, val in zip(month_names, month_ret.values):
    print(f'  {name}: {val:+.2f}%')

plt.figure(figsize=(13, 6))
colors = ['#1A7A4A' if v >= 0 else '#C0392B' for v in month_ret.values]
bars = plt.bar(month_names, month_ret.values, color=colors, width=0.6)

for bar, val in zip(bars, month_ret.values):
    offset = 0.03 if val >= 0 else -0.08
    plt.text(bar.get_x() + bar.get_width()/2, val + offset,
             f'{val:+.2f}%', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

plt.axhline(0, color='black', linewidth=0.8)
plt.title('Best & Worst Months to Invest - S&P 500 (1980-2026)', fontsize=16)
plt.ylabel('Avg Estimated Monthly Return (%)')
plt.xlabel('Month')
green_patch = mpatches.Patch(color='#1A7A4A', label='Positive avg return')
red_patch = mpatches.Patch(color='#C0392B', label='Negative avg return')
plt.legend(handles=[green_patch, red_patch])
plt.tight_layout()
plt.show()


# ── Question 5: Market Performance During COVID-19 ────────────────────────
covid = df[(df['Date'] >= '2019-10-01') & (df['Date'] <= '2021-06-30')].copy()

peak_price   = df.loc[df['Date'] == '2020-02-19', 'Close'].values[0]
trough_price = df.loc[df['Date'] == '2020-03-23', 'Close'].values[0]
drop_pct     = ((trough_price - peak_price) / peak_price) * 100

print(f'\nCOVID-19 Market Stats:')
print(f'  Market Peak   (Feb 19, 2020): ${peak_price:,.2f}')
print(f'  Market Trough (Mar 23, 2020): ${trough_price:,.2f}')
print(f'  Total Drop:                   {drop_pct:.1f}%')

fig, ax = plt.subplots(figsize=(15, 6))
ax.fill_between(covid['Date'], covid['Close'], alpha=0.12, color='#1F4E79')
ax.plot(covid['Date'], covid['Close'], color='#1F4E79', linewidth=1.8)
ax.axvspan(pd.Timestamp('2020-02-19'), pd.Timestamp('2020-03-23'), alpha=0.08, color='#C0392B')

annotations = [
    ('2020-02-19', 'Market Peak\nFeb 19, 2020\n$3,386',   '#C0392B',  200),
    ('2020-03-23', 'Market Bottom\nMar 23, 2020\n-33.9%', '#C0392B', -550),
    ('2020-08-18', 'Full Recovery\nAug 18, 2020',          '#1A7A4A',  200),
]

for date, label, color, yoff in annotations:
    d = pd.Timestamp(date)
    y = covid.loc[covid['Date'] >= d, 'Close'].iloc[0]
    ax.axvline(d, color=color, linestyle='--', linewidth=1.4, alpha=0.9)
    ax.annotate(label, xy=(d, y), xytext=(d, y + yoff),
                fontsize=9, color=color, fontweight='bold', ha='center')

ax.set_title('S&P 500 Performance During COVID-19 (Oct 2019 - Jun 2021)', fontsize=16)
ax.set_ylabel('Closing Price (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
plt.tight_layout()
plt.show()
