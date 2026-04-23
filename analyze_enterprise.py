import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_data(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported format: {suffix}. Use CSV or Excel.")


def clean_and_transform(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    required_columns = {"date", "revenue", "expenses", "customers", "orders", "profit"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    data = data.drop_duplicates()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")

    numeric_cols = ["revenue", "expenses", "customers", "orders", "profit"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Remove rows with missing core values.
    data = data.dropna(subset=["date", "revenue", "expenses", "orders", "customers"])

    # Fix inconsistent profit values.
    data["profit"] = data["revenue"] - data["expenses"]

    # Correct obvious data errors (negative revenue/expenses/orders/customers).
    data = data[
        (data["revenue"] >= 0)
        & (data["expenses"] >= 0)
        & (data["orders"] >= 0)
        & (data["customers"] >= 0)
    ]

    data = data.sort_values("date").reset_index(drop=True)
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.to_period("M").astype(str)
    data["quarter"] = data["date"].dt.to_period("Q").astype(str)
    data["profit_margin"] = np.where(data["revenue"] != 0, data["profit"] / data["revenue"], np.nan)
    data["expense_share"] = np.where(data["revenue"] != 0, data["expenses"] / data["revenue"], np.nan)
    return data


def calculate_indicators(data: pd.DataFrame):
    totals = data[["revenue", "expenses", "profit", "orders", "customers"]].sum()
    averages = data[["revenue", "expenses", "profit", "orders", "customers"]].mean()

    monthly = (
        data.groupby("month", as_index=False)[["revenue", "expenses", "profit", "orders", "customers"]]
        .sum()
        .sort_values("month")
    )
    monthly["revenue_change_pct"] = monthly["revenue"].pct_change() * 100
    monthly["profit_change_pct"] = monthly["profit"].pct_change() * 100
    monthly["orders_change_pct"] = monthly["orders"].pct_change() * 100
    monthly["revenue_share_pct"] = monthly["revenue"] / monthly["revenue"].sum() * 100

    period_compare = monthly.copy()
    period_compare["profit_margin_pct"] = np.where(
        period_compare["revenue"] != 0,
        period_compare["profit"] / period_compare["revenue"] * 100,
        np.nan,
    )

    return totals, averages, monthly, period_compare


def analyze_relationships(data: pd.DataFrame):
    metrics = ["revenue", "expenses", "profit", "orders", "customers"]
    corr = data[metrics].corr()

    corr_pairs = (
        corr.where(~np.eye(corr.shape[0], dtype=bool))
        .stack()
        .reset_index()
        .rename(columns={"level_0": "metric_1", "level_1": "metric_2", 0: "correlation"})
    )
    corr_pairs["abs_corr"] = corr_pairs["correlation"].abs()
    strongest_pair = corr_pairs.sort_values("abs_corr", ascending=False).iloc[0]

    return corr, strongest_pair


def analyze_trend(monthly: pd.DataFrame):
    x = np.arange(len(monthly))
    trend_result = {}
    for metric in ["revenue", "profit", "orders"]:
        y = monthly[metric].values
        slope, _ = np.polyfit(x, y, 1)
        if slope > 0:
            direction = "растущий тренд"
        elif slope < 0:
            direction = "нисходящий тренд"
        else:
            direction = "стабильный тренд"
        trend_result[metric] = {"slope": float(slope), "direction": direction}
    return trend_result


def create_visuals(data: pd.DataFrame, monthly: pd.DataFrame, output_dir: Path) -> dict:
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    files = {}

    plt.figure(figsize=(12, 6))
    plt.plot(monthly["month"], monthly["revenue"], marker="o", label="Выручка")
    plt.plot(monthly["month"], monthly["profit"], marker="o", label="Прибыль")
    plt.title("Динамика выручки и прибыли по месяцам")
    plt.xlabel("Месяц")
    plt.ylabel("Сумма")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    p = charts_dir / "line_revenue_profit.png"
    plt.savefig(p, dpi=140)
    plt.close()
    files["line_revenue_profit"] = p

    plt.figure(figsize=(12, 6))
    plt.bar(monthly["month"], monthly["orders"], label="Заказы")
    plt.title("Количество заказов по месяцам")
    plt.xlabel("Месяц")
    plt.ylabel("Заказы")
    plt.xticks(rotation=45)
    plt.tight_layout()
    p = charts_dir / "bar_orders.png"
    plt.savefig(p, dpi=140)
    plt.close()
    files["bar_orders"] = p

    share_values = [data["expenses"].sum(), data["profit"].sum()]
    share_labels = ["Расходы", "Прибыль"]
    plt.figure(figsize=(7, 7))
    plt.pie(share_values, labels=share_labels, autopct="%1.1f%%", startangle=90)
    plt.title("Структура выручки: расходы и прибыль")
    plt.tight_layout()
    p = charts_dir / "pie_structure.png"
    plt.savefig(p, dpi=140)
    plt.close()
    files["pie_structure"] = p

    return files


def build_report(
    source_path: Path,
    output_dir: Path,
    data: pd.DataFrame,
    totals: pd.Series,
    averages: pd.Series,
    monthly: pd.DataFrame,
    trend_result: dict,
    strongest_pair: pd.Series,
) -> str:
    best_month = monthly.loc[monthly["profit"].idxmax()]
    worst_month = monthly.loc[monthly["profit"].idxmin()]

    report = f"""# Аналитический отчет по деятельности организации

## 1. Описание данных
- Источник: `{source_path.name}`
- Наблюдений после очистки: **{len(data)}**
- Период анализа: **{data['date'].min().date()} - {data['date'].max().date()}**
- Показатели: выручка, расходы, прибыль, клиенты, заказы

## 2. Расчет показателей
### 2.1 Суммарные показатели
- Суммарная выручка: **{totals['revenue']:,.0f}**
- Суммарные расходы: **{totals['expenses']:,.0f}**
- Суммарная прибыль: **{totals['profit']:,.0f}**
- Суммарные заказы: **{totals['orders']:,.0f}**
- Суммарные клиенты: **{totals['customers']:,.0f}**

### 2.2 Средние значения (в день)
- Средняя выручка: **{averages['revenue']:,.2f}**
- Средние расходы: **{averages['expenses']:,.2f}**
- Средняя прибыль: **{averages['profit']:,.2f}**
- Среднее число заказов: **{averages['orders']:,.2f}**
- Среднее число клиентов: **{averages['customers']:,.2f}**

### 2.3 Динамика и долевые показатели
- Среднее изменение выручки (MoM): **{monthly['revenue_change_pct'].mean(skipna=True):.2f}%**
- Среднее изменение прибыли (MoM): **{monthly['profit_change_pct'].mean(skipna=True):.2f}%**
- Максимальная доля месячной выручки: **{monthly['revenue_share_pct'].max():.2f}%**

## 3. Анализ
### 3.1 Тренды
- Выручка: **{trend_result['revenue']['direction']}** (наклон = {trend_result['revenue']['slope']:.2f})
- Прибыль: **{trend_result['profit']['direction']}** (наклон = {trend_result['profit']['slope']:.2f})
- Заказы: **{trend_result['orders']['direction']}** (наклон = {trend_result['orders']['slope']:.2f})

### 3.2 Сравнение периодов
- Лучший месяц по прибыли: **{best_month['month']}** (прибыль {best_month['profit']:,.0f})
- Худший месяц по прибыли: **{worst_month['month']}** (прибыль {worst_month['profit']:,.0f})

### 3.3 Зависимости между показателями
- Наиболее сильная связь: **{strongest_pair['metric_1']} ↔ {strongest_pair['metric_2']}**
- Коэффициент корреляции: **{strongest_pair['correlation']:.3f}**

## 4. Визуализация
Сформированы графики:
- `charts/line_revenue_profit.png`
- `charts/bar_orders.png`
- `charts/pie_structure.png`

## 5. Выводы
1. Основные показатели рассчитаны и позволяют оценить общую эффективность деятельности.
2. Анализ динамики показывает изменение результатов по месяцам и выявляет периоды роста/снижения.
3. Корреляционный анализ помогает определить ключевые взаимосвязи между бизнес-метриками.
4. Визуализация подтверждает выявленные тенденции и упрощает интерпретацию данных.
"""
    return report


def main():
    parser = argparse.ArgumentParser(description="Анализ показателей деятельности организации")
    parser.add_argument(
        "--input",
        required=True,
        help="Путь к CSV/Excel файлу",
    )
    parser.add_argument(
        "--output-dir",
        default="analysis_output",
        help="Директория для результатов",
    )
    args = parser.parse_args()

    source_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_data(source_path)
    data = clean_and_transform(raw)
    totals, averages, monthly, period_compare = calculate_indicators(data)
    corr, strongest_pair = analyze_relationships(data)
    trend_result = analyze_trend(monthly)

    charts = create_visuals(data, monthly, output_dir)

    data.to_csv(output_dir / "cleaned_data.csv", index=False)
    monthly.to_csv(output_dir / "monthly_indicators.csv", index=False)
    period_compare.to_csv(output_dir / "period_comparison.csv", index=False)
    corr.to_csv(output_dir / "correlation_matrix.csv")

    report_text = build_report(
        source_path=source_path,
        output_dir=output_dir,
        data=data,
        totals=totals,
        averages=averages,
        monthly=monthly,
        trend_result=trend_result,
        strongest_pair=strongest_pair,
    )
    report_path = output_dir / "analytical_report.md"
    report_path.write_text(report_text, encoding="utf-8")

    print("Analysis complete.")
    print(f"Results directory: {output_dir.resolve()}")
    print(f"Report: {report_path.resolve()}")
    print("Charts:")
    for name, chart_path in charts.items():
        print(f"- {name}: {chart_path.resolve()}")


if __name__ == "__main__":
    main()
