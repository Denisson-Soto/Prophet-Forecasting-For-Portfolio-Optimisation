"""Panel de Streamlit para predicciones de cartera basadas en Prophet."""

from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from io import StringIO

import altair as alt
import pandas as pd
import plotly.express as px
import streamlit as st

from src.database import get_supabase_client
from src.settings import SUPABASE_TABLE_NAME

st.set_page_config(
    page_title="Panel de Predicción de Cartera",
    layout="wide",
)


@st.cache_data(ttl=300)
def load_supabase_predictions() -> pd.DataFrame:
    """Devuelve los registros más recientes de Supabase."""
    client = get_supabase_client()

    if client is None:
        return pd.DataFrame()

    response = (
        client.table(SUPABASE_TABLE_NAME)
        .select("*")
        .order("as_of_date", desc=True)
        .order("created_at", desc=True)
        .execute()
    )

    data = getattr(response, "data", None)

    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)

    if "as_of_date" in df.columns:
        df["as_of_date"] = pd.to_datetime(df["as_of_date"]).dt.date

    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"])

    df = df.sort_values(
        ["as_of_date", "created_at"],
        ascending=[True, False],
    )

    df = df.drop_duplicates(
        subset=["as_of_date", "ticker"],
        keep="first",
    )

    if "actual_prices_last_month" in df.columns:
        df["actual_prices_last_month"] = df["actual_prices_last_month"].apply(_parse_price_history)

    return df


def _parse_price_history(raw: object) -> list[float]:
    if raw is None:
        return []

    if isinstance(raw, list):
        return [float(value) for value in raw]

    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            return []

        if isinstance(decoded, list):
            return [float(value) for value in decoded]

    return []


def _latest_actual_price(row: pd.Series) -> float | None:
    prices = row.get("actual_prices_last_month", [])

    if prices:
        return float(prices[-1])

    return None


def build_price_history(
    row: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    prices = row.get("actual_prices_last_month", [])

    if not prices:
        return None

    as_of_date: date = row["as_of_date"]
    n = len(prices)

    actual_index = pd.bdate_range(
        end=pd.to_datetime(as_of_date),
        periods=n,
    )

    actual_df = pd.DataFrame({"date": actual_index, "price": prices})

    prediction_date = pd.bdate_range(
        start=pd.to_datetime(as_of_date) + pd.Timedelta(days=1),
        periods=1,
    )[0]

    predicted_df = pd.DataFrame(
        {
            "date": [prediction_date],
            "price": [row["predicted_price"]],
        }
    )

    return actual_df, predicted_df


@lru_cache(maxsize=1)
def compute_prediction_performance(data_json: str) -> pd.DataFrame:
    """Compara predicciones anteriores con los resultados reales."""

    df = pd.read_json(
        StringIO(data_json),
        orient="records",
        convert_dates=False,
    )

    if df.empty:
        return df

    df["as_of_date"] = pd.to_datetime(df["as_of_date"]).dt.date

    if "actual_prices_last_month" in df.columns:
        df["actual_prices_last_month"] = df["actual_prices_last_month"].apply(_parse_price_history)

    df = df.sort_values(["ticker", "as_of_date"])

    records: list[dict[str, object]] = []

    for ticker, group in df.groupby("ticker"):
        group = group.reset_index(drop=True)

        for idx in range(len(group) - 1):
            current = group.loc[idx]

            prices = current.get("actual_prices_last_month")

            if not prices:
                continue

            next_row = group.loc[idx + 1]

            actual_next_price = _latest_price_from_row(next_row)

            if actual_next_price is None:
                continue

            records.append(
                {
                    "ticker": ticker,
                    "prediction_date": current["as_of_date"],
                    "evaluation_date": next_row["as_of_date"],
                    "predicted_price": float(current["predicted_price"]),
                    "actual_price": actual_next_price,
                    "error": (actual_next_price - float(current["predicted_price"])),
                }
            )

    perf_df = pd.DataFrame(
        records,
        columns=[
            "ticker",
            "prediction_date",
            "evaluation_date",
            "predicted_price",
            "actual_price",
            "error",
        ],
    )

    if perf_df.empty:
        return perf_df

    perf_df["absolute_error"] = perf_df["error"].abs()

    perf_df["error_pct"] = perf_df["error"] / perf_df["predicted_price"]

    return perf_df


def _latest_price_from_row(row: pd.Series) -> float | None:
    prices = row.get("actual_prices_last_month")

    if isinstance(prices, list) and prices:
        return float(prices[-1])

    return None


def pie_chart(weights_df: pd.DataFrame):
    chart_df = weights_df[["ticker", "portfolio_weight"]].copy()

    chart_df["portfolio_weight"] = pd.to_numeric(
        chart_df["portfolio_weight"],
        errors="coerce",
    )

    chart_df = chart_df.dropna(subset=["portfolio_weight"])

    total_weight = chart_df["portfolio_weight"].sum()

    if total_weight <= 0:
        return None

    fig = px.pie(
        chart_df,
        names="ticker",
        values="portfolio_weight",
        hole=0.3,
    )

    fig.update_traces(
        textinfo="label+percent",
        hovertemplate="%{label}: %{value:.2f}",
    )

    fig.update_layout(
        showlegend=True,
        legend_title_text="Acciones",
        height=360,
    )

    return fig


def run_dashboard() -> None:
    st.title("📊 Panel de Predicción de Cartera")

    st.caption(
        "Últimas predicciones de Prophet, distribución de la cartera "
        "y análisis de rendimiento obtenidos desde Supabase."
    )

    df = load_supabase_predictions()

    if df.empty:
        st.info(
            "No hay datos de predicciones disponibles. "
            "Ejecute el proceso de optimización para guardar "
            "resultados en Supabase."
        )

        return

    available_dates = sorted(
        df["as_of_date"].unique(),
        reverse=True,
    )

    selected_date = st.selectbox(
        "Seleccionar fecha de los resultados",
        options=available_dates,
        format_func=lambda d: d.strftime("%Y-%m-%d"),
    )

    date_df = df[df["as_of_date"] == selected_date].copy().sort_values("ticker")

    # Calcular el rendimiento histórico de las predicciones.
    perf_df = compute_prediction_performance(
        df.to_json(
            orient="records",
            date_format="iso",
        )
    )

    # DISTRIBUCIÓN DE LA CARTERA

    st.subheader("Distribución de la Cartera")

    weight_col, table_col = st.columns([1, 1])

    with weight_col:
        pie = pie_chart(date_df)

        if pie is None:
            st.info("Las ponderaciones de esta fecha son cero " "o no están disponibles.")

        else:
            st.plotly_chart(
                pie,
                width="stretch",
            )

    with table_col:
        summary_table = date_df[
            [
                "ticker",
                "predicted_price",
                "predicted_return",
            ]
        ].copy()

        summary_table["predicted_return_pct"] = summary_table["predicted_return"] * 100

        summary_table = summary_table.rename(
            columns={
                "ticker": "Acción",
                "predicted_price": "Precio Predicho",
                "predicted_return_pct": "Rendimiento Predicho (%)",
            }
        )

        st.dataframe(
            summary_table[
                [
                    "Acción",
                    "Precio Predicho",
                    "Rendimiento Predicho (%)",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "Precio Predicho": (st.column_config.NumberColumn(format="$%.2f")),
                "Rendimiento Predicho (%)": (st.column_config.NumberColumn(format="%.2f%%")),
            },
        )

    # SELECCIÓN DE ACCIÓN

    tickers = date_df["ticker"].tolist()

    selected_ticker = st.selectbox(
        "Seleccionar acción para consultar sus detalles",
        options=tickers,
        index=0,
    )

    ticker_row = date_df.set_index("ticker").loc[selected_ticker]

    latest_actual = _latest_actual_price(ticker_row)

    # INDICADORES PRINCIPALES

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Último Precio Real",
            (f"${latest_actual:.2f}" if latest_actual is not None else "—"),
        )

    with col2:
        st.metric(
            "Precio Predicho",
            f"${ticker_row['predicted_price']:.2f}",
        )

    with col3:
        st.metric(
            "Rendimiento Predicho",
            f"{ticker_row['predicted_return'] * 100:.2f}%",
        )

    # EVOLUCIÓN DEL PRECIO

    st.subheader(f"Evolución del Precio · {selected_ticker}")

    ticker_perf_for_trend = perf_df[perf_df["ticker"] == selected_ticker].copy()

    if ticker_perf_for_trend.empty:
        st.info("Todavía no hay suficientes datos históricos " "de predicciones para esta acción.")

    else:
        min_price = float(ticker_perf_for_trend[["actual_price", "predicted_price"]].min().min())

        max_price = float(ticker_perf_for_trend[["actual_price", "predicted_price"]].max().max())

        default_min = min_price * 0.8
        default_max = max_price * 1.2

        slider_min = float(round(default_min * 0.9, 2))

        slider_max = float(round(default_max * 1.1, 2))

        y_min, y_max = st.slider(
            "Rango de precios (eje vertical)",
            min_value=slider_min,
            max_value=slider_max,
            value=(
                float(round(default_min, 2)),
                float(round(default_max, 2)),
            ),
        )

        long_df_trend = ticker_perf_for_trend.melt(
            id_vars=[
                "evaluation_date",
                "prediction_date",
            ],
            value_vars=[
                "actual_price",
                "predicted_price",
            ],
            var_name="series",
            value_name="price",
        )

        line_chart_trend = (
            alt.Chart(long_df_trend)
            .mark_line(point=True)
            .encode(
                x=alt.X(
                    "evaluation_date:T",
                    title="Fecha de Evaluación",
                ),
                y=alt.Y(
                    "price:Q",
                    title="Precio (USD)",
                    scale=alt.Scale(domain=[y_min, y_max]),
                ),
                color=alt.Color(
                    "series:N",
                    title="Tipo de Precio",
                    scale=alt.Scale(
                        domain=[
                            "actual_price",
                            "predicted_price",
                        ],
                        range=[
                            "#1f77b4",
                            "#ff7f0e",
                        ],
                    ),
                    legend=alt.Legend(
                        labelExpr=("datum.value == 'actual_price' " "? 'Real' : 'Predicho'")
                    ),
                ),
                tooltip=[
                    alt.Tooltip(
                        "prediction_date:T",
                        title="Fecha de Predicción",
                    ),
                    alt.Tooltip(
                        "evaluation_date:T",
                        title="Fecha de Evaluación",
                    ),
                    alt.Tooltip(
                        "series:N",
                        title="Tipo de Precio",
                    ),
                    alt.Tooltip(
                        "price:Q",
                        title="Precio",
                        format=".2f",
                    ),
                ],
            )
        )

        st.altair_chart(
            line_chart_trend,
            width="stretch",
        )

        st.caption(
            "Las líneas muestran la comparación histórica "
            "entre los precios predichos y los precios reales "
            "del siguiente día de cada acción."
        )

    # PRECISIÓN DE LAS PREDICCIONES

    st.subheader("Precisión de las Predicciones")

    if perf_df.empty:
        st.info(
            "Todavía no hay suficientes ejecuciones históricas "
            "para evaluar las predicciones. "
            "Vuelva a consultar después de realizar "
            "ejecuciones en diferentes fechas."
        )

    else:
        ticker_perf = perf_df[perf_df["ticker"] == selected_ticker].copy()

        if ticker_perf.empty:
            st.info("Todavía no hay datos históricos de predicciones " "para esta acción.")

        else:
            ticker_perf["error_pct"] = ticker_perf["error_pct"] * 100

            ticker_perf_display = ticker_perf.rename(
                columns={
                    "prediction_date": "Fecha de Predicción",
                    "evaluation_date": "Fecha de Evaluación",
                    "predicted_price": "Precio Predicho",
                    "actual_price": "Precio Real",
                    "error": "Error",
                    "absolute_error": "Error Absoluto",
                    "error_pct": "Error (%)",
                }
            )

            st.dataframe(
                ticker_perf_display[
                    [
                        "Fecha de Predicción",
                        "Fecha de Evaluación",
                        "Precio Predicho",
                        "Precio Real",
                        "Error",
                        "Error Absoluto",
                        "Error (%)",
                    ]
                ],
                hide_index=True,
                width="stretch",
                column_config={
                    "Precio Predicho": (st.column_config.NumberColumn(format="$%.2f")),
                    "Precio Real": (st.column_config.NumberColumn(format="$%.2f")),
                    "Error": (st.column_config.NumberColumn(format="$%.2f")),
                    "Error Absoluto": (st.column_config.NumberColumn(format="$%.2f")),
                    "Error (%)": (st.column_config.NumberColumn(format="%.2f%%")),
                },
            )


def main() -> None:
    run_dashboard()


if __name__ == "__main__":
    main()
