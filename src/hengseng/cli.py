"""Typer CLI entrypoint for running and inspecting the HengSeng prediction agent."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from hengseng.config import Settings, load_universe
from hengseng.pipeline import run_pipeline
from hengseng.reporting.report_generator import sort_signals_for_exchange

app = typer.Typer(help="HengSeng & KRX Multilingual Social Sentiment Price Prediction Agent")
console = Console()


def _format_hit_rate(value: float | None) -> str:
    return f"{value:.2f}%" if value is not None else "n/a"


@app.command()
def check_config() -> None:
    """Inspect configured exchanges, assets, Apify Actor IDs, and API key status."""
    settings = Settings()
    universe = load_universe()

    key_table = Table(title="API Credentials Status")
    key_table.add_column("Variable", style="cyan")
    key_table.add_column("Configured", style="green")
    key_table.add_row("APIFY_API_TOKEN", "Yes" if settings.apify_api_token else "No (uses free public fallback)")
    key_table.add_row("EXA_API_KEY", "Yes" if settings.exa_api_key else "No (uses free RSS fallback)")
    key_table.add_row("TAVILY_API_KEY", "Yes" if settings.tavily_api_key else "No")
    key_table.add_row("GROQ_API_KEY", "Yes" if settings.groq_api_key else "No (uses deterministic summary fallback)")
    console.print(key_table)

    for ex_id, ex in universe.items():
        tbl = Table(title=f"{ex_id}: {ex.name} ({ex.timezone})")
        tbl.add_column("Ticker")
        tbl.add_column("Asset")
        tbl.add_column("Local Name")
        tbl.add_column("Sources / Apify Actor IDs")
        actors = ", ".join(f"{s.id} ({s.apify_actor_id})" for s in ex.social_sources)
        for a in ex.assets:
            tbl.add_row(a.ticker, a.name, a.local_name, actors)
        console.print(tbl)


@app.command()
def run(
    mode: str = typer.Option("auto", help="Execution mode: auto | live | free | demo"),
    interval: str = typer.Option("1h", help="Market bar interval: 1h or 1d"),
    lookback_days: int = typer.Option(10, help="Social & news lookback window in days"),
) -> None:
    """Run the full ingestion, Groq sentiment analysis, OOS validation, and report pipeline."""
    if mode not in {"auto", "live", "free", "demo"}:
        raise typer.BadParameter("choose one of: auto, live, free, demo", param_hint="--mode")
    console.print(f"[bold cyan]Running HengSeng pipeline[/bold cyan] (mode={mode}, interval={interval}, days={lookback_days})...")
    try:
        result = run_pipeline(mode=mode, interval=interval, lookback_days=lookback_days)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--mode") from exc
    console.print(f"[green]Completed in effective mode:[/green] {result.effective_mode}")

    for ex_id in ("HKEX", "KRX"):
        sigs = sort_signals_for_exchange([s for s in result.signals if s.exchange == ex_id])
        tbl = Table(title=f"{ex_id} Sorted Sentiment & n+1 Forecast")
        tbl.add_column("Ticker")
        tbl.add_column("Current", justify="right")
        tbl.add_column("n+1 Pred", justify="right")
        tbl.add_column("Social", justify="right")
        tbl.add_column("News", justify="right")
        tbl.add_column("Direction")
        tbl.add_column("Position")
        tbl.add_column("S1 / R1", justify="right")
        tbl.add_column("Mentions", justify="right")
        for s in sigs:
            tbl.add_row(
                f"{s.ticker} ({s.local_name})",
                f"{s.current_price:.2f}",
                f"{s.predicted_next_price:.2f} ({s.predicted_return_pct:+.2f}%)",
                f"{s.sentiment_score:+.3f}",
                f"{s.news_sentiment_score:+.3f}",
                s.direction,
                f"{s.position} ({s.position_size_pct:.0f}%)",
                f"{s.support_resistance.support_1:.1f} / {s.support_resistance.resistance_1:.1f}",
                str(s.mention_count),
            )
        console.print(tbl)

    oos_tbl = Table(title="Out-of-Sample Walk-Forward Validation")
    oos_tbl.add_column("Model")
    oos_tbl.add_column("Samples", justify="right")
    oos_tbl.add_column("RMSE %", justify="right")
    oos_tbl.add_column("Hit Rate %", justify="right")
    oos_tbl.add_column("Sharpe", justify="right")
    oos_tbl.add_column("Cum Ret %", justify="right")
    for c in result.comparisons:
        oos_tbl.add_row(
            c.model_name,
            str(c.n_oos_samples),
            f"{c.rmse:.4f}",
            _format_hit_rate(c.directional_accuracy_pct),
            f"{c.strategy_sharpe:.2f}",
            f"{c.cumulative_return_pct:+.2f}%",
        )
    console.print(oos_tbl)
    console.print(f"[bold green]Visual report saved:[/bold green] {result.report_html}")
    console.print(f"[bold green]JSON summary saved:[/bold green] {result.report_json}")


if __name__ == "__main__":
    app()
