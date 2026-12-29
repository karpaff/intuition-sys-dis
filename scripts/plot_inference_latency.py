"""Plot latency from expanded HTTP load reports."""

import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter


def plot(report, output):
    levels = sorted(report["levels"], key=lambda row: row["concurrency"])
    clients = [row["concurrency"] for row in levels]
    count = sum(row["requests"] for row in levels)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    fig.suptitle("Задержка локального сервиса под нагрузкой", fontsize=16, fontweight="bold")
    charts = [
        (
            "Все запросы",
            [(f"p{p}", [row[f"p{p}_ms"] for row in levels]) for p in (50, 95, 99)],
        ),
        (
            "p95 вопросов о сцене",
            [
                (label, [row["scenarios"][key]["p95_ms"] for row in levels])
                for label, key in [
                    ("Ионыч", "ask_scene_ionych"),
                    ("Преступление и наказание", "ask_scene_crime"),
                ]
            ],
        ),
    ]
    y_ticks = [(3, 10, 30, 100, 300, 1000, 3000), (200, 500, 1000, 2000, 3000)]
    for axis, (title, series), ticks in zip(axes, charts, y_ticks, strict=True):
        for (label, values), color, marker in zip(
            series, ("#205ca3", "#bc422e", "#467459"), ("o", "s", "^"), strict=False
        ):
            axis.plot(clients, values, label=label, color=color, marker=marker, linewidth=2)
        axis.set(
            title=title,
            xlabel="Параллельные клиенты",
            ylabel="Задержка, мс (лог. шкала)",
            xscale="log",
            yscale="log",
        )
        axis.set_xticks(clients, labels=[str(n) for n in clients])
        axis.set_yticks(ticks)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.grid(axis="y", color="#dce2e8")
        axis.spines[["right", "top"]].set_visible(False)
        axis.legend(frameon=False, loc="best")
    fig.supxlabel(
        f"{count} HTTP-запросов · расширенный каталог · локальный ранжировщик", fontsize=10
    )
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def plot_comparison(before, after, stub, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle("Нагрузка на сервис «Персонажи»", fontsize=16, fontweight="bold")
    labels = ["До правки", "После правки", "С имитацией генерации"]
    colors = ["#a84b39", "#205ca3", "#467459"]
    stub_delay_ms = stub["generation_stub_ms"]
    for axis, title, select, reports in [
        (
            axes[0, 0],
            "p95 графа · Преступление и наказание",
            lambda row: row["scenarios"]["graph_crime"]["p95_ms"],
            (before, after),
        ),
        (
            axes[0, 1],
            "p95 карточки Сони",
            lambda row: row["scenarios"]["card_crime"]["p95_ms"],
            (before, after),
        ),
        (
            axes[1, 0],
            "Запросов в секунду",
            lambda row: row["requests_per_second"],
            (before, after, stub),
        ),
        (
            axes[1, 1],
            "p95 чата с имитацией генерации",
            lambda row: row["endpoints"]["ask"]["p95_ms"],
            (None, None, stub),
        ),
    ]:
        for report, label, color in zip(reports, labels, colors, strict=False):
            if report is None:
                continue
            levels = sorted(report["levels"], key=lambda row: row["concurrency"])
            axis.plot(
                [row["concurrency"] for row in levels],
                [select(row) for row in levels],
                label=label,
                color=color,
                marker="o",
                linewidth=2,
            )
        axis.set(title=title, xlabel="Параллельные клиенты", xscale="log")
        axis.set_xticks([1, 8, 32, 64], labels=["1", "8", "32", "64"])
        axis.grid(axis="y", color="#dce2e8")
        axis.spines[["right", "top"]].set_visible(False)
    for axis in axes[0]:
        axis.set(yscale="log", ylabel="мс (лог. шкала)")
        axis.legend(frameon=False)
    axes[1, 0].set(ylabel="запросов/с")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].set(ylabel="мс")
    axes[1, 1].axhline(5000, color="#a84b39", linestyle="--", label="Цель · 5 с")
    axes[1, 1].axhline(
        stub_delay_ms, color="#586575", linestyle=":", label=f"Имитация · {stub_delay_ms} мс"
    )
    axes[1, 1].legend(frameon=False)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "STUB"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.compare:
        before, stub = (json.loads(path.read_text(encoding="utf-8")) for path in args.compare)
        plot_comparison(before, report, stub, args.output)
    else:
        plot(report, args.output)


if __name__ == "__main__":
    main()
