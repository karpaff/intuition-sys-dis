"""Plot aggregate and scene-question latency from an expanded HTTP load report."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    plot(report, args.output)


if __name__ == "__main__":
    main()
