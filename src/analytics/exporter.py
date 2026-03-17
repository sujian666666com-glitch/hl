"""Report export functionality."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from analytics.stats import StatisticsAggregator, TrackStats
from config import AnalyticsConfig, get_config
from logging_config import get_logger

logger = get_logger(__name__)


class ReportExporter:
    """
    Export statistics and reports in various formats.

    Supports:
    - JSON: Raw events and statistics
    - CSV: Tabular statistics
    - HTML: Interactive charts (using Plotly)
    - PDF: Static reports (requires weasyprint)
    """

    def __init__(self, config: Optional[AnalyticsConfig] = None):
        """
        Initialize report exporter.

        Args:
            config: Analytics configuration
        """
        self.config = config or get_config().analytics
        self.export_dir = Path(self.config.export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)

    def export_json(
        self,
        aggregator: StatisticsAggregator,
        filename: Optional[str] = None,
    ) -> Path:
        """
        Export statistics as JSON.

        Args:
            aggregator: Statistics aggregator
            filename: Optional filename

        Returns:
            Path to exported file
        """
        filename = filename or f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = self.export_dir / filename

        data = {
            "metadata": {
                "export_time": datetime.now().isoformat(),
                "fps": aggregator.fps,
                "session_start": aggregator.start_time,
            },
            "global_stats": aggregator.get_global_stats(),
            "events": aggregator.export_events(),
            "tracks": {
                str(tid): {
                    "track_id": stats.track_id,
                    "first_seen": stats.first_seen,
                    "last_seen": stats.last_seen,
                    "total_duration": stats.total_duration,
                    "action_durations": dict(stats.action_durations),
                    "repetition_counts": dict(stats.repetition_counts),
                    "action_percentages": stats.get_action_percentages(),
                }
                for tid, stats in aggregator.track_stats.items()
            },
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported JSON report to {filepath}")
        return filepath

    def export_csv(
        self,
        aggregator: StatisticsAggregator,
        filename: Optional[str] = None,
    ) -> Path:
        """
        Export statistics as CSV.

        Args:
            aggregator: Statistics aggregator
            filename: Optional filename

        Returns:
            Path to exported file
        """
        import csv

        filename = filename or f"stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = self.export_dir / filename

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # Header
            writer.writerow([
                "track_id", "action", "duration_sec", "percentage",
                "repetition_count", "first_seen", "last_seen"
            ])

            # Data
            for tid, stats in aggregator.track_stats.items():
                percentages = stats.get_action_percentages()
                for action, duration in stats.action_durations.items():
                    writer.writerow([
                        tid,
                        action,
                        f"{duration:.2f}",
                        f"{percentages.get(action, 0):.1f}",
                        stats.repetition_counts.get(action, 0),
                        f"{stats.first_seen:.2f}",
                        f"{stats.last_seen:.2f}",
                    ])

        logger.info(f"Exported CSV report to {filepath}")
        return filepath

    def export_html(
        self,
        aggregator: StatisticsAggregator,
        title: str = "Action Recognition Report",
        filename: Optional[str] = None,
    ) -> Path:
        """
        Export interactive HTML report with Plotly charts.

        Args:
            aggregator: Statistics aggregator
            title: Report title
            filename: Optional filename

        Returns:
            Path to exported file
        """
        filename = filename or f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        filepath = self.export_dir / filename

        # Generate charts
        charts_html = self._generate_charts_html(aggregator)

        # Generate HTML content
        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1, h2 {{
            color: #333;
        }}
        .summary-cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }}
        .card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .card h3 {{
            margin: 0 0 10px 0;
            color: #666;
            font-size: 14px;
        }}
        .card .value {{
            font-size: 28px;
            font-weight: bold;
            color: #333;
        }}
        .chart-container {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #f8f9fa;
            font-weight: 600;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    {self._generate_summary_cards_html(aggregator)}

    {charts_html}

    {self._generate_table_html(aggregator)}

</body>
</html>"""

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"Exported HTML report to {filepath}")
        return filepath

    def _generate_summary_cards_html(self, aggregator: StatisticsAggregator) -> str:
        """Generate summary cards HTML."""
        global_stats = aggregator.get_global_stats()
        total_duration = sum(global_stats["action_durations"].values())
        total_reps = sum(global_stats["action_repetitions"].values())

        return f"""
    <div class="summary-cards">
        <div class="card">
            <h3>总人数</h3>
            <div class="value">{global_stats['total_tracks']}</div>
        </div>
        <div class="card">
            <h3>总时长</h3>
            <div class="value">{total_duration:.1f}秒</div>
        </div>
        <div class="card">
            <h3>动作事件</h3>
            <div class="value">{global_stats['total_events']}</div>
        </div>
        <div class="card">
            <h3>重复次数</h3>
            <div class="value">{total_reps}</div>
        </div>
    </div>"""

    def _generate_charts_html(self, aggregator: StatisticsAggregator) -> str:
        """Generate Plotly charts HTML."""
        global_stats = aggregator.get_global_stats()

        # Action distribution pie chart
        action_data = global_stats["action_durations"]
        if action_data:
            pie_chart = f"""
    <div class="chart-container">
        <h2>动作分布</h2>
        <div id="pie-chart"></div>
        <script>
            var data = [{{
                values: {list(action_data.values())},
                labels: {list(action_data.keys())},
                type: 'pie',
                hole: 0.4,
                marker: {{
                    colors: ['#4CAF50', '#F44336', '#FF9800', '#2196F3', '#9C27B0', '#00BCD4', '#FF5722', '#795548']
                }}
            }}];
            var layout = {{
                showlegend: true,
                height: 400
            }};
            Plotly.newPlot('pie-chart', data, layout);
        </script>
    </div>"""
        else:
            pie_chart = ""

        # Repetition bar chart
        rep_data = global_stats["action_repetitions"]
        if rep_data:
            bar_chart = f"""
    <div class="chart-container">
        <h2>重复次数统计</h2>
        <div id="bar-chart"></div>
        <script>
            var data = [{{
                x: {list(rep_data.keys())},
                y: {list(rep_data.values())},
                type: 'bar',
                marker: {{
                    color: ['#2196F3', '#00BCD4', '#4CAF50', '#9C27B0', '#FF9800']
                }}
            }}];
            var layout = {{
                xaxis: {{ title: '动作类型' }},
                yaxis: {{ title: '次数' }},
                height: 400
            }};
            Plotly.newPlot('bar-chart', data, layout);
        </script>
    </div>"""
        else:
            bar_chart = ""

        return pie_chart + bar_chart

    def _generate_table_html(self, aggregator: StatisticsAggregator) -> str:
        """Generate statistics table HTML."""
        rows = []
        for tid, stats in aggregator.track_stats.items():
            percentages = stats.get_action_percentages()
            for action, duration in stats.action_durations.items():
                rows.append(f"""
                <tr>
                    <td>{tid}</td>
                    <td>{action}</td>
                    <td>{duration:.1f}</td>
                    <td>{percentages.get(action, 0):.1f}%</td>
                    <td>{stats.repetition_counts.get(action, 0)}</td>
                </tr>""")

        if not rows:
            return ""

        return f"""
    <div class="chart-container">
        <h2>详细统计</h2>
        <table>
            <thead>
                <tr>
                    <th>人员ID</th>
                    <th>动作</th>
                    <th>时长(秒)</th>
                    <th>占比</th>
                    <th>重复次数</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </div>"""

    def export_pdf(
        self,
        aggregator: StatisticsAggregator,
        title: str = "Action Recognition Report",
        filename: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Export PDF report (requires weasyprint).

        Args:
            aggregator: Statistics aggregator
            title: Report title
            filename: Optional filename

        Returns:
            Path to exported file, or None if weasyprint not available
        """
        try:
            from weasyprint import HTML

            # First generate HTML
            html_path = self.export_html(aggregator, title, filename.replace(".pdf", ".html") if filename else None)

            # Convert to PDF
            filename = filename or f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            pdf_path = self.export_dir / filename

            HTML(str(html_path)).write_pdf(str(pdf_path))

            logger.info(f"Exported PDF report to {pdf_path}")
            return pdf_path

        except ImportError:
            logger.warning("weasyprint not available, skipping PDF export")
            return None

    def export_all(
        self,
        aggregator: StatisticsAggregator,
        formats: Optional[List[str]] = None,
        base_filename: Optional[str] = None,
    ) -> Dict[str, Path]:
        """
        Export in multiple formats.

        Args:
            aggregator: Statistics aggregator
            formats: List of formats ("json", "csv", "html", "pdf")
            base_filename: Base filename without extension

        Returns:
            Dict of format -> file path
        """
        formats = formats or ["json", "csv", "html"]
        results = {}

        base = base_filename or f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        if "json" in formats:
            results["json"] = self.export_json(aggregator, f"{base}.json")
        if "csv" in formats:
            results["csv"] = self.export_csv(aggregator, f"{base}.csv")
        if "html" in formats:
            results["html"] = self.export_html(aggregator, filename=f"{base}.html")
        if "pdf" in formats:
            pdf_path = self.export_pdf(aggregator, filename=f"{base}.pdf")
            if pdf_path:
                results["pdf"] = pdf_path

        return results