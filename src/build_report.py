# -*- coding: utf-8 -*-
"""将图表以 base64 内嵌进报告模板，生成单文件 HTML 开题报告。"""
import argparse
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FIG = ROOT / "figures"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-url", default="https://gitee.com/your-account/pm25-warning-hk")
    parser.add_argument("--template", default=str(REPORT / "report_template.html"))
    parser.add_argument("--out", default=str(REPORT / "开题报告.html"))
    args = parser.parse_args()

    html = Path(args.template).read_text(encoding="utf-8")
    names = {
        1: "fig1_pm25_timeseries.png", 2: "fig2_monthly_box.png",
        3: "fig3_station_pm25.png", 4: "fig4_target_rate.png",
        5: "fig5_missingness.png", 6: "fig6_cams_vs_obs.png",
        7: "fig7_era5_vs_nasa.png", 8: "fig8_correlation.png",
        9: "fig9_model_comparison.png", 10: "fig10_roc_pr.png",
        11: "fig11_confusion.png", 12: "fig12_threshold.png",
        13: "fig13_feature_importance.png", 14: "fig14_ablation.png",
    }
    for idx, name in names.items():
        path = FIG / name
        if not path.exists():
            raise FileNotFoundError("缺少图表: %s" % path)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        html = html.replace("{{FIG%d}}" % idx, "data:image/png;base64," + data)
    html = html.replace("{{REPO_URL}}", args.repo_url)

    if "{{" in html:
        leftover = html[html.find("{{"):html.find("{{") + 50]
        raise RuntimeError("仍有未替换的占位符: %s" % leftover)

    out = Path(args.out)
    out.write_text(html, encoding="utf-8")
    print("报告已生成:", out, "大小 %.2f MB" % (out.stat().st_size / 1024 / 1024))


if __name__ == "__main__":
    main()
