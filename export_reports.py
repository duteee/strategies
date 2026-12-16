"""Export the archived V2–V8 reports from saved outputs, without running notebook code."""
import hashlib
from pathlib import Path
import re

from nbconvert import HTMLExporter
import nbformat

ROOT = Path(__file__).resolve().parent

# Original report titles, image descriptions and reference SHA-256 values.
REPORTS = {
    2: (
        '异动币 5 分钟因子研究',
        ['2026 年两组入围账户累计收益与联合压力', '一百个验证候选在基准和压力场景下的回报', 'FIGHT 价格轨迹与入围策略的入场时点'],
        "e69d54277d369e6f5f96d44dab946f5856161fbdf3649c52d9491b2067969045",
    ),
    3: (
        'V3 异动之后，谁还能继续涨？',
        ['13 项模拟账户净收益的区块区间与联合压力', '时间卷积、跨所模型和离线 Q 的累计收益', 'FIGHT 的价格轨迹与时间卷积及离线 Q 的入场方向', '24 小时浅层树收益和剔除最大盈利后的敏感性'],
        "2ba392656b92eb441f17e3a2377a6ebe61024ab32c3da2abdb2209696c72a2bd",
    ),
    4: (
        'V4 启动与极端右尾研究',
        ['FIGHT 首次预警与成交时刻', '次日涨跌尾部与匹配基准', '12 项净收益与循环区块区间', '固定入场后的三条账户净收益曲线'],
        "479dbf95c1bbddb9e9d1d8be03ea0ec12e28b2f0214d52c0e21adb5da1b494d4",
    ),
    5: (
        'V5 提前识别与极端行情的方向',
        ['方向分组的极端行情发生率和条件上涨率', 'FIGHT 的首次成交与时序模型模拟进出', '两个复核期十二账户收益、压力和区间', '四个代表账户的累计净收益', '微观结构的同样本增量对照'],
        "5121fa9dec79436a9a3a7048e07aea80f37b4d389a807f2fe9cd2c52cea261d6",
    ),
    6: (
        'V6 做空能否改善异动策略',
        ['双向与单向账户在两段历史的收益与区间', '做空价差、资金费、费用及异常处罚归因', '共用原始信号的三个账户收益曲线'],
        "d60efc06c67e6b6d51ff7a3a99929f7c52281c17f085b23927be7a91f3afa731",
    ),
    7: (
        'V7 上涨衰竭与资金费时机',
        ['预计结算前后价格与等候做空贡献', '等待做空与衰竭空头避费的净额变动分解', '两段历史的净收益、压力情景与区间', '四个账户的日累计净收益'],
        "8efb07191ae261cb160b82bfd96b7d37c81b72dc6bb177d88cb0a2bbb5f262a9",
    ),
    8: (
        'V8 结算前，模型能判断该不该等吗？',
        ['预计付费的空单预测正负组实际增量', '两段历史的择时增益与区间', '提前平仓后最初十五分钟和其余时段的贡献'],
        "e3ffc092163de8c6095db8af2a635a8385b1389be7ccabef32be43500934007d",
    ),
}

CSS = """
<style>
body {margin:0 auto;background:#f2f4f6;color:#192f42;font-family:"Microsoft YaHei",sans-serif}
main {max-width:1080px;margin:22px auto;background:#fff;border-top:6px solid #127271;padding:25px 40px 54px}
.jp-RenderedHTMLCommon h1,.jp-RenderedHTMLCommon h2 {font-weight:700;color:#173856;line-height:1.42}
.jp-RenderedHTMLCommon h2 {margin-top:24px;padding-top:20px;border-top:1px solid #cad9df}
.jp-RenderedHTMLCommon p {font-size:15px;line-height:1.85}
.jp-RenderedHTMLCommon a {color:#0b706d}
.jp-RenderedHTMLCommon strong {color:#143c58}
.jp-RenderedHTMLCommon table.audit {width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
.jp-RenderedHTMLCommon table.audit td,.jp-RenderedHTMLCommon table.audit th {text-align:right;padding:7px;white-space:nowrap}
.jp-RenderedHTMLCommon table.audit th {color:white;background:#193b5a}
.jp-RenderedHTMLCommon table.audit td:first-child,.jp-RenderedHTMLCommon table.audit th:first-child {text-align:left}
.jp-OutputArea-output {overflow-x:auto}
.jp-OutputArea-output img {max-width:100%}
@media(max-width:760px){main{margin:0;padding:10px}body{padding:0}}
@media print{main{margin:0;padding:0}.jp-OutputArea{break-inside:avoid}}
</style>
"""


def render(version, notebook, exporter):
    title, descriptions, expected = REPORTS[version]
    book = nbformat.read(notebook, as_version=4)
    page, _ = exporter.from_notebook_node(book)
    page = re.sub(r"<script\b.*?</script\s*>", "", page, flags=re.S | re.I)
    page = re.sub(r'<link\b[^>]+(?:https?:)?//[^>]*>', "", page, flags=re.I)
    page = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", page)
    page = page.replace('lang="en"', 'lang="zh-CN"')
    css = CSS
    if version == 2:
        css = css.replace("12.5px", "13px").replace("padding:7px", "padding:8px")
    page = page.replace("</head>", css + "</head>")
    for description in descriptions:
        page = page.replace("No description has been provided for this image", description, 1)

    # The frozen Windows reports use CRLF even when exported on another OS.
    raw = page.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(
            f"{notebook.name} did not reproduce the archived HTML. "
            "Check notebook integrity and the nbconvert and nbformat versions."
        )
    return raw


def main():
    exporter = HTMLExporter(
        template_name="lab", exclude_input=True, exclude_input_prompt=True,
        exclude_output_prompt=True,
    )
    for version in REPORTS:
        folder = ROOT / f"v{version}"
        notebook = folder / f"Review_v{version}.ipynb"
        target = folder / f"Research_v{version}.html"
        raw = render(version, notebook, exporter)
        if target.exists():
            if target.read_bytes() != raw:
                raise FileExistsError(f"Refusing to overwrite a different report at {target}")
        else:
            with target.open("xb") as output:
                output.write(raw)
        print(f"Verified {target.name}")


if __name__ == "__main__":
    main()
