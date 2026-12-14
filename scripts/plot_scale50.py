"""Render the paired percentage-point changes as an offline SVG, using only Python's standard library."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "reports/scale50_evaluation"


def data(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf8"))


def effects():
    main = data("main")["results"]
    for key, title in [("banking77", "BANKING77 准确率"), ("clinc150", "CLINC150 准确率"),
                       ("goemotions", "GoEmotions 宏 F1"), ("goemotions_disagreement", "其中人工分歧题宏 F1")]:
        d = main[key]["paired"]
        yield title, d["delta"], *d["paired_95_ci"]
    for key, title in [("friends", "Friends 宏 F1"), ("emotionpush", "EmotionPush 宏 F1")]:
        d = data("vote_diagnostics")["post_hoc"][key]["macro_f1_50k_minus_delivered"]
        yield title, d["delta"], *d["paired_95_ci"]
    for key, title in [("massive", "MASSIVE"), ("clinc", "CLINC 历史复测"), ("bank", "银行众包")]:
        d = data("scope")["panels"][key]
        yield title, d["id_coverage_delta"], *d["paired_ci95"]


def render():
    ink, gray, teal, blue = "#142D42", "#4A6073", "#047567", "#265BAB"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="706" viewBox="0 0 1080 706">',
           '<title>50K 与交付模型的配对差，单位为百分点</title>',
           '<rect width="1080" height="706" fill="#FFFFFF"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" style="font-variant-numeric:tabular-nums">']

    def label(x, y, s, size=17, color=ink, bold=False, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{color}">{s}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def x(v):
        return 406 + v * 27

    label(34, 47, "50K 模型在哪些任务上有改善？", 28, ink, True)
    label(34, 81, "50K 减原交付模型，单位为百分点。点为同题差值，线为配对 95% 区间。", 17, gray)
    for tick in range(-4, 15, 2):
        line(x(tick), 125, x(tick), 633, "#849AAA" if tick == 0 else "#E2E9EF", 1.6 if tick == 0 else 1)
        label(x(tick), 117, str(tick), 15, gray, anchor="middle")
    label(880, 117, "差值", 15, gray, anchor="end")
    label(970, 117, "95% 区间", 15, gray, anchor="middle")
    specs = {0: ("同域主评测", 147), 4: ("新对话样本", 367), 6: ("拒答后范围内覆盖率", 493)}
    ys = [182, 226, 270, 314, 402, 446, 528, 572, 616]
    for i, (name, value, low, high) in enumerate(effects()):
        color = teal if i < 6 else blue
        if i in specs:
            title, top = specs[i]
            label(34, top, title, 16, color, True)
        y = ys[i]
        lo, mid, hi = low * 100, value * 100, high * 100
        assert -4 <= lo <= mid <= hi <= 14
        if lo <= 0 <= hi:
            color = gray
        label(34, y+6, name)
        line(x(lo), y, x(hi), y, color, 3)
        for pos in (lo, hi):
            line(x(pos), y-5, x(pos), y+5, color, 2)
        svg.append(f'<circle cx="{x(mid)}" cy="{y}" r="7" fill="{color}" stroke="white" stroke-width="2"/>')
        label(880, y+6, f"{mid:+.2f}", 18, color, True, "end")
        label(970, y+6, f"[{lo:.2f}, {hi:.2f}]", 16, gray, anchor="middle")
    line(34, 651, 1040, 651, "#CDD9E2")
    label(34, 683, "新对话为首次评测的 17,974 句。覆盖率按各模型独立锁定的阈值计算。银行众包的区间包含零。", 16, gray)
    svg.append("</g></svg>")
    (OUT / "paired_effects.svg").write_text("\n".join(svg), encoding="utf8")


if __name__ == "__main__":
    render()
