"""Bước 6: Sinh và phân tích luật kết hợp. Người phụ trách: D.

Vị trí trong pipeline:
    C: transactions.py + mining.py  ->  bảng tập phổ biến `freq` (cột: support, itemsets)
    D: rules.py (file này)          ->  bảng luật `rules`  (A -> C)
    D: recommenders/assoc_rule.py   ->  dùng luật để gợi ý phim

Quy ước bảng luật (giữ đúng tên cột của mlxtend để mọi người dùng chung):
    antecedents, consequents          frozenset các movie_id
    antecedent support, consequent support, support
    confidence, lift, leverage, conviction, zhangs_metric
    antecedent_len, consequent_len    (do add_metrics thêm)

Ý nghĩa các độ đo (dùng cho báo cáo mục 3.2):
    support(A->C)    = P(A ∪ C)                      mức phổ biến của luật
    confidence(A->C) = P(C | A) = sup(A∪C) / sup(A)  độ tin cậy
    lift(A->C)       = confidence / sup(C)           >1 tương quan dương, =1 độc lập, <1 tương quan âm
    leverage(A->C)   = sup(A∪C) - sup(A)·sup(C)      chênh lệch so với kỳ vọng nếu độc lập
    conviction(A->C) = (1 - sup(C)) / (1 - conf)     luật "sai" ít hơn bao nhiêu lần so với ngẫu nhiên
    zhang            = (sup(A∪C) - sup(A)sup(C)) / max(sup(A∪C)(1-sup(A)), sup(A)(sup(C)-sup(A∪C)))
"""
from __future__ import annotations

import inspect
import itertools
import re

import numpy as np
import pandas as pd

from src import config

# Lưới ngưỡng mặc định cho sensitivity analysis (A có thể chuyển vào config.py nếu muốn tập trung tham số)
SENS_CONFS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SENS_LIFTS = [1.0, 1.2, 1.5, 2.0, 3.0]

_RULE_COLS = ["antecedents", "consequents", "antecedent support", "consequent support",
              "support", "confidence", "lift", "leverage", "conviction", "zhangs_metric"]


# =============================================================================
# 1. SINH LUẬT & ĐỘ ĐO
# =============================================================================
def _scratch_rules(freq: pd.DataFrame, metric: str, min_threshold: float) -> pd.DataFrame:
    """Bản dự phòng khi mlxtend lỗi/đổi API: tự sinh luật từ bảng tập phổ biến.

    Với mỗi tập phổ biến I (>=2 phim) và mỗi tập con khác rỗng C ⊂ I: luật (I\\C) -> C.
    Support của vế trái/phải tra trong chính bảng `freq` (tính chất Apriori đảm bảo có đủ).
    """
    sup = {frozenset(i): float(s) for i, s in zip(freq["itemsets"], freq["support"])}
    rows = []
    for itemset, s_ac in sup.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for cons in itertools.combinations(itemset, r):
                cons = frozenset(cons)
                ant = itemset - cons
                if ant in sup and cons in sup:
                    rows.append((ant, cons, sup[ant], sup[cons], s_ac))
    df = pd.DataFrame(rows, columns=["antecedents", "consequents", "antecedent support",
                                     "consequent support", "support"])
    df["confidence"] = df["support"] / df["antecedent support"]
    df = add_metrics(df)
    return df[df[metric] >= min_threshold].reset_index(drop=True)


def generate_rules(freq: pd.DataFrame, metric: str = "confidence", min_threshold: float = 0.6,
                   n_transactions: int | None = None) -> pd.DataFrame:
    """Bọc mlxtend association_rules để sinh luật từ tập phổ biến.

    freq           : DataFrame (support, itemsets) do C cung cấp.
    metric/min_threshold : độ đo và ngưỡng tối thiểu để giữ luật (mặc định confidence >= 0.6).
    n_transactions : số giao dịch gốc (mlxtend >= 0.23 có tham số num_itemsets, chỉ ảnh hưởng
                     vài độ đo phụ như representativity). Không bắt buộc.
    Trả về DataFrame luật đã qua add_metrics; rỗng nếu không có luật nào.
    Nếu mlxtend gặp lỗi (đổi phiên bản) sẽ tự chuyển sang bản tự cài `_scratch_rules`.
    """
    if freq is None or len(freq) == 0 or (freq["itemsets"].map(len) >= 2).sum() == 0:
        return pd.DataFrame(columns=_RULE_COLS + ["antecedent_len", "consequent_len"])
    freq = freq.copy()
    freq["itemsets"] = freq["itemsets"].map(frozenset)
    try:
        from mlxtend.frequent_patterns import association_rules
        kwargs = dict(metric=metric, min_threshold=min_threshold)
        if "num_itemsets" in inspect.signature(association_rules).parameters:
            kwargs["num_itemsets"] = n_transactions or 1
        rules = association_rules(freq, **kwargs)
        rules = rules[[c for c in _RULE_COLS if c in rules.columns]]
    except Exception:                       # pragma: no cover - dự phòng theo phiên bản mlxtend
        rules = _scratch_rules(freq, metric, min_threshold)
    return add_metrics(rules).reset_index(drop=True)


def add_metrics(rules: pd.DataFrame) -> pd.DataFrame:
    """Thêm lift, leverage, conviction, zhangs_metric, độ dài antecedent/consequent (nếu chưa có).

    Tính từ 3 cột gốc: antecedent support (sA), consequent support (sC), support (sAC),
    nên có thể gọi lại nhiều lần mà không đổi kết quả (idempotent).
    """
    r = rules.copy()
    if r.empty:
        for c in ("antecedent_len", "consequent_len"):
            r[c] = pd.Series(dtype=int)
        return r
    sA, sC, sAC = r["antecedent support"], r["consequent support"], r["support"]
    if "confidence" not in r:
        r["confidence"] = sAC / sA
    conf = r["confidence"]
    if "lift" not in r:
        r["lift"] = conf / sC
    if "leverage" not in r:
        r["leverage"] = sAC - sA * sC
    if "conviction" not in r:
        with np.errstate(divide="ignore", invalid="ignore"):
            r["conviction"] = np.where(conf < 1, (1 - sC) / (1 - conf), np.inf)
    if "zhangs_metric" not in r:
        denom = np.maximum(sAC * (1 - sA), sA * (sC - sAC))
        with np.errstate(divide="ignore", invalid="ignore"):
            r["zhangs_metric"] = np.where(denom > 0, (sAC - sA * sC) / denom, 0.0)
    r["antecedent_len"] = r["antecedents"].map(len)
    r["consequent_len"] = r["consequents"].map(len)
    return r


# =============================================================================
# 2. LỌC & BỎ LUẬT DƯ THỪA
# =============================================================================
def filter_rules(rules: pd.DataFrame, min_conf: float, min_lift: float,
                 max_antecedent_len: int | None = None, single_consequent: bool = True) -> pd.DataFrame:
    """Lọc luật theo ngưỡng; tùy chọn chỉ giữ luật có 1 phim ở vế phải.

    single_consequent=True vì hệ khuyến nghị chỉ cần "biết các phim này -> gợi ý 1 phim".
    """
    if rules.empty:
        return rules.copy()
    if "antecedent_len" not in rules:
        rules = add_metrics(rules)
    m = (rules["confidence"] >= min_conf) & (rules["lift"] >= min_lift)
    if max_antecedent_len is not None:
        m &= rules["antecedent_len"] <= max_antecedent_len
    if single_consequent:
        m &= rules["consequent_len"] == 1
    return rules[m].reset_index(drop=True)


def remove_redundant_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Bỏ luật dư thừa: cùng consequent, antecedent dài hơn nhưng confidence không tăng.

    Luật X -> c là dư thừa nếu có luật đơn giản hơn X' -> c với X' ⊂ X (thật sự nhỏ hơn)
    và confidence(X' -> c) >= confidence(X -> c): thêm phim vào vế trái không làm luật
    chắc chắn hơn, nên không mang thêm thông tin.
    """
    if rules.empty:
        return rules.copy()
    ants, cons = rules["antecedents"].tolist(), rules["consequents"].tolist()
    confs = rules["confidence"].tolist()
    # Tra trực tiếp các tập con của vế trái (vế trái ngắn nên ít tập con), khỏi so mọi cặp luật
    conf_of = dict(zip(zip(ants, cons), confs))
    keep = [
        not any(conf_of.get((frozenset(sub), c), -np.inf) >= conf - 1e-12
                for r in range(1, len(ant)) for sub in itertools.combinations(ant, r))
        for ant, c, conf in zip(ants, cons, confs)
    ]
    return rules[keep].reset_index(drop=True)


def top_rules(rules: pd.DataFrame, by: str = "lift", n: int = 20) -> pd.DataFrame:
    """Lấy n luật đứng đầu theo tiêu chí (lift, confidence, leverage...). Hòa điểm thì xét confidence."""
    if rules.empty:
        return rules.copy()
    sort_cols = [by] if by == "confidence" else [by, "confidence"]
    return rules.sort_values(sort_cols, ascending=False).head(n).reset_index(drop=True)


# =============================================================================
# 3. DIỄN GIẢI: TÊN PHIM, FRANCHISE, LUẬT BẤT NGỜ
# =============================================================================
def _title_map(movies: pd.DataFrame) -> dict:
    return dict(zip(movies[config.COL_ITEM], movies[config.COL_TITLE]))


def _short_title(title: str) -> str:
    """'Toy Story (1995)' -> 'Toy Story'; đưa mạo từ ra đầu: 'Matrix, The (1999)' -> 'The Matrix'."""
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", str(title)).strip()
    m = re.match(r"^(.*), (The|A|An)$", t)
    return f"{m.group(2)} {m.group(1)}" if m else t


def rules_to_readable(rules: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Hiển thị luật dạng "{Toy Story, Aladdin} -> {Lion King}" thay vì ID.

    Thêm 3 cột: antecedents_str, consequents_str, rule (chuỗi đầy đủ). Giữ nguyên các cột còn lại.
    """
    id2t = _title_map(movies)
    fmt = lambda s: "{" + ", ".join(_short_title(id2t.get(i, i)) for i in sorted(s)) + "}"
    out = rules.copy()
    out["antecedents_str"] = out["antecedents"].map(fmt)
    out["consequents_str"] = out["consequents"].map(fmt)
    out["rule"] = out["antecedents_str"] + " -> " + out["consequents_str"]
    return out


# Từ điển franchise: tên -> regex khớp với tiêu đề đã rút gọn (không phân biệt hoa thường).
# Dùng để bắt các phim phần sau không chứa tên series (vd. "Return of the Jedi" thuộc Star Wars).
FRANCHISE_PATTERNS = {
    "Star Wars": r"star wars|empire strikes back|return of the jedi|phantom menace|attack of the clones|revenge of the sith|rogue one|force awakens",
    "Indiana Jones": r"indiana jones|raiders of the lost ark",
    "Lord of the Rings / Hobbit": r"lord of the rings|hobbit",
    "Harry Potter": r"harry potter",
    "The Matrix": r"^the matrix",
    "Toy Story": r"toy story",
    "Batman": r"batman|dark knight",
    "The Godfather": r"godfather",
    "Back to the Future": r"back to the future",
    "Jurassic Park": r"jurassic park|lost world: jurassic|jurassic world",
    "Pirates of the Caribbean": r"pirates of the caribbean",
    "X-Men": r"x-men|x2|wolverine",
    "Spider-Man": r"spider-man",
    "Terminator": r"terminator",
    "Alien": r"^alien[s3]?\b|^alien\b|alien resurrection",
    "Mission: Impossible": r"mission: impossible",
    "Shrek": r"^shrek",
    "Ice Age": r"^ice age",
    "Austin Powers": r"austin powers",
    "Die Hard": r"die hard",
    "Lethal Weapon": r"lethal weapon",
    "Star Trek": r"star trek",
    "Men in Black": r"men in black",
    "Bourne": r"bourne",
    "Ocean's": r"ocean's",
    "Kill Bill": r"kill bill",
    "Hunger Games": r"hunger games",
    "Rocky": r"^rocky\b",
    "Rambo": r"rambo|first blood",
    "Pixar/Disney sequel": r"^(finding nemo|finding dory)",
    "Fast & Furious": r"fast (and|&) (the )?furious|furious 7",
    "Ghostbusters": r"ghostbusters",
    "James Bond": r"james bond|goldfinger|goldeneye|casino royale|skyfall|thunderball|moonraker|octopussy|dr\. no|live and let die",
    "Despicable Me": r"despicable me|minions",
    "Monsters Inc.": r"monsters,? inc|monsters university",
    "The Incredibles": r"incredibles",
}
_STOP = {"the", "a", "an", "of", "and", "in", "to", "for", "on", "at", "my", "i"}


def _movie_franchise(title: str) -> str | None:
    """Tên franchise của một phim hoặc None.

    Bước 1: khớp từ điển FRANCHISE_PATTERNS. Bước 2 (tự động): nếu tiêu đề có dạng
    "<Tên series> <phần tiếp>" thì lấy cụm "Tên series" làm khóa, xem _auto_key.
    """
    t = _short_title(title).lower()
    for name, pat in FRANCHISE_PATTERNS.items():
        if re.search(pat, t):
            return name
    return None


def _auto_key(title: str) -> str:
    """Khóa tự động: bỏ phần sau ':' / ' - ', bỏ số thứ tự/ chữ số La Mã cuối. 'Shrek 2' -> 'shrek'."""
    t = _short_title(title).lower()
    t = re.split(r":| - ", t)[0]
    t = re.sub(r"\b(part )?(ii|iii|iv|v|vi|vii|viii|ix|x|\d+)\b$", "", t).strip()
    return t


def group_rules_by_franchise(rules: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Gắn nhãn luật "cùng franchise" (Star Wars, LOTR...) bằng cách so khớp tên phim.

    Thêm cột:
        franchise        tên franchise chung của mọi phim trong luật (None nếu không có)
        same_franchise   True nếu TẤT CẢ phim ở vế trái và vế phải cùng một franchise
    Cách nhận diện: (1) từ điển FRANCHISE_PATTERNS; (2) tự động - các phim có chung khóa
    tiêu đề (vd 'Shrek', 'Shrek 2' cùng khóa 'shrek') và khóa này xuất hiện ở >= 2 phim.
    Đây là heuristic dựa trên tên; có thể sót/ nhầm vài trường hợp, nên báo cáo nêu rõ hạn chế.
    """
    id2t = _title_map(movies)
    keys = {i: _auto_key(t) for i, t in id2t.items()}
    cnt = pd.Series(keys).value_counts()
    lab = {}
    for i, t in id2t.items():
        f = _movie_franchise(t)
        if f is None and keys[i] and cnt.get(keys[i], 0) >= 2 and not (set(keys[i].split()) <= _STOP):
            f = "~" + keys[i]
        lab[i] = f

    def tag(row):
        fs = {lab.get(i) for i in set(row["antecedents"]) | set(row["consequents"])}
        return fs.pop() if len(fs) == 1 and None not in fs else None

    out = rules.copy()
    out["franchise"] = out.apply(tag, axis=1) if len(out) else pd.Series(dtype=object)
    out["same_franchise"] = out["franchise"].notna()
    return out


def _genres_of(movies: pd.DataFrame) -> dict:
    """{movie_id: set thể loại}; dùng cột genre_list (B) nếu có, ngược lại tách cột genres theo '|'."""
    if "genre_list" in movies:
        return {i: set(g) for i, g in zip(movies[config.COL_ITEM], movies["genre_list"])}
    return {i: set(str(g).split("|")) - {"(no genres listed)"}
            for i, g in zip(movies[config.COL_ITEM], movies[config.COL_GENRES])}


def find_surprising_rules(rules: pd.DataFrame, movies: pd.DataFrame, n: int = 20,
                          min_support: float | None = None, min_lift: float = 1.5,
                          max_genre_overlap: float = 0.25) -> pd.DataFrame:
    """Lọc luật lift cao, support đủ lớn và không cùng franchise/thể loại.

    min_support       : mặc định = trung vị support của tập luật (loại luật hiếm, dễ ngẫu nhiên).
    min_lift          : ngưỡng lift tối thiểu.
    max_genre_overlap : độ chồng thể loại tối đa (Jaccard giữa thể loại vế trái và vế phải);
                        0 = hoàn toàn khác thể loại. Thêm cột genre_overlap để người dùng tự xem.
    Kết quả sắp xếp theo lift giảm dần, lấy n luật.
    """
    if rules.empty:
        return rules.copy()
    g = _genres_of(movies)
    r = rules if "same_franchise" in rules else group_rules_by_franchise(rules, movies)
    if min_support is None:
        min_support = float(r["support"].median())

    def overlap(row):
        a = set().union(*[g.get(i, set()) for i in row["antecedents"]])
        c = set().union(*[g.get(i, set()) for i in row["consequents"]])
        return len(a & c) / len(a | c) if (a | c) else 0.0

    r = r.assign(genre_overlap=r.apply(overlap, axis=1))
    m = (~r["same_franchise"]) & (r["lift"] >= min_lift) & (r["support"] >= min_support) \
        & (r["genre_overlap"] <= max_genre_overlap)
    return top_rules(r[m], by="lift", n=n)


# =============================================================================
# 4. THỐNG KÊ, SENSITIVITY, TRA CỨU CHO RECOMMENDER
# =============================================================================
def rule_summary_stats(rules: pd.DataFrame) -> pd.DataFrame:
    """Thống kê phân bố support, confidence, lift (+ leverage, conviction, độ dài vế trái) của tập luật."""
    if rules.empty:
        return pd.DataFrame()
    cols = [c for c in ["support", "confidence", "lift", "leverage", "conviction", "antecedent_len"]
            if c in rules]
    d = rules[cols].replace(np.inf, np.nan)          # conviction = inf khi confidence = 1
    s = d.describe(percentiles=[.25, .5, .75, .9]).T
    s["n_rules"] = len(rules)
    return s


def sensitivity_analysis(freq: pd.DataFrame, confs: list, lifts: list,
                         single_consequent: bool = True) -> pd.DataFrame:
    """Số luật thu được khi thay đổi min_conf và min_lift (bảng cho báo cáo).

    Hàng = min_conf, cột = min_lift. Sinh luật một lần với ngưỡng confidence thấp nhất
    rồi lọc dần để khỏi sinh lại nhiều lần.
    """
    base = generate_rules(freq, "confidence", min(confs))
    tab = pd.DataFrame(
        [[len(filter_rules(base, c, l, single_consequent=single_consequent)) for l in lifts] for c in confs],
        index=pd.Index(confs, name="min_conf"), columns=pd.Index(lifts, name="min_lift"))
    return tab


def rules_for_items(rules: pd.DataFrame, items: set) -> pd.DataFrame:
    """Trả về các luật có antecedent là tập con của items (dùng cho recommender và demo)."""
    if rules.empty:
        return rules.copy()
    items = frozenset(items)
    return rules[rules["antecedents"].map(lambda a: a <= items)].reset_index(drop=True)