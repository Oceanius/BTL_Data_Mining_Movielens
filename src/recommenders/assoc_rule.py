"""Hệ khuyến nghị dựa trên luật kết hợp. Người phụ trách: D.

Ý tưởng:
    1. Mỗi user = một "giỏ" gồm các phim họ THÍCH (rating >= threshold).
    2. Khai phá tập phổ biến -> sinh luật {A, B} -> C -> lọc.
    3. Gợi ý cho user u: lấy các luật có vế trái ⊆ giỏ của u, đề xuất vế phải (phim chưa xem);
       điểm một phim = gộp (max/sum/mean) điểm các luật kích hoạt nó.
    4. Nếu không đủ k phim (không luật nào khớp) -> bổ sung từ `fallback` (Popularity) và ghi nhận.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import pandas as pd

from src import config
from src.recommenders.base import BaseRecommender
from src.rules import filter_rules, generate_rules, remove_redundant_rules


# -----------------------------------------------------------------------------
# Cầu nối với phần của C: dựng giao dịch và khai phá tập phổ biến
# -----------------------------------------------------------------------------
def build_transactions(train_df: pd.DataFrame, threshold: float = config.RELEVANT_THRESHOLD,
                       top_n: int | None = config.TOP_N_ITEMS) -> list:
    """Giao dịch = tập phim user thích. Ưu tiên hàm của C (transactions.py).

    Nếu C chưa cài xong (NotImplementedError) thì dùng bản dự phòng bên dưới (kết quả tương đương),
    để phần D chạy và test độc lập được. Khi C xong sẽ tự dùng hàm của C.
    """
    try:
        from src import transactions as T
        tx = T.build_user_transactions(train_df, threshold)
        return T.limit_to_top_items(tx, top_n) if top_n else tx
    except NotImplementedError:
        liked = train_df[train_df[config.COL_RATING] >= threshold]
        tx = [list(g) for _, g in liked.groupby(config.COL_USER)[config.COL_ITEM]]
        if top_n:
            top = set(pd.Series([i for t in tx for i in t]).value_counts().head(top_n).index)
            tx = [[i for i in t if i in top] for t in tx]
        return [t for t in tx if t]


def mine_frequent_itemsets(transactions: list, min_support: float, algo: str = "fpgrowth",
                           max_len: int | None = config.MAX_ITEMSET_LEN) -> pd.DataFrame:
    """Khai phá tập phổ biến (support, itemsets). Ưu tiên mining.py của C, dự phòng bằng mlxtend."""
    try:
        from src import mining, transactions as T
        onehot = T.to_onehot(transactions)
        fn = {"fpgrowth": mining.run_fpgrowth, "apriori": mining.run_apriori}[algo]
        return fn(onehot, min_support, max_len)
    except NotImplementedError:
        from mlxtend.frequent_patterns import apriori, fpgrowth
        from mlxtend.preprocessing import TransactionEncoder
        te = TransactionEncoder()
        onehot = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)
        fn = {"fpgrowth": fpgrowth, "apriori": apriori}[algo]
        return fn(onehot, min_support=min_support, use_colnames=True, max_len=max_len)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class AssocRuleRecommender(BaseRecommender):
    """Gợi ý bằng luật {phim đã thích} -> {phim mới}; fallback sang Popularity khi không luật nào khớp."""

    def __init__(self, min_support: float, min_conf: float, min_lift: float, algo: str = "fpgrowth",
                 agg: str = "max", threshold: float = config.RELEVANT_THRESHOLD, fallback=None,
                 score_by: str = "confidence", max_len: int = config.MAX_ITEMSET_LEN,
                 top_n_items: int | None = config.TOP_N_ITEMS):
        """agg: cách gộp điểm luật ("max", "sum", "mean"); fallback là một BaseRecommender.

        score_by    : điểm của MỖI luật: "confidence" | "lift" | "conf_x_lift".
        max_len     : độ dài tối đa tập phổ biến (vế trái tối đa max_len-1 phim).
        top_n_items : chỉ khai phá trên N phim phổ biến nhất (None = tất cả).
        """
        assert agg in ("max", "sum", "mean"), "agg phải là max/sum/mean"
        assert score_by in ("confidence", "lift", "conf_x_lift")
        assert algo in ("fpgrowth", "apriori")
        super().__init__()          # tạo user_seen_, fallback_users_ (evaluation.fallback_rate cần)
        self.no_rule_users_: set[int] = set()   # user không nhận được gợi ý nào từ luật
        self.rule_rec_counts_: dict[int, int] = {}
        self.min_support, self.min_conf, self.min_lift = min_support, min_conf, min_lift
        self.algo, self.agg, self.threshold, self.fallback = algo, agg, threshold, fallback
        self.score_by, self.max_len, self.top_n_items = score_by, max_len, top_n_items
        self.rules = None
        self.freq = None
        self._n_calls = 0
        self._n_fallback = 0

    # ------------------------------------------------------------------ huấn luyện
    def fit(self, train_df: pd.DataFrame) -> "AssocRuleRecommender":
        """Dựng transactions từ train, khai phá itemsets, sinh luật, lọc; đồng thời fit fallback."""
        u, i, r = config.COL_USER, config.COL_ITEM, config.COL_RATING
        self._seen = {k: frozenset(g) for k, g in train_df.groupby(u)[i]}
        self._liked = {k: frozenset(g[i]) for k, g in train_df[train_df[r] >= self.threshold].groupby(u)}

        tx = build_transactions(train_df, self.threshold, self.top_n_items)
        self.freq = mine_frequent_itemsets(tx, self.min_support, self.algo, self.max_len)
        rules = generate_rules(self.freq, "confidence", self.min_conf, n_transactions=len(tx))
        rules = filter_rules(rules, self.min_conf, self.min_lift,
                             max_antecedent_len=self.max_len - 1, single_consequent=True)
        self.rules = remove_redundant_rules(rules)

        # Chỉ mục: phim -> các luật có phim đó ở vế trái (khỏi duyệt toàn bộ luật mỗi lần gợi ý)
        self._ant = list(self.rules["antecedents"])
        self._cons = [next(iter(c)) for c in self.rules["consequents"]]      # vế phải đúng 1 phim
        self._w = self._rule_scores()
        self._index = defaultdict(list)
        for rid, ant in enumerate(self._ant):
            for item in ant:
                self._index[item].append(rid)

        self._n_calls = self._n_fallback = 0
        self.fallback_users_, self.no_rule_users_ = set(), set()
        self.rule_rec_counts_: dict[int, int] = {}   # số gợi ý đến từ luật của từng user (lần gọi gần nhất)
        if self.fallback is not None:
            self.fallback.fit(train_df)
        return self

    def _rule_scores(self) -> list:
        c, l = self.rules["confidence"], self.rules["lift"]
        s = {"confidence": c, "lift": l, "conf_x_lift": c * l}[self.score_by]
        return [float(x) for x in s]

    # ------------------------------------------------------------------ tra cứu luật
    def get_seen(self, user_id: int) -> set:
        """Tập phim user đã xem trong train."""
        return set(self._seen.get(user_id, ()))

    def get_liked_items(self, user_id: int) -> set:
        """Tập phim user thích trong train (rating >= threshold)."""
        return set(self._liked.get(user_id, ()))

    def match_rules(self, liked_items: set) -> list:
        """Tìm luật có antecedent là tập con của liked_items. Trả về danh sách chỉ số luật.

        Đếm số phim của giỏ trúng vế trái từng luật; luật khớp khi số trúng == độ dài vế trái.
        """
        hits = Counter(rid for it in liked_items for rid in self._index.get(it, ()))
        return [rid for rid, h in hits.items() if h == len(self._ant[rid])]

    def _score(self, liked: set, seen: set) -> dict:
        per_item = defaultdict(list)
        for rid in self.match_rules(liked):
            c = self._cons[rid]
            if c not in seen:
                per_item[c].append(self._w[rid])
        agg = {"max": max, "sum": sum, "mean": lambda v: sum(v) / len(v)}[self.agg]
        return {c: agg(v) for c, v in per_item.items()}

    def score_items(self, user_id: int) -> dict:
        """Với mỗi luật khớp, cộng/lấy max điểm (confidence hoặc lift) cho consequent.

        Trả về {movie_id: điểm} chỉ cho các phim được luật đề xuất và user chưa xem
        (Hybrid coi phim vắng mặt là 0 điểm).
        """
        return self._score(self.get_liked_items(user_id), self.get_seen(user_id))

    # ------------------------------------------------------------------ gợi ý
    @staticmethod
    def _rank(scores: dict, k: int) -> list:
        # điểm giảm dần; hòa thì theo movie_id để kết quả tái lập được
        return [m for m, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]]

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Xếp hạng theo điểm, loại phim đã xem; thiếu thì bổ sung từ fallback và ghi nhận."""
        seen = self.get_seen(user_id) if exclude_seen else set()
        recs = self._rank(self._score(self.get_liked_items(user_id), seen), k)
        self._n_calls += 1
        self.rule_rec_counts_[user_id] = len(recs)
        if not recs:
            self.no_rule_users_.add(user_id)        # dùng tính user coverage của luật
        if len(recs) < k and self.fallback is not None:
            self._n_fallback += 1
            self.fallback_users_.add(user_id)      # evaluation.fallback_rate đọc tập này
            have = set(recs)
            for m in self.fallback.recommend(user_id, k + len(have), exclude_seen=exclude_seen):
                if len(recs) >= k:
                    break
                if m not in have:
                    recs.append(m); have.add(m)
        return recs

    def recommend_from_items(self, liked_items: list, k: int = 10) -> list:
        """Gợi ý cho user mới từ danh sách phim họ chọn (demo)."""
        liked = set(liked_items)
        recs = self._rank(self._score(liked, liked), k)
        if len(recs) < k and self.fallback is not None:
            have = set(recs) | liked
            for m in self.fallback.top_movies(k + len(have)):
                if len(recs) >= k:
                    break
                if m not in have:
                    recs.append(m); have.add(m)
        return recs

    def explain(self, user_id: int, movie_id: int) -> list:
        """Trả về các luật dẫn đến gợi ý (giải thích "vì bạn đã thích ...").

        Mỗi phần tử: {"antecedents": [movie_id...], "confidence", "lift", "support"}; xếp theo lift giảm dần.
        """
        return self.explain_items(self.get_liked_items(user_id), movie_id)

    def explain_items(self, liked_items, movie_id: int) -> list:
        """Như explain() nhưng nhận trực tiếp danh sách phim đã thích (dùng cho user mới trong demo)."""
        out = []
        for rid in self.match_rules(set(liked_items)):
            if self._cons[rid] == movie_id:
                row = self.rules.iloc[rid]
                out.append({"antecedents": sorted(self._ant[rid]), "confidence": float(row["confidence"]),
                            "lift": float(row["lift"]), "support": float(row["support"])})
        return sorted(out, key=lambda d: -d["lift"])

    def fallback_rate(self) -> float:
        """Tỉ lệ lần gọi recommend phải dùng fallback."""
        return self._n_fallback / self._n_calls if self._n_calls else 0.0