"""Hệ khuyến nghị dựa trên luật kết hợp. Người phụ trách: D.

Ý tưởng:
    1. Mỗi user = một "giỏ" gồm các phim họ THÍCH (rating >= threshold).
    2. Khai phá tập phổ biến -> sinh luật {A, B} -> C -> lọc.
    3. Gợi ý cho user u: lấy các luật có vế trái ⊆ giỏ của u, đề xuất vế phải (phim chưa xem);
       điểm một phim = gộp (max/sum/mean) điểm các luật kích hoạt nó.
    4. Nếu không đủ k phim (không luật nào khớp) -> bổ sung từ `fallback` (Popularity) và ghi nhận.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from src import config
from src.recommenders.base import BaseRecommender
from src.rules import add_metrics, filter_rules, generate_rules, remove_redundant_rules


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
        if algo == "fpgrowth_projected":
            return mining.run_fpgrowth_projected(transactions, min_support, max_len)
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

        algo        : "fpgrowth" | "fpgrowth_projected" | "apriori"; cùng tập luật, chỉ khác thời gian khai phá.
        score_by    : điểm của MỖI luật: "confidence" | "lift" | "conf_x_lift".
        max_len     : độ dài tối đa tập phổ biến (vế trái tối đa max_len-1 phim).
        top_n_items : chỉ khai phá trên N phim phổ biến nhất (None = tất cả).
        """
        assert agg in ("max", "sum", "mean"), "agg phải là max/sum/mean"
        assert score_by in ("confidence", "lift", "conf_x_lift")
        assert algo in ("fpgrowth", "fpgrowth_projected", "apriori")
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

        self.rules = self._mine_rules(train_df).reset_index(drop=True)
        self._build_rule_index()

        self._n_calls = self._n_fallback = 0
        self.fallback_users_, self.no_rule_users_ = set(), set()
        self.rule_rec_counts_: dict[int, int] = {}   # số gợi ý đến từ luật của từng user (lần gọi gần nhất)
        if self.fallback is not None:
            self.fallback.fit(train_df)
        return self

    def _mine_rules(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Khai phá tập phổ biến với một min_support chung, sinh luật rồi lọc."""
        tx = build_transactions(train_df, self.threshold, self.top_n_items)
        self.freq = mine_frequent_itemsets(tx, self.min_support, self.algo, self.max_len)
        rules = generate_rules(self.freq, "confidence", self.min_conf, n_transactions=len(tx))
        rules = filter_rules(rules, self.min_conf, self.min_lift,
                             max_antecedent_len=self.max_len - 1, single_consequent=True)
        return remove_redundant_rules(rules)

    def _build_rule_index(self) -> None:
        """Chỉ mục phim -> các luật có phim đó ở vế trái, dạng ma trận thưa để khớp luật bằng numpy."""
        self._ant = list(self.rules["antecedents"])
        self._cons = [next(iter(c)) for c in self.rules["consequents"]]      # vế phải đúng 1 phim
        self._w = self._rule_scores()
        self._ant_len = np.fromiter(map(len, self._ant), dtype=np.int64, count=len(self._ant))
        items = sorted(set(self._cons).union(*self._ant)) if self._ant else []
        self._items = np.array(items)
        self._pos = {m: i for i, m in enumerate(items)}
        self._cons_idx = np.fromiter((self._pos[c] for c in self._cons), dtype=np.int64, count=len(self._cons))
        rows = np.fromiter((self._pos[m] for ant in self._ant for m in ant), dtype=np.int64,
                           count=int(self._ant_len.sum()))
        cols = np.repeat(np.arange(len(self._ant)), self._ant_len)
        self._index = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                                        shape=(len(items), len(self._ant)))

    def _rule_scores(self) -> np.ndarray:
        c, l = self.rules["confidence"], self.rules["lift"]
        s = {"confidence": c, "lift": l, "conf_x_lift": c * l}[self.score_by]
        return s.to_numpy(dtype=np.float64)

    # ------------------------------------------------------------------ tra cứu luật
    def get_seen(self, user_id: int) -> set:
        """Tập phim user đã xem trong train."""
        return set(self._seen.get(user_id, ()))

    def get_liked_items(self, user_id: int) -> set:
        """Tập phim user thích trong train (rating >= threshold)."""
        return set(self._liked.get(user_id, ()))

    def _match(self, liked_items) -> np.ndarray:
        """Đếm số phim của giỏ trúng vế trái từng luật; luật khớp khi số trúng == độ dài vế trái."""
        rows = [self._pos[m] for m in liked_items if m in self._pos]
        if not rows:
            return np.empty(0, dtype=np.int64)
        ptr, ind = self._index.indptr, self._index.indices
        hits = np.bincount(np.concatenate([ind[ptr[r]:ptr[r + 1]] for r in rows]), minlength=len(self._ant))
        return np.flatnonzero(hits == self._ant_len)

    def match_rules(self, liked_items: set) -> list:
        """Tìm luật có antecedent là tập con của liked_items. Trả về danh sách chỉ số luật."""
        return self._match(liked_items).tolist()

    def _score(self, liked: set, seen: set) -> dict:
        rids = self._match(liked)
        if not len(rids):
            return {}
        cons, w, n = self._cons_idx[rids], self._w[rids], len(self._items)
        count = np.bincount(cons, minlength=n)
        if self.agg == "max":
            total = np.full(n, -np.inf)
            np.maximum.at(total, cons, w)
        else:
            total = np.bincount(cons, weights=w, minlength=n)
            if self.agg == "mean":
                total = total / np.maximum(count, 1)
        idx = np.flatnonzero(count)
        return {m: s for m, s in zip(self._items[idx].tolist(), total[idx].tolist()) if m not in seen}

    def explained_items(self, liked_items) -> dict:
        """{movie_id: (số luật khớp, độ dài vế trái ngắn nhất)} cho mọi phim được ít nhất một luật đề xuất."""
        rids = self._match(liked_items)
        n = len(self._items)
        count = np.bincount(self._cons_idx[rids], minlength=n)
        shortest = np.full(n, np.iinfo(np.int64).max)
        np.minimum.at(shortest, self._cons_idx[rids], self._ant_len[rids])
        idx = np.flatnonzero(count)
        return dict(zip(self._items[idx].tolist(), zip(count[idx].tolist(), shortest[idx].tolist())))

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

    def related_items(self, movie_id: int, k: int = 10, sort_by: str = "conf_x_lift") -> pd.DataFrame:
        """Phim thường được thích cùng movie_id: các luật cặp {movie_id} -> B mạnh nhất.

        sort_by: "confidence" | "lift" | "conf_x_lift". Trả về các cột movie_id, support, confidence, lift, conf_x_lift.
        """
        if sort_by not in ("confidence", "lift", "conf_x_lift"):
            raise ValueError("sort_by phải là confidence, lift hoặc conf_x_lift")
        ptr = self._index.indptr
        row = self._pos.get(movie_id)
        rids = np.empty(0, dtype=np.int64) if row is None else self._index.indices[ptr[row]:ptr[row + 1]]
        rids = rids[self._ant_len[rids] == 1]
        out = self.rules.iloc[rids][["support", "confidence", "lift"]].reset_index(drop=True)
        out.insert(0, config.COL_ITEM, [self._cons[r] for r in rids])
        out["conf_x_lift"] = out["confidence"] * out["lift"]
        return out.sort_values([sort_by, config.COL_ITEM], ascending=[False, True]).head(k).reset_index(drop=True)

    def fallback_rate(self) -> float:
        """Tỉ lệ lần gọi recommend phải dùng fallback."""
        return self._n_fallback / self._n_calls if self._n_calls else 0.0


class AdaptiveRuleRecommender(AssocRuleRecommender):
    """Luật kết hợp với min_support riêng cho từng phim đích (ý tưởng của Lin, Alvarez, Ruiz, 2002).

    Với một min_support chung, phim ít phổ biến không có luật nào còn phim phổ biến có quá nhiều luật.
    Ở đây, với mỗi phim đích t:
        1. Lấy cơ sở dữ liệu điều kiện của t: các giao dịch chứa t.
        2. Hạ dần ngưỡng support, tìm các tập X (tối đa 2 phim) để có luật X -> t đạt min_conf và min_lift.
        3. Chọn ngưỡng s_t thấp nhất mà số luật vẫn không vượt max_rules, và không thấp hơn min_count.
    Số luật chỉ tăng khi hạ ngưỡng, nên s_t cho nhiều luật nhất có thể trong giới hạn max_rules.
    Khác bài gốc: bài gốc dò s_t theo khoảng [số luật tối thiểu, tối đa] bằng cách khai phá lặp lại;
    ở đây đếm một lần rồi suy ra s_t trực tiếp.
    """

    def __init__(self, max_rules: int = 100, min_conf: float = 0.1, min_lift: float = config.MIN_LIFT,
                 min_count: int = 10, max_len: int = 3, **kwargs):
        """max_rules: số luật tối đa cho mỗi phim đích; min_count: số user tối thiểu ủng hộ một luật."""
        if max_len not in (2, 3):
            raise ValueError("AdaptiveRuleRecommender hỗ trợ max_len = 2 hoặc 3 (vế trái 1 hoặc 2 phim)")
        super().__init__(min_support=0.0, min_conf=min_conf, min_lift=min_lift, max_len=max_len,
                         top_n_items=None, **kwargs)
        self.max_rules, self.min_count = max_rules, min_count
        self.target_support_: pd.DataFrame | None = None    # movie_id, min_support, n_rules của từng phim đích

    def _mine_rules(self, train_df: pd.DataFrame) -> pd.DataFrame:
        liked = train_df[train_df[config.COL_RATING] >= self.threshold]
        rows, users = pd.factorize(liked[config.COL_USER])
        cols, items = pd.factorize(liked[config.COL_ITEM], sort=True)
        x = np.zeros((len(users), len(items)), dtype=np.float32)
        x[rows, cols] = 1.0
        n_tx = len(users)
        counts = x.sum(axis=0).astype(np.float64)
        pair_counts = (x.T @ x).astype(np.float64)                       # số user thích cả hai phim, để tính confidence của {a, b} -> t

        parts, info = [], []
        for t in np.flatnonzero(counts >= self.min_count):
            a, b, sup = self._rules_for_target(x, counts, pair_counts, int(t), n_tx)
            info.append((items[t], sup.min() / n_tx if len(sup) else np.nan, len(sup)))
            if len(sup):
                parts.append((a, b, np.full(len(a), t), sup))
        self.target_support_ = pd.DataFrame(info, columns=[config.COL_ITEM, "min_support", "n_rules"])
        a, b, t, sup = ([np.concatenate(p) for p in zip(*parts)] if parts else [np.empty(0, dtype=int)] * 4)

        ant_count = np.where(b >= 0, pair_counts[a, b], counts[a])
        ids = items.tolist()
        return add_metrics(pd.DataFrame({
            "antecedents": [frozenset((ids[i], ids[j])) if j >= 0 else frozenset((ids[i],))
                            for i, j in zip(a.tolist(), b.tolist())],
            "consequents": [frozenset((ids[i],)) for i in t.tolist()],
            "antecedent support": ant_count / n_tx,
            "consequent support": counts[t] / n_tx,
            "support": sup / n_tx,
        }))

    def _rules_for_target(self, x, counts, pair_counts, t: int, n_tx: int) -> tuple:
        """Luật của một phim đích: (a, b, số user ủng hộ); b = -1 khi vế trái chỉ có phim a."""
        need_conf = max(self.min_conf, self.min_lift * counts[t] / n_tx)     # gộp hai điều kiện conf và lift
        cond = pair_counts[t].copy()                # support trong CSDL điều kiện của t
        cond[t] = 0
        order = np.argsort(-cond, kind="stable")
        order = order[cond[order] >= self.min_count]
        if not len(order):
            return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0)
        db = x[x[:, t] > 0]

        size = min(64, len(order))
        while True:
            # Xét size phim hay đi cùng t nhất. Mọi tập có support >= floor đều nằm trong các phim này
            # (tính chất Apriori), nên kết quả ở các ngưỡng >= floor là đầy đủ.
            size = min(size, len(order))
            cand = order[:size]
            floor = self.min_count if size == len(order) else cond[order[size]] + 1
            conf1 = cond[cand] / counts[cand]
            ok = (conf1 >= need_conf) & (cond[cand] >= floor)
            a, b, sup = cand[ok], np.full(int(ok.sum()), -1), cond[cand][ok]
            if self.max_len == 3 and size > 1:
                sub = db[:, cand]
                c2 = sub.T @ sub
                i, j = np.nonzero(np.triu(c2 >= floor, 1))
                s2 = c2[i, j].astype(np.float64)
                conf2 = s2 / pair_counts[cand[i], cand[j]]
                # Bỏ luật thừa: thêm phim vào vế trái mà confidence không tăng
                ok2 = (conf2 >= need_conf) & (conf2 > np.maximum(conf1[i], conf1[j]) + 1e-12)
                a = np.concatenate([a, cand[i[ok2]]])
                b = np.concatenate([b, cand[j[ok2]]])
                sup = np.concatenate([sup, s2[ok2]])
            if len(sup) > self.max_rules or size == len(order):
                break
            size *= 2
        if len(sup) > self.max_rules:
            cutoff = np.sort(sup)[::-1][self.max_rules]     # support của luật đầu tiên vượt giới hạn
            keep = sup > cutoff
            if not keep.any():
                # Quá nhiều luật cùng support cao nhất: giữ max_rules luật có confidence cao nhất
                conf = sup / np.where(b >= 0, pair_counts[a, b], counts[a])
                keep = np.argsort(-conf, kind="stable")[:self.max_rules]
            a, b, sup = a[keep], b[keep], sup[keep]
        return a, b, sup
