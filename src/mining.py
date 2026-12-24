"""Bước 5: Khai phá tập phổ biến (Apriori, FP-Growth, Eclat) và benchmark. Người phụ trách: C."""
from __future__ import annotations

import math
import time
import tracemalloc
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

# mlxtend bật lại mọi DeprecationWarning khi import; khôi phục bộ lọc để notebook không bị ngập cảnh báo
with warnings.catch_warnings():
    from mlxtend.frequent_patterns import apriori, fpgrowth

from .config import COL_ITEM, COL_TITLE, SEED, TOP_N_ITEMS
from .fpgrowth_scratch import fpgrowth_scratch
from .transactions import build_user_transactions, limit_to_top_items, to_onehot
from .utils import save_result


def _empty_freq_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["support", "itemsets"])


def _format_freq_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return _empty_freq_df()
    out = df[["support", "itemsets"]].copy()
    out["support"] = out["support"].astype(float)
    out["itemsets"] = out["itemsets"].map(frozenset)
    return out.sort_values("support", ascending=False, kind="stable").reset_index(
        drop=True
    )


def run_apriori(
    onehot: pd.DataFrame, min_support: float, max_len: int | None = None
) -> pd.DataFrame:
    """Bọc mlxtend apriori; trả về DataFrame (support, itemsets)."""
    if onehot.empty:
        return _empty_freq_df()
    res = apriori(
        onehot,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    return _format_freq_df(res)


def run_fpgrowth(
    onehot: pd.DataFrame, min_support: float, max_len: int | None = None
) -> pd.DataFrame:
    """Bọc mlxtend fpgrowth; trả về DataFrame (support, itemsets)."""
    if onehot.empty:
        return _empty_freq_df()
    res = fpgrowth(
        onehot,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    return _format_freq_df(res)


def run_eclat(
    transactions: list, min_support: float, max_len: int | None = None
) -> pd.DataFrame:
    """Tự cài Eclat (định dạng dọc, giao tập TID); cùng định dạng đầu ra với hai hàm trên."""
    if not transactions:
        return _empty_freq_df()
    if not 0 < min_support <= 1:
        raise ValueError("min_support phải nằm trong khoảng (0, 1].")

    n_tx = len(transactions)
    min_count = max(1, math.ceil(min_support * n_tx - 1e-12))

    tid_sets: dict = defaultdict(set)
    for tid, tx in enumerate(transactions):
        for item in set(tx):
            tid_sets[item].add(tid)

    frequent_1 = [
        (item, tids)
        for item, tids in tid_sets.items()
        if len(tids) >= min_count
    ]
    frequent_1.sort(key=lambda kv: (-len(kv[1]), str(kv[0])))

    rows: list[tuple[float, frozenset]] = []

    def _dfs(prefix: tuple, candidates: list[tuple]) -> None:
        for idx, (item_i, tids_i) in enumerate(candidates):
            new_prefix = prefix + (item_i,)
            rows.append((len(tids_i) / n_tx, frozenset(new_prefix)))

            if max_len is not None and len(new_prefix) >= max_len:
                continue

            next_candidates = []
            for item_j, tids_j in candidates[idx + 1 :]:
                inter = tids_i & tids_j
                if len(inter) >= min_count:
                    next_candidates.append((item_j, inter))

            if next_candidates:
                _dfs(new_prefix, next_candidates)

    _dfs((), frequent_1)
    if not rows:
        return _empty_freq_df()

    res = pd.DataFrame(rows, columns=["support", "itemsets"])
    return _format_freq_df(res)


def run_fpgrowth_projected(
    transactions: list, min_support: float, max_len: int | None = 3
) -> pd.DataFrame:
    """FP-Growth dạng chiếu cơ sở dữ liệu; cùng kết quả và định dạng đầu ra với run_fpgrowth.

    Vẫn chia để trị theo hậu tố như FP-Growth: item xếp theo support giảm dần, với mỗi hậu tố chỉ xét
    cơ sở dữ liệu điều kiện (các giao dịch chứa hậu tố, giới hạn ở item đứng trước). Khác ở chỗ cơ sở
    dữ liệu điều kiện lưu bằng ma trận 0/1 thay cho FP-tree, nên đếm được bằng phép nhân ma trận.
    Hợp với giao dịch dài và max_len nhỏ, là trường hợp của mô hình gợi ý trên ml-1m.
    """
    if not transactions:
        return _empty_freq_df()
    if not 0 < min_support <= 1:
        raise ValueError("min_support phải nằm trong khoảng (0, 1].")

    onehot = to_onehot(transactions)
    n_tx = len(onehot)
    min_count = max(1, math.ceil(min_support * n_tx - 1e-12))
    counts = onehot.to_numpy().sum(axis=0)
    order = np.argsort(-counts, kind="stable")
    order = order[counts[order] >= min_count]
    all_items = onehot.columns.to_numpy()[order]
    supports: list[float] = []
    itemsets: list[frozenset] = []

    def _grow(db: np.ndarray, items: np.ndarray, suffix: tuple, remaining: float) -> None:
        cnt = db.sum(axis=0)
        keep = cnt >= min_count
        db, items, cnt = db[:, keep], items[keep], cnt[keep]
        labels = items.tolist()
        supports.extend((cnt.astype(np.float64) / n_tx).tolist())
        itemsets.extend(frozenset((i, *suffix)) for i in labels)
        if remaining <= 1 or len(labels) < 2:
            return
        if remaining == 2:                      # tầng cuối: đếm mọi cặp trong một phép nhân
            pair = db.T @ db
            a, b = np.nonzero(np.triu(pair >= min_count, 1))
            supports.extend((pair[a, b].astype(np.float64) / n_tx).tolist())
            itemsets.extend(frozenset((labels[i], labels[j], *suffix)) for i, j in zip(a.tolist(), b.tolist()))
            return
        for k in range(1, len(labels)):
            _grow(db[db[:, k] > 0, :k], items[:k], (labels[k], *suffix), remaining - 1)

    _grow(onehot.to_numpy()[:, order].astype(np.float32), all_items, (),
          math.inf if max_len is None else max_len)
    if not itemsets:
        return _empty_freq_df()
    return _format_freq_df(pd.DataFrame({"support": supports, "itemsets": itemsets}))


def _runners(transactions: list, max_len: int | None) -> dict:
    """{tên thuật toán: hàm chạy theo min_support}. Ma trận one-hot được dựng sẵn, không tính vào thời gian đo."""
    onehot = to_onehot(transactions)

    def scratch(min_sup):
        raw = fpgrowth_scratch(transactions, min_support=min_sup)
        return [k for k in raw if max_len is None or len(k) <= max_len]

    return {
        "apriori": lambda m: run_apriori(onehot, m, max_len),
        "fpgrowth": lambda m: run_fpgrowth(onehot, m, max_len),
        "eclat": lambda m: run_eclat(transactions, m, max_len),
        "fpgrowth_scratch": scratch,
    }


def _measure(run, min_sup: float, repeats: int = 1) -> dict:
    """Đo một thuật toán: thời gian (trung vị qua repeats lần), RAM đỉnh và số itemset."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        res = run(min_sup)
        times.append(time.perf_counter() - start)
    # Đo RAM ở lần chạy riêng để tracemalloc không làm sai thời gian
    tracemalloc.start()
    run(min_sup)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"time_sec": float(np.median(times)), "memory_mb": peak / 1024**2, "num_itemsets": len(res)}


def benchmark(
    transactions: list,
    algos: list,
    supports: list,
    max_len: int | None = None,
) -> pd.DataFrame:
    """Với mỗi (thuật toán, min_support) đo thời gian, RAM đỉnh, số itemset. Lưu bằng save_result."""
    runners = _runners(transactions, max_len)
    bench_df = pd.DataFrame([
        {"algorithm": algo, "min_support": float(min_sup), **_measure(runners[algo], min_sup)}
        for min_sup in supports for algo in algos
    ])
    save_result(bench_df, "mining_benchmark")
    return bench_df


def benchmark_scaling(
    transactions: list,
    algos: list,
    fractions: list,
    min_support: float,
    max_len: int | None = None,
    repeats: int = 3,
    seed: int = SEED,
) -> pd.DataFrame:
    """Đo thời gian, RAM đỉnh, số itemset khi tăng số giao dịch, giữ nguyên min_support (tỉ lệ).

    Giao dịch được xáo trộn một lần theo seed rồi lấy phần đầu, nên mẫu nhỏ luôn nằm trong mẫu lớn.
    Báo lỗi nếu các thuật toán không cho cùng số itemset ở một mức. Lưu bằng save_result.
    """
    order = np.random.default_rng(seed).permutation(len(transactions))
    records = []
    for frac in fractions:
        if not 0 < frac <= 1:
            raise ValueError("Mỗi tỉ lệ giao dịch phải nằm trong khoảng (0, 1].")
        sample = [transactions[i] for i in order[:max(1, round(len(transactions) * frac))]]
        runners = _runners(sample, max_len)
        rows = [{"algorithm": algo, "fraction": float(frac), "num_transactions": len(sample),
                 "min_support": float(min_support), **_measure(runners[algo], min_support, repeats)}
                for algo in algos]
        if len({r["num_itemsets"] for r in rows}) > 1:
            raise RuntimeError(f"Các thuật toán cho số itemset khác nhau ở {len(sample)} giao dịch.")
        records.extend(rows)

    scaling_df = pd.DataFrame(records)
    save_result(scaling_df, "mining_scaling")
    return scaling_df


def compare_rating_thresholds(
    df: pd.DataFrame,
    thresholds: list,
    min_support: float,
    top_n: int = TOP_N_ITEMS,
    max_len: int | None = None,
) -> pd.DataFrame:
    """So sánh số giao dịch/itemset khi đổi ngưỡng rating (3.5, 4.0, 4.5)."""
    records = []
    for thr in thresholds:
        tx = build_user_transactions(df, threshold=thr)
        tx_limited = limit_to_top_items(tx, top_n=top_n)
        onehot = to_onehot(tx_limited)
        freq = run_fpgrowth(onehot, min_support=min_support, max_len=max_len)

        lengths = [len(t) for t in tx_limited] if tx_limited else [0]
        records.append(
            {
                "threshold": float(thr),
                "num_transactions": len(tx_limited),
                "avg_transaction_len": float(sum(lengths) / len(lengths)),
                "num_itemsets": len(freq),
            }
        )
    return pd.DataFrame(records)


def check_same_result(res_a: pd.DataFrame, res_b: pd.DataFrame) -> bool:
    """Kiểm tra hai thuật toán cho cùng tập itemset và support (xác nhận cài đặt đúng)."""
    map_a = {frozenset(s): float(sup) for s, sup in zip(res_a["itemsets"], res_a["support"])}
    map_b = {frozenset(s): float(sup) for s, sup in zip(res_b["itemsets"], res_b["support"])}
    if map_a.keys() != map_b.keys():
        return False
    return all(np.isclose(map_a[k], map_b[k], atol=1e-9) for k in map_a)


def maximal_itemsets(freq: pd.DataFrame) -> pd.DataFrame:
    """Lọc tập phổ biến tối đại (không có tập cha phổ biến)."""
    if freq.empty:
        return _empty_freq_df()

    by_len: dict[int, list[frozenset]] = defaultdict(list)
    items = [frozenset(s) for s in freq["itemsets"]]
    for s in items:
        by_len[len(s)].append(s)

    lengths = sorted(by_len.keys())
    keep_mask = []
    for s in items:
        k = len(s)
        has_superset = any(
            s.issubset(candidate)
            for longer_k in lengths
            if longer_k > k
            for candidate in by_len[longer_k]
        )
        keep_mask.append(not has_superset)

    return _format_freq_df(freq.loc[keep_mask])


def closed_itemsets(freq: pd.DataFrame) -> pd.DataFrame:
    """Lọc tập phổ biến đóng (không có tập cha cùng support)."""
    if freq.empty:
        return _empty_freq_df()

    by_len: dict[int, list[tuple[frozenset, float]]] = defaultdict(list)
    pairs = [
        (frozenset(s), float(sup))
        for s, sup in zip(freq["itemsets"], freq["support"])
    ]
    for s, sup in pairs:
        by_len[len(s)].append((s, sup))

    lengths = sorted(by_len.keys())
    keep_mask = []
    for s, sup in pairs:
        k = len(s)
        has_same_sup_superset = any(
            np.isclose(sup, cand_sup, atol=1e-9) and s.issubset(cand_set)
            for longer_k in lengths
            if longer_k > k
            for cand_set, cand_sup in by_len[longer_k]
        )
        keep_mask.append(not has_same_sup_superset)

    return _format_freq_df(freq.loc[keep_mask])


def itemsets_by_length(freq: pd.DataFrame) -> pd.DataFrame:
    """Thống kê số itemset theo độ dài."""
    if freq.empty:
        return pd.DataFrame(columns=["length", "count"])
    counts = (
        freq["itemsets"]
        .map(len)
        .value_counts()
        .sort_index()
        .rename_axis("length")
        .reset_index(name="count")
    )
    return counts


def itemsets_to_readable(freq: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Đổi movie_id trong itemsets thành tên phim để đọc."""
    if freq.empty:
        out = _empty_freq_df()
        out["titles"] = pd.Series(dtype="object")
        return out

    id_to_title = dict(zip(movies[COL_ITEM], movies[COL_TITLE]))
    out = freq.copy()
    out["titles"] = out["itemsets"].map(
        lambda s: ", ".join(sorted(str(id_to_title.get(mid, mid)) for mid in s))
    )
    return out
