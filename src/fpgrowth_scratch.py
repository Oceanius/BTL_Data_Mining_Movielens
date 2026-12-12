"""(Điểm cộng) Tự cài FP-Growth từ đầu để chứng minh hiểu thuật toán. Người phụ trách: C."""
from __future__ import annotations

import itertools
import math
from collections import Counter


class FPNode:
    """Nút của FP-Tree gồm item, count, parent, children và node_link (liên kết các nút cùng item)."""

    def __init__(self, item, count: int, parent: FPNode | None):
        """Khởi tạo nút."""
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict = {}
        self.node_link: FPNode | None = None

    def increment(self, n: int = 1) -> None:
        """Tăng count của nút."""
        self.count += n


class FPTree:
    """Cây FP và bảng header (item -> danh sách nút)."""

    def __init__(
        self,
        transactions: list,
        min_count: int,
        counts: list[int] | None = None,
    ):
        """Xây cây: đếm item, bỏ item không phổ biến, sắp theo tần suất giảm dần, chèn từng giao dịch."""
        self.root = FPNode(item=None, count=0, parent=None)
        self.min_count = min_count
        self.header_table: dict = {}
        self._header_tails: dict = {}
        self.item_counts: dict = {}

        if counts is None:
            counts = [1] * len(transactions)

        freq: Counter = Counter()
        for tx, cnt in zip(transactions, counts):
            for item in set(tx):
                freq[item] += cnt

        self.item_counts = {
            item: cnt for item, cnt in freq.items() if cnt >= min_count
        }
        if not self.item_counts:
            return

        # Sắp xếp giảm dần theo tần suất, hòa thì theo biểu diễn chuỗi để ổn định
        self._order = {
            item: idx
            for idx, (item, _) in enumerate(
                sorted(
                    self.item_counts.items(),
                    key=lambda kv: (-kv[1], str(kv[0])),
                )
            )
        }

        for tx, cnt in zip(transactions, counts):
            filtered = [item for item in set(tx) if item in self.item_counts]
            if filtered:
                filtered.sort(key=lambda x: self._order[x])
                self.insert_transaction(filtered, count=cnt)

    def insert_transaction(self, items: list, count: int = 1) -> None:
        """Chèn một giao dịch đã sắp xếp vào cây."""
        current = self.root
        for item in items:
            if item in current.children:
                current.children[item].increment(count)
            else:
                new_node = FPNode(item=item, count=count, parent=current)
                current.children[item] = new_node
                if item not in self.header_table:
                    self.header_table[item] = new_node
                    self._header_tails[item] = new_node
                else:
                    self._header_tails[item].node_link = new_node
                    self._header_tails[item] = new_node
            current = current.children[item]

    def prefix_paths(self, item) -> list:
        """Lấy conditional pattern base của item (các đường đi tiền tố kèm count)."""
        paths = []
        node = self.header_table.get(item)
        while node is not None:
            path = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                path.reverse()
                paths.append((path, node.count))
            node = node.node_link
        return paths

    def is_single_path(self) -> bool:
        """Kiểm tra cây chỉ có một nhánh (để sinh tổ hợp trực tiếp)."""
        node = self.root
        while True:
            if len(node.children) > 1:
                return False
            if len(node.children) == 0:
                return True
            node = next(iter(node.children.values()))


def mine_tree(tree: FPTree, prefix: tuple, min_count: int, results: dict) -> None:
    """Đệ quy khai phá: với mỗi item dựng conditional FP-tree và thu thập itemset phổ biến."""
    if not tree.header_table:
        return

    if tree.is_single_path():
        path_nodes = []
        node = tree.root
        while node.children:
            node = next(iter(node.children.values()))
            path_nodes.append(node)

        for r in range(1, len(path_nodes) + 1):
            for comb in itertools.combinations(path_nodes, r):
                itemset = frozenset(prefix + tuple(n.item for n in comb))
                support_count = min(n.count for n in comb)
                results[itemset] = support_count
        return

    # Duyệt header theo tần suất tăng dần (từ dưới lên)
    sorted_items = sorted(
        tree.item_counts.items(),
        key=lambda kv: (kv[1], str(kv[0])),
    )
    for item, support_count in sorted_items:
        new_prefix = prefix + (item,)
        results[frozenset(new_prefix)] = support_count

        cond_paths = tree.prefix_paths(item)
        if cond_paths:
            cond_txs = [p for p, _ in cond_paths]
            cond_counts = [c for _, c in cond_paths]
            cond_tree = FPTree(cond_txs, min_count=min_count, counts=cond_counts)
            if cond_tree.header_table:
                mine_tree(cond_tree, new_prefix, min_count, results)


def fpgrowth_scratch(transactions: list, min_support: float) -> dict:
    """Hàm chính: trả về {frozenset(itemset): support}."""
    if not transactions:
        return {}
    if not 0 < min_support <= 1:
        raise ValueError("min_support phải nằm trong khoảng (0, 1].")

    n_tx = len(transactions)
    min_count = max(1, math.ceil(min_support * n_tx - 1e-12))
    tree = FPTree(transactions, min_count=min_count)

    raw_counts: dict[frozenset, int] = {}
    mine_tree(tree, (), min_count, raw_counts)

    return {itemset: cnt / n_tx for itemset, cnt in raw_counts.items()}
