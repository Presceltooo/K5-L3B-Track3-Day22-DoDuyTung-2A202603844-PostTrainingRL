"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, and k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_strict_int(seed):
        raise ValueError("seed must be an int")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, and families must share the same non-empty set of IDs")

    by_family: dict[str, list[tuple[str, float]]] = {}
    all_deltas: list[float] = []
    for item_id in sorted(keys):
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("Each ID must be a non-empty str")
        va = a[item_id]
        vb = b[item_id]
        fam = families[item_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError("Values in a and b must be finite numbers")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Each family must be a non-empty str")
        delta = float(va) - float(vb)
        all_deltas.append(delta)
        by_family.setdefault(fam, []).append((item_id, delta))

    point = sum(all_deltas) / len(all_deltas)
    groups = [[delta for _, delta in by_family[fam]] for fam in sorted(by_family)]
    total_n = len(all_deltas)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in groups:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list must be a sequence of unique positive ints")

    ks: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_strict_int(k) or k < 1 or k in seen_k:
            raise ValueError("k_list must contain unique positive ints")
        seen_k.add(k)
        ks.append(k)

    if not rows:
        return {}

    # Structure: ckpt -> item_id -> {"family": str, "seen_idx": set, "regular": list[dict], "greedy": list[dict], "all": list[dict]}
    grouped: dict[str, dict[str, dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint must be a non-empty str")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family must be a non-empty str")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("id must be a non-empty str")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        ckpt_map = grouped.setdefault(ckpt, {})
        bucket = ckpt_map.get(item_id)
        if bucket is None:
            bucket = {"family": fam, "seen_idx": set(), "regular": [], "greedy": [], "all": []}
            ckpt_map[item_id] = bucket
        elif bucket["family"] != fam:
            raise ValueError(f"Inconsistent family for ({ckpt!r}, {item_id!r})")

        if sample_idx in bucket["seen_idx"]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for ({ckpt!r}, {item_id!r})")
        bucket["seen_idx"].add(sample_idx)
        bucket["all"].append(row)
        if greedy:
            bucket["greedy"].append(row)
        else:
            bucket["regular"].append(row)

    for ckpt, ckpt_map in grouped.items():
        for item_id, bucket in ckpt_map.items():
            if len(bucket["greedy"]) != 1:
                raise ValueError(f"Expected exactly 1 greedy sample for ({ckpt!r}, {item_id!r})")
            n_reg = len(bucket["regular"])
            if n_reg < 1:
                raise ValueError(f"Expected at least 1 regular sample for ({ckpt!r}, {item_id!r})")
            for k in ks:
                if k > n_reg:
                    raise ValueError(f"k={k} exceeds regular sample count {n_reg} for ({ckpt!r}, {item_id!r})")

    def _compute_metrics(buckets: list[dict]) -> dict:
        out: dict[str, float] = {}
        n_ids = len(buckets)
        for k in ks:
            out[f"pass_at_{k}"] = sum(
                pass_at_k(len(b["regular"]), sum(r["correct"] for r in b["regular"]), k)
                for b in buckets
            ) / n_ids
        out["greedy_accuracy"] = sum(b["greedy"][0]["correct"] for b in buckets) / n_ids
        all_rows = [r for b in buckets for r in b["all"]]
        n_all = len(all_rows)
        out["format_rate"] = sum(1 for r in all_rows if r["formatted"]) / n_all
        out["truncation_rate"] = sum(1 for r in all_rows if r["truncated"]) / n_all
        out["mean_length"] = sum(r["length"] for r in all_rows) / n_all
        return out

    result: dict[str, dict] = {}
    for ckpt in sorted(grouped):
        ckpt_buckets = list(grouped[ckpt].values())
        summary = _compute_metrics(ckpt_buckets)
        fam_groups: dict[str, list[dict]] = {}
        for b in ckpt_buckets:
            fam_groups.setdefault(b["family"], []).append(b)
        summary["by_family"] = {
            fam: _compute_metrics(fam_groups[fam])
            for fam in sorted(fam_groups)
        }
        result[ckpt] = summary
    return result
