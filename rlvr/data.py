"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    """Tokenize arithmetic expressions with ASCII decimal ints, unary '-', +, -, *, and parentheses."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    expect_operand = True

    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            if not expect_operand:
                raise ValueError("Unexpected '('")
            tokens.append(("(", "("))
            i += 1
            continue
        if ch == ")":
            if expect_operand:
                raise ValueError("Unexpected ')'")
            tokens.append((")", ")"))
            i += 1
            continue
        if ch in "+*":
            if expect_operand:
                raise ValueError(f"Unexpected operator {ch!r}")
            tokens.append(("OP", ch))
            expect_operand = True
            i += 1
            continue
        if ch == "-":
            if expect_operand:
                # Unary minus must be immediately followed by an ASCII digit.
                if i + 1 < n and "0" <= expr[i + 1] <= "9":
                    j = i + 1
                    while j < n and "0" <= expr[j] <= "9":
                        j += 1
                    tokens.append(("INT", str(int(expr[i:j]))))
                    expect_operand = False
                    i = j
                    continue
                raise ValueError("Unary '-' must immediately precede an ASCII integer literal")
            tokens.append(("OP", "-"))
            expect_operand = True
            i += 1
            continue
        if "0" <= ch <= "9":
            if not expect_operand:
                raise ValueError("Unexpected integer literal")
            j = i
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("INT", str(int(expr[i:j]))))
            expect_operand = False
            i = j
            continue
        raise ValueError(f"Invalid character in expression: {ch!r}")

    if not tokens or expect_operand:
        raise ValueError("Incomplete expression")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be str")

    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while pos < len(tokens) and tokens[pos][0] == "OP" and tokens[pos][1] in "+-":
            op = tokens[pos][1]
            pos += 1
            right = parse_term()
            if op == "+":
                a, b = sorted((left, right))
                left = f"({a}+{b})"
            else:
                left = f"({left}-{right})"
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while pos < len(tokens) and tokens[pos] == ("OP", "*"):
            pos += 1
            right = parse_factor()
            a, b = sorted((left, right))
            left = f"({a}*{b})"
        return left

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of expression")
        kind, val = tokens[pos]
        if kind == "INT":
            pos += 1
            return val
        if kind == "(":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Unmatched '('")
            pos += 1
            return inner
        raise ValueError(f"Unexpected token {val!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Trailing tokens in expression")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(heldout_families, (tuple, list, set)):
        raise ValueError("heldout_families must be a collection of non-empty strings")
    heldout_set: set[str] = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam:
            raise ValueError("heldout_families must contain non-empty strings")
        heldout_set.add(fam)

    prepared: list[tuple[tuple[str, int, str], dict, str, str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id must be a non-empty str")
        if not isinstance(family, str) or not family:
            raise ValueError("family must be a non-empty str")
        if not isinstance(expr, str):
            raise ValueError("expr must be a str")
        if not isinstance(prompt, list):
            raise ValueError("prompt must be a list")
        if split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split == "heldout":
                raise ValueError(f"Non-heldout family {family!r} cannot have split 'heldout'")
            target_split = split

        fp = expr_fingerprint(expr)
        try:
            ph = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid row payload: {exc}") from exc

        sort_key = (row_id, _SPLIT_PRIORITY[target_split], canonical_json)
        prepared.append((sort_key, row, target_split, ph, fp))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, ph, fp in prepared:
        row_id = row["id"]
        if row_id in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or p < 0.0 or p > 1.0:
        raise ValueError("p must be a finite number in [0, 1]")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    pf = float(p)
    return float((pf ** G) + ((1.0 - pf) ** G))


def _validate_passrates(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    """Validate passrate rows and return id -> (family, c)."""
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    by_id: dict[str, tuple[str, int]] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id must be a non-empty str")
        if row_id in by_id:
            raise ValueError(f"Duplicate id: {row_id!r}")
        if not isinstance(family, str) or not family:
            raise ValueError("family must be a non-empty str")
        if not _is_strict_int(c) or c < 0 or c > 8:
            raise ValueError("c must be an int in [0, 8]")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError("n must be 8 when present")
        by_id[row_id] = (family, c)
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must satisfy 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    by_id = _validate_passrates(passrates)
    eligible = [(row_id, family, c) for row_id, (family, c) in by_id.items() if lo <= c <= hi]
    if len(eligible) < n:
        raise ValueError(f"Not enough eligible rows: {len(eligible)} < {n}")
    if n == 0:
        return []

    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))
    if not per_family:
        return [row_id for row_id, _, _ in eligible[:n]]

    queues: dict[str, deque[str]] = {}
    for row_id, family, _ in eligible:
        queues.setdefault(family, deque()).append(row_id)

    family_names = sorted(queues.keys())
    selected: list[str] = []
    while len(selected) < n:
        for family in family_names:
            q = queues[family]
            if q:
                selected.append(q.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")

    seen: set[str] = set()
    probs: list[float] = []
    for row_id in ids:
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Each id must be a non-empty str")
        if row_id in seen:
            raise ValueError(f"Duplicate id in ids: {row_id!r}")
        if row_id not in by_id:
            raise ValueError(f"Missing id: {row_id!r}")
        seen.add(row_id)
        _, c = by_id[row_id]
        probs.append(zero_std_prob(c / 8.0, G))

    if not probs:
        return 0.0
    return sum(probs) / len(probs)
