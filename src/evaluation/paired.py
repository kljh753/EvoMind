"""Count paired outcomes without letting gains hide regressions."""


def paired(pairs):
    seen = set()
    helped, regressed = [], []
    both_passed = both_failed = 0
    for key, before, after in pairs:
        if key in seen or type(before) is not bool or type(after) is not bool:
            raise ValueError("配对评测要求唯一题号和两份明确判分。")
        seen.add(key)
        if before and after:
            both_passed += 1
        elif before:
            regressed.append(key)
        elif after:
            helped.append(key)
        else:
            both_failed += 1
    total = len(seen)
    return dict(total=total, both_passed=both_passed, both_failed=both_failed,
                benefit=len(helped), regression=len(regressed),
                benefit_ids=helped, regression_ids=regressed,
                net_gain=(len(helped) - len(regressed)) / total if total else None)


def compare_cases(base, candidate, *, key="id", score=lambda row: row["passed"]):
    index = {row[key]: row for row in candidate}
    if len(index) != len(candidate) or len(base) != len(candidate) or {row[key] for row in base} != index.keys():
        raise ValueError("配对题号不一致或存在重复。")
    return paired((row[key], score(row), score(index[row[key]])) for row in base)
