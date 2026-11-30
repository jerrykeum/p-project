"""변이 엔진: 주 규칙 하나에 말하기 잡음 규칙을 0~2개 덧씌워 변이 문장을 만든다."""
from __future__ import annotations

import random

from .rules import NOISE_RULES, RULES


def mutate(text: str, primary: str, rng: random.Random, extra_prob: float = 0.5,
           max_extra: int = 2) -> tuple[str, list[str]] | None:
    """(변이 문장, 적용한 규칙들). 주 규칙을 적용할 곳이 없으면 None."""
    out = RULES[primary](text, rng)
    if out == text or not out.strip():
        return None
    applied = [primary]
    for _ in range(max_extra):
        if rng.random() >= extra_prob:
            continue
        pool = [r for r in NOISE_RULES if r not in applied]
        if not pool:
            break
        rule = rng.choice(pool)
        new = RULES[rule](out, rng)
        if new != out and new.strip():
            out, applied = new, applied + [rule]
    return out, applied


def applicable_rules(text: str) -> list[str]:
    """이 문장에 적용할 수 있는 주 규칙."""
    ok = []
    for name, rule in RULES.items():
        if any(rule(text, random.Random(i)) != text for i in range(3)):
            ok.append(name)
    return ok


def variants(text: str, primary: str, n: int, seed_key: str, taken: set[str] | None = None,
             max_tries: int | None = None) -> list[tuple[str, list[str]]]:
    """서로 다른 변이 문장을 n개까지 만든다. taken에 든 문장은 건너뛴다. 같은 seed_key면 같은 결과가 나온다."""
    taken = set(taken or ())
    taken.add(text)
    out: list[tuple[str, list[str]]] = []
    tries = max_tries or n * 20
    for i in range(tries):
        if len(out) >= n:
            break
        res = mutate(text, primary, random.Random(f"{seed_key}:{primary}:{i}"))
        if res is None:
            break
        if res[0] in taken:
            continue
        taken.add(res[0])
        out.append(res)
    return out


def expand(text: str, seed_key: str, n: int, taken: set[str] | None = None) -> list[tuple[str, str, list[str]]]:
    """적용할 수 있는 규칙을 돌아가며 써서 변이 문장을 n개까지 만든다. (문장, 주 규칙, 적용한 규칙들)

    라벨링 루프는 스케줄러가 규칙을 고르지만, 평가용 묶음과 분류기 부트스트랩은 이 함수로 고르게 만든다.
    """
    taken = set(taken or ())
    taken.add(text)
    rules = applicable_rules(text)
    random.Random(seed_key).shuffle(rules)
    out: list[tuple[str, str, list[str]]] = []
    round_no = 0
    while len(out) < n and rules and round_no < 40:
        progressed = False
        for rule in rules:
            if len(out) >= n:
                break
            got = variants(text, rule, 1, f"{seed_key}:{round_no}", taken)
            if got:
                t, applied = got[0]
                taken.add(t)
                out.append((t, rule, applied))
                progressed = True
        round_no += 1
        if not progressed and round_no > 5:
            break
    return out
