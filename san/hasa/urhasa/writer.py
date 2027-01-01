"""Bidirectional term synthesis by exact evaluation and reversible self-abstraction."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from typing import Callable

from .abstract import Code, Program, abstract
from .terms import Language, Term, assignments, evaluate, expand, extend, substitute, unpack


class Untranslated(ValueError):
    """No rule within the search limits. Never replace a missing rule by zero."""


@dataclass(frozen=True)
class Stage:
    program: Program
    bits: int
    folded_bits: int
    attempts: int
    patterns: int
    exhausted: bool


def _splits(total, count):
    if count == 0:
        if total == 0:
            yield ()
    elif count == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for rest in _splits(total-first, count-1):
                yield (first, *rest)


def _rows(source, target, symbols, n):
    if source.size != target.size:
        raise ValueError("need aligned carriers")
    if source.size is not None:
        if symbols is not None:
            raise ValueError("finite languages require exhaustive evaluation")
        return assignments(source.size, n)
    if symbols is None:
        raise ValueError("formal languages need free generators and canonical equality")
    xs = tuple(symbols(n))
    if len(xs) != n or len(set(xs)) != n:
        raise ValueError("expected distinct formal generators for all ports")
    return (xs,)


def _search(arity, rows, goals, ops, max_ops, budget):
    """Enumerate in increasing operator count, quotienting by extensional equality."""
    pending = set(goals)
    seen = set()
    answers = {}
    layers = [[] for _ in range(max_ops + 1)]
    attempts = 0

    def offer(term, signature, cost):
        if signature in seen:
            return
        seen.add(signature)
        layers[cost].append((term, signature))
        if signature in pending:
            pending.remove(signature)
            answers[signature] = term

    for i in range(arity):
        offer(i, tuple(r[i] for r in rows), 0)
    for cost in range(1, max_ops + 1):
        if not pending:
            break
        for op in ops:
            for split in _splits(cost - 1, op.arity):
                for children in product(*(layers[k] for k in split)):
                    if attempts >= budget:
                        return answers, attempts, True
                    attempts += 1
                    if children:
                        values = tuple(op.apply(*row) for row in zip(*(x[1] for x in children)))
                    else:
                        values = (op.apply(),) * len(rows)
                    offer((op.name, *(x[0] for x in children)), values, cost)
                    if not pending:
                        return answers, attempts, False
    return answers, attempts, False


def _evidence(source, target, symbols):
    evidence = {}
    for n in sorted({op.arity for op in source.ops}):
        rows = _rows(source, target, symbols, n)
        evidence[n] = rows, {op.name: tuple(op.apply(*x) for x in rows)
                             for op in source.ops if op.arity == n}
    return evidence


def _check(program, source, target, evidence):
    env = extend(target, program.definitions)
    for op, rule in zip(source.ops, program.rules, strict=True):
        if rule is not None:
            rows, expected = evidence[op.arity]
            if tuple(evaluate(rule, x, env) for x in rows) != expected[op.name]:
                raise ArithmeticError(f"failed semantic replay of {op.name}")


@dataclass(frozen=True)
class Writer:
    source: Language
    target: Language
    history: tuple[Stage, ...]
    symbols: Callable | None

    @property
    def program(self):
        return self.history[-1].program

    @property
    def rules(self):
        return {op.name: term for op, term in zip(self.source.ops, self.program.rules)}

    @property
    def missing(self):
        return tuple(name for name, t in self.rules.items() if t is None)

    def encode(self):
        return Code(self.target).encode(self.program, self.source)

    @classmethod
    def decode(cls, bits, source, target, *, symbols=None):
        program = Code(target).decode(bits, source, target)
        _check(program, source, target, _evidence(source, target, symbols))
        stage = Stage(program, len(bits), len(bits), 0, 0, False)
        return cls(source, target, (stage,), symbols)

    def rewind(self, index=0):
        """Return an immutable earlier writer, including its original dictionary."""
        if not 0 <= index < len(self.history):
            raise IndexError(index)
        return replace(self, history=self.history[:index+1])

    def write(self, expression: Term, *, compact=False, limit=100000):
        """Substitute rules compositionally. Default output uses only target symbols."""
        rules = self.rules
        signature = {op.name: op for op in self.source.ops}
        remaining = limit

        def visit(t):
            nonlocal remaining
            remaining -= 1
            if remaining < 0:
                raise ValueError("input budget exceeded")
            if type(t) is int and t >= 0:
                return t
            op, children = unpack(t, signature)
            rule = rules[op.name]
            if rule is None:
                raise Untranslated(op.name)
            return substitute(rule, tuple(visit(x) for x in children))

        out = visit(expression)
        return out if compact else expand(out, self.program.definitions, limit=limit)

    def select(self, validation, *, max_ops=4, budget=20000):
        """Choose a reversible vocabulary for a deployment cap on separate tasks.

        Returns a frozen writer and (missing, bits, stage) validation scores.
        The caller owns the separation of validation from fit and test tasks.
        Budget is per evaluated stage. The validation rule bodies are discarded.
        """
        ranking = []
        for i in range(len(self.history)):
            trial = self.rewind(i).transfer(validation, max_ops=max_ops, budget=budget)
            ranking.append((len(trial.missing), len(trial.encode()), i))
        return self.rewind(min(ranking)[2]), tuple(ranking)

    def transfer(self, new_source, *, max_ops=4, budget=20000):
        """Freeze the learned vocabulary and synthesize rules for a fresh signature."""
        return learn(new_source, self.target, symbols=self.symbols, rounds=0,
                     max_ops=max_ops, budget=budget, _seed=self.program.definitions)

    def guarded_transfer(self, new_source, *, native_reserve, max_ops=4, budget=20000):
        """Keep every rule reachable at a declared native search floor.

        Try native terms first. Spend the remaining attempts on the frozen
        learned basis. Keep the union, dropping the dictionary on a coverage
        tie unless it saves bits. No guarantee against a full-budget native run.
        """
        if (type(native_reserve) is not int or type(budget) is not int
                or not 0 <= native_reserve <= budget):
            raise ValueError("native reserve must lie inside the total budget")
        if not self.program.definitions:
            return self.transfer(new_source, max_ops=max_ops, budget=budget)
        native = learn(new_source, self.target, symbols=self.symbols, rounds=0,
                       max_ops=max_ops, budget=native_reserve)
        first = native.history[0]
        if first.attempts == budget:
            return native
        extra = self.transfer(new_source, max_ops=max_ops, budget=budget-first.attempts)
        second = extra.history[0]
        code = Code(self.target)
        rules = []
        for op, a, b in zip(new_source.ops, first.program.rules, second.program.rules):
            if b is not None and (a is None or
                    len(code.term(b, op.arity)) < len(code.term(a, op.arity))):
                a = b
            rules.append(a)
        merged = Program(second.program.definitions, tuple(rules))
        bits = len(code.encode(merged, new_source))
        if rules.count(None) == first.program.rules.count(None) and bits >= first.bits:
            merged, bits = first.program, first.bits
        _check(merged, new_source, self.target, _evidence(new_source, self.target, self.symbols))
        final = Stage(merged, bits, bits, first.attempts + second.attempts, 0, second.exhausted)
        return replace(native, history=(first, final))


def learn(source: Language, target: Language, *, symbols=None, max_ops=4,
          budget=20000, rounds=4, _seed=()) -> Writer:
    """Compile source into target. Budget counts candidate applications across passes.

    With a finite carrier the checks are exhaustive. Otherwise the caller supplies
    free generators in an exact algebra where equality is a congruence stable under
    substitution. A few sampled inputs do not meet that contract.
    """
    if (any(type(x) is not int for x in (max_ops, budget, rounds))
            or not 0 <= max_ops <= 16 or budget < 0 or not 0 <= rounds <= 16):
        raise ValueError("need 0..16 operations and rounds, and a nonnegative budget")
    evidence = _evidence(source, target, symbols)
    code = Code(target)
    program = Program(_seed, (None,) * len(source.ops))
    history = []
    spent = 0
    for step in range(rounds + 1):
        patterns = 0
        if step:
            candidate, patterns = abstract(program, source, code)
            if candidate == program:
                break
            program = candidate
            _check(program, source, target, evidence)
        folded_bits = len(code.encode(program, source))
        # Old rules are always available. Give new definitions first chance to
        # provide short witnesses, including for previously unreachable operators.
        env = extend(target, program.definitions)
        ops = tuple(env.values())
        k = len(target.ops)
        ops = ops[k:] + ops[:k]
        rules = list(program.rules)
        exhausted = False
        for n, (rows, goals) in evidence.items():
            answers, used, hit = _search(n, rows, goals.values(), ops, max_ops, budget-spent)
            spent += used
            exhausted |= hit
            for i, op in enumerate(source.ops):
                if op.arity != n:
                    continue
                new = answers.get(goals[op.name])
                if new is not None and (rules[i] is None or
                        len(code.term(new, n)) < len(code.term(rules[i], n))):
                    rules[i] = new
        program = Program(program.definitions, tuple(rules))
        _check(program, source, target, evidence)
        bits = len(code.encode(program, source))
        history.append(Stage(program, bits, folded_bits if step else bits, spent, patterns, exhausted))
    return Writer(source, target, tuple(history), symbols)


@dataclass(frozen=True)
class UrHASA:
    forward: Writer
    backward: Writer

    @staticmethod
    def discover_f45(traces, groups, **options):
        """Propose a repeatable local contrast from anonymous aligned arrays."""
        from .f45 import discover
        return discover(traces, groups, **options)

    @staticmethod
    def primitives(left, right, **options):
        """Discover recurrent paired-view primitives without class labels."""
        from .primitives import SharedPrimitives
        return SharedPrimitives.fit(left, right, **options)

    @staticmethod
    def interventions(left, right, **options):
        """Infer action correspondences from measured effects on paired cases."""
        from .interventions import InterventionMap
        return InterventionMap.fit(left, right, **options)

    @staticmethod
    def online(**options):
        """Infer noise and plan from an empty history under a single budget."""
        from .online import OnlineLanguage
        return OnlineLanguage.fit(**options)

    @staticmethod
    def calibrated(left_rows, right_rows, **options):
        """Learn a transcript allowance from held-out repeats, then choose probes."""
        from .calibrated import CalibratedLanguage
        return CalibratedLanguage.fit(left_rows, right_rows, **options)

    @staticmethod
    def noisy(left_rows, right_rows, **options):
        """Complete noisy observations and plan budgeted experiments."""
        from .noisy import NoisyLanguage
        return NoisyLanguage.fit(left_rows, right_rows, **options)

    @staticmethod
    def discover(left_rows, right_rows, **options):
        """Infer a common language from two sets of (name, inputs, output) rows."""
        from .discovery import CommonLanguage
        return CommonLanguage.discover(left_rows, right_rows, **options)

    @classmethod
    def fit(cls, left, right, **limits):
        """Two independent searches. The same limits apply to each direction."""
        return cls(learn(left, right, **limits), learn(right, left, **limits))

    def require_total(self):
        if self.forward.missing or self.backward.missing:
            raise Untranslated((self.forward.missing, self.backward.missing))
        return self
