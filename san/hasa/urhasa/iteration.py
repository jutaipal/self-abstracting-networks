"""Opt-in fixed-depth recurrence x <- body(x, *parameters), using frozen Code."""
from dataclasses import dataclass
from ..polynomial_codec import _gamma
from .abstract import Code
from .terms import Term, unpack


@dataclass(frozen=True)
class Iterate:
    body: Term
    count: int

    def __post_init__(self):
        if type(self.count) is not int or self.count < 1:
            raise ValueError("positive iteration count required")

    def price(self, language, arity, costs):
        """Return prefix word and execution units. One dispatch per iteration.
        Always pass the original language for stable symbol prices.
        """
        ops = {o.name: o for o in language.ops}

        def charge(t):
            if type(t) is int:
                if not 0 <= t < arity:
                    raise ValueError("invalid port")
                return 0
            op, children = unpack(t, ops)
            w = costs[op.name]
            if type(w) is not int or w < 0:
                raise ValueError("invalid execution cost")
            return w + sum(map(charge, children))

        if type(arity) is not int or arity < 1:
            raise ValueError("need state port")
        work = self.count * (1 + charge(self.body))
        tag = '0' if self.count == 1 else '1' + _gamma(self.count - 1)
        return tag + Code(language).term(self.body, arity), work

    def evaluate(self, language, costs, budget, state, *parameters):
        _, work = self.price(language, 1 + len(parameters), costs)
        if type(budget) is not int or budget < work:
            raise ValueError("invalid or insufficient budget")
        for _ in range(self.count):
            state = language.evaluate(self.body, state, *parameters)
        return state
