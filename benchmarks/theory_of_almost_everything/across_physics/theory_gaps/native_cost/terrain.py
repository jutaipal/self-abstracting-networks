"""Independent four-symbol executor. No access to the planner's predictions."""
from functools import lru_cache
from itertools import product

STEPS = {"F": (1,), "B": (-1,), "FB": (1, -1)}


def execute(initial, program):
    state = initial
    for step in program:
        state = (state + step) % 4
    return state


@lru_cache(None)
def compile_cell(machine, target):
    # Enumerate executable programs, testing the whole state transition.
    for length in range(4):
        for word in product(STEPS[machine], repeat=length):
            if all(execute(i, word) == (i + target) % 4 for i in range(4)):
                return word
    raise ValueError("unrealizable target")


def observe(machine, reference, tasks, offset, slope, error, pad=False):
    """Return raw counters, terminal states and a noisy signed cost difference."""
    if pad and machine != "FB":
        raise ValueError("padding control requires the two-way machine")
    emitted = performed = 0
    answers = []
    for task in tasks:
        input_state = len(answers) % 4
        program = compile_cell(machine, task)
        written = compile_cell(reference, task)
        left = execute(input_state, program)
        right = execute(input_state, written)
        assert left == right == (input_state + task) % 4
        answers.append(left)
        emitted += len(written)
        performed += len(program)
        if pad and task == 3:
            performed += 2
    # Nonnegative physical counters. Offset and slope are common within a batch.
    writing = emitted + max(offset, 0) + len(tasks) * max(slope, 0)
    running = performed + max(-offset, 0) + len(tasks) * max(-slope, 0)
    return writing, running, tuple(answers), writing - running + error
