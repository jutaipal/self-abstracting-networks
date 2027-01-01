"""Joint code with a single family bit. Both families share the same evaluator."""
from meta_reader import MetaReader
from context_reader import ContextReader
from decoder import evaluate


def decode(bits):
    if not bits or set(bits)-{"0","1"}:
        raise ValueError("invalid model")
    if bits[0]=="0":
        return MetaReader(bits[1:]).read_meta()[:3]
    return ContextReader(bits[1:]).read_context()[:3]
