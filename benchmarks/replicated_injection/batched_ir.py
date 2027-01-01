"""Lower the writer's RSGL v0.2 subset to a shared, dense batch of graphs.

No block diagonal embedding. The plan returns values only. It does not
substitute for a traced or metered execution. Unsupported nodes fail closed.
"""
from dataclasses import dataclass
import numpy as np
from benchmarks.rsgl_v02 import rsgl_v02_lang as ir
from graph_writer import BASE


@dataclass(frozen=True)
class BatchPlan:
    instructions: tuple
    outputs: tuple

    def __call__(self,adjacency,x):
        a=np.asarray(adjacency,dtype=np.float64)
        x=np.asarray(x,dtype=np.float64)
        if (x.ndim!=2 or not x.size or a.shape!=(*x.shape,x.shape[1]) or
            not np.isfinite(x).all() or not np.isfinite(a).all() or np.any(a<0)):
            raise ValueError("expected finite equal-size graphs and nonnegative edges")
        with np.errstate(invalid="raise",over="raise",divide="raise"):
            degree=a.sum(axis=-1)
            denom=np.maximum(degree,1.)
            values=[]
            for op,args in self.instructions:
                if op=="input":
                    val=x
                elif op=="inject":
                    i,j,alpha,weights=args
                    b=values[i]
                    z=values[j]
                    w0,w1,w2,w3=weights
                    val=b+alpha*(w0*z+w1*(np.clip(z,-1e3,1e3)**2)+w2*(b*z)+w3)
                elif op=="mul":
                    val=values[args[0]]*values[args[1]]
                else:
                    v=values[args[0]]
                    if op=="nbr_mean" or op=="nbr_diff":
                        m=(a@v[...,None])[...,0]/denom
                        val=m if op=="nbr_mean" else v-m
                    elif op=="nbr_max":
                        mx=np.where(a>.5,v[:,None,:],-1e9).max(axis=-1)
                        val=np.where(degree>.5,np.maximum(v,mx),v)
                    elif op=="threshold_mask":
                        # Summation order around a threshold can flip a bit.
                        if self.instructions[args[0]][0]!="input" and np.any(np.abs(v-.5)<1.e-11):
                            raise ArithmeticError("computed threshold boundary, use reference")
                        val=(v>.5).astype(float)
                    elif op=="sq":
                        val=np.clip(v,-1.e3,1.e3)**2
                    elif op=="mask_to_scalar":
                        val=v
                    else:
                        raise RuntimeError(op)
                values.append(val)
        return np.stack([values[i] for i in self.outputs],axis=-1)


def lower(*programs):
    """Resolve lexical variables before sharing identical pure instructions."""
    if not programs:
        raise ValueError("no programs")
    numbers={}
    def intern(op,*args):
        return numbers.setdefault((op,args),len(numbers))
    def visit(node,env):
        if isinstance(node,ir.InputField) and node.name=="x":
            return intern("input")
        if isinstance(node,ir.VarRef):
            return env[node.name]
        if isinstance(node,ir.LetStage):
            i=visit(node.stage_expr,env)
            return visit(node.body,env|{node.site_id:i})
        if isinstance(node,ir.UnaryOp) and node.op in {
                "nbr_mean","nbr_diff","nbr_max","sq","threshold_mask","mask_to_scalar"}:
            return intern(node.op,visit(node.arg,env))
        if isinstance(node,ir.BinaryOp) and node.op=="mul":
            return intern(node.op,visit(node.left,env),visit(node.right,env))
        if isinstance(node,ir.ShadowInject) and node.mode=="adaptable_residual":
            base=visit(node.base_expr,env)
            if abs(node.gate_alpha)<1.e-12:
                return base
            if len(node.adapt_weights)!=4 or not np.isfinite([node.gate_alpha,*node.adapt_weights]).all():
                raise ValueError("invalid adaptation")
            return intern("inject",base,visit(node.inject_expr,env),
                          float(node.gate_alpha),tuple(node.adapt_weights))
        raise NotImplementedError(repr(node))
    out=[]
    for program in programs:
        if ir.typecheck_expr(program)!=ir.GType.NODE_SCALAR:
            raise TypeError("expected a scalar for every node")
        out.append(visit(program,{}))
    return BatchPlan(tuple(numbers),tuple(out))


def compile_recipe(recipe):
    scale=float(recipe.gate)
    if not 0.<=scale<=1.:
        raise ValueError("invalid gate")
    edit=recipe.edit
    plan=lower(BASE,edit.program(1),edit.program(-1)) if scale else lower(BASE)
    def evaluate(a,x):
        y=plan(a,x)
        if not scale:
            return np.zeros((*y.shape[:2],2))
        return scale*(y[...,1:]-y[...,0:1])
    return evaluate
