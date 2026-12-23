"""An optional cost matrix relative to the displacement of nearby parents."""
import numpy as np
from routing import route


def motion(p, grid, a, adjacency):
    """Row i of adjacency weights the parent displacements visible to i."""
    mass = p.sum(-2)
    offsets = (grid[..., :, None]*p).sum(-2) - mass*a
    num = offsets @ adjacency.T
    den = mass @ adjacency.T
    return np.divide(num,den,out=np.zeros_like(num),where=den>1e-10)


def reroute(h, y, b, links, grid, anchors, first, adjacency, steps=1200):
    shift = 0. if adjacency is None else motion(first,grid,anchors,adjacency)
    target = anchors+shift
    cost = .00025*(1+4*np.abs(grid[:,None]-target[...,None,:]))
    return route(h,y,b,links,penalty=cost,steps=steps)
