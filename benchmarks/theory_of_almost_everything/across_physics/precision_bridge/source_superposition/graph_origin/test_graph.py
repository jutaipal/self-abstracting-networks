import unittest
import numpy as np
from san.hasa.urhasa import Inconsistent
from extract import translate,derive,kernel
from terrain import ports,layout


class GraphTests(unittest.TestCase):
    def test_anonymous_table(self):
        obs,(a,b) = ports(77301)
        d = translate(obs)
        self.assertEqual(d["slopes"],{a:1,b:-1})
        self.assertEqual(len(d["maps"]),4)
        self.assertEqual(len(d["questions"]),0)
        self.assertEqual(d["core"],25)

    def test_contradiction(self):
        rows,_ = ports(77302)
        op,pair,value = rows[0]
        corrupt = (op,pair,"v0" if value!="v0" else "v1")
        with self.assertRaises(Inconsistent):
            translate(rows+[corrupt])

    def test_disconnected_and_redundant(self):
        self.assertEqual(kernel([[0,0,0]]),[(1,0,0),(0,1,0),(0,0,1)])
        self.assertEqual(kernel([[2,3],[4,6]]),[(3,-2)])
        self.assertEqual(kernel([[1,0],[0,1]]),[])

    def test_finite_lift_ambiguity(self):
        obs,ops = ports(77303)
        edges,_,_ = layout(77303,2,ops)
        d = translate(obs)
        z, = derive(edges,d)
        slopes = d["slopes"]
        # Change just one endpoint operation by 5 windings. Invisible on Z5,
        # observable on a continuum. Finite observations cannot exclude it.
        node,op = edges[0][0]
        v = [sum(slopes[name] for i,name in edge if i==node) for edge in edges]
        u = v.copy()
        u[0] += 5
        self.assertEqual(np.dot(z,v),0)
        self.assertEqual(np.dot(z,u)%5,0)
        self.assertNotEqual(np.dot(z,u),0)

    def test_geometry_alias(self):
        obs,ops = ports(77304)
        edges,order,_ = layout(77304,2,ops)
        d = translate(obs)
        v, = derive(edges,d)
        x = np.array([.5,.75,.625,.375])[order]
        self.assertEqual(x@v,0)
        y = np.hypot(x,np.array([0.,.25,.25,0.])[order])
        self.assertGreater(abs(y@v),.001)
        self.assertAlmostEqual((1/y+3)@v,(1/y)@v)

    def test_rescaling_matches_every_interference(self):
        x = np.linspace(-12,12,10001)
        for scale,rate in ((-1,1),(.5,2),(-.5,2)):
            np.testing.assert_array_equal(np.cos(x),np.cos(rate*scale*x))


if __name__=="__main__":
    unittest.main()
