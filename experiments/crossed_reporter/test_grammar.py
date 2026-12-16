from grammar import *
if __name__=='__main__':
 r=np.random.default_rng(42);ms,types=setup(20261224);a=contexts(r,types);s,y,f=generate(r,400,a,ms)
 assert np.allclose(np.mean(gates(a)[:,RG]>0,axis=0),[.1,.2,.4])
 assert np.array_equal(pair_features(s,ms,RULES),pair_features(3-s[:,::-1],ms,RULES))
 keys,x=pair_bank(s,ms)
 assert np.array_equal(x.toarray(),pair_features(s,ms,keys))
 print('passed')
