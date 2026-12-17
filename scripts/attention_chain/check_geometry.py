import json
import numpy as np
from attention_chain.geometry import graph,neighborhoods,rigid_transfer
p=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,.01],[1,0,.01],[1,1,.01],[0,1,.01]],float)
f=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
g,labels,_=graph(p,f);ids=np.arange(8);nb,w,sigma=neighborhoods(g,p,ids,k=4)
assert np.all((labels[nb]==labels[:,None]) | (w==0))
target=p.copy();target[:4]+=[.2,.3,.4];target[4:]+=[-.1,-.2,-.3]
v,fall=rigid_transfer(p,p,target[None],nb,w)
assert fall==[0],fall
np.testing.assert_allclose(v[0],target,atol=1e-7)
a=.6;r=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
target=p@r.T+[.1,.2,.3]
v,fall=rigid_transfer(p,p,target[None],nb,w)
assert fall==[0],fall
np.testing.assert_allclose(v[0],target,atol=1e-7)
# Deliberately rank-deficient neighborhoods must use translation, never unstable rotation.
nb=np.zeros((8,1),int);w=np.ones((8,1))
v,fall=rigid_transfer(p,p,np.asarray([p+[.1,.2,.3]]),nb,w)
assert fall==[8];np.testing.assert_allclose(v[0],p+[.1,.2,.3],atol=1e-7)
print(json.dumps({'rigid_rotation_translation':True,'disconnected_components_no_leak':True,'rank_deficient_translation_fallback':True}))
