"""Verify all signed offsets, including padding and residual partial sums."""
import numpy as np

q,k=np.sin(np.arange(2*2*32*64).reshape(2,2,32,64)*.231)
ref=q@k.transpose(0,2,1)
a,b=np.zeros((2,2,128,64))
a[:,:64,:32]=q.transpose(0,2,1)
b[:,:64,:32]=k.transpose(0,2,1)
buf=[]
for s in range(-31,32):
    v=a.reshape(2,-1)*np.roll(b.reshape(2,-1),-s,axis=1)
    for step in (1,2,4,8,16,32):
        v+=np.roll(v,-64*step,axis=1)
    pair=v[0]+np.roll(v[1],-32)
    pair[32:-32]=0
    buf.append(pair)
for step in (1,2,4,8,16,32):
    buf=[x+np.roll(buf[i+1],-64*step) if i+1<len(buf) else x
         for i,x in enumerate(buf) if i%2==0]
got=np.empty_like(ref)
for h,r,j in np.ndindex(ref.shape):
    got[h,r,j]=buf[0][(r-h*32-(j-r+31)*64)%8192]
np.testing.assert_allclose(got,ref,rtol=0,atol=1e-9)
print(got.size,np.max(abs(got-ref)),got.size/8192,got.size/(8192*126))
