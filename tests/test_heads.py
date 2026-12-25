"""Check head lane mapping with row shifts and partially occupied blocks."""
import numpy as np

for shift in range(-31,32):
    scores=[]
    for h in range(2):
        q,k=np.zeros((2,128,64))
        q[:64,:32]=np.sin(np.arange(2048).reshape(64,32)+h)
        k[:64,:32]=np.cos(np.arange(2048).reshape(64,32)*.1+h)
        z=q.flatten()*np.roll(k.flatten(),-shift)
        for d in (1,2,4,8,16,32):
            z+=np.roll(z,-64*d)
        scores.append(z)
    merged=scores[0]+np.roll(scores[1],-32)
    for h,start in enumerate((0,8192-32)):
        np.testing.assert_array_equal(merged[start:start+32],scores[h][:32])
print("PASS all signed diagonals, two heads")
