"""Independent, batched causal reference for the synthetic C1 fixture. Requires NumPy and Node."""
import io
import struct
import subprocess
from pathlib import Path
import numpy as np

def decode():
    raw = subprocess.check_output(['node', str(Path(__file__).with_name('fixture.cjs'))])
    f = io.BytesIO(raw)
    assert f.read(8) == b'AURLIS03'
    def read(): return struct.unpack('<I', f.read(4))[0]
    def string(): return f.read(read()).decode('utf-8')
    v,d,h,l,b,ff,kind,v2 = [read() for _ in range(8)]
    tokens = [string() for _ in range(v)]
    merges = [(string(), string()) for _ in range(read())]
    n = read()
    assert n == 5429005
    def take(*shape):
        return np.frombuffer(f.read(4*int(np.prod(shape))), dtype='<f4').reshape(shape)
    emb = take(v,d)
    pos = take(b,d)
    blocks = []
    for _ in range(l):
        g1,b1 = take(d),take(d)
        q,k,val,o = (take(d,d) for _ in range(4))
        g2,b2 = take(d),take(d)
        up,bu,down,bd = take(d,ff),take(ff),take(ff,d),take(d)
        blocks.append((g1,b1,q,k,val,o,g2,b2,up,bu,down,bd))
    gf,bf,wo,bo = take(d),take(d),take(d,v),take(v)
    def norm(x,g,bias):
        z=x-x.mean(axis=1, keepdims=True)
        return z/np.sqrt((z*z).mean(axis=1,keepdims=True)+1e-5)*g+bias
    def forward(ids):
        t = len(ids)
        x = emb[ids] + pos[:t]
        for g1,b1,wq,wk,wv,o,g2,b2,up,bu,down,bd in blocks:
            z=norm(x,g1,b1)
            q,k,val = [(z@w).reshape(t,h,d//h).transpose(1,0,2) for w in (wq,wk,wv)]
            scores=q@k.transpose(0,2,1)/np.float32((d//h)**0.5)
            scores[:,np.triu_indices(t,k=1)[0],np.triu_indices(t,k=1)[1]]=-np.inf
            scores=np.exp(scores-scores.max(axis=2,keepdims=True))
            scores/=scores.sum(axis=2,keepdims=True)
            x=x+(scores@val).transpose(1,0,2).reshape(t,d)@o
            y=norm(x,g2,b2)@up+bu
            gelu=0.5*y*(1+np.tanh(0.7978846*(y+0.044715*y**3)))
            x=x+gelu@down+bd
        return norm(x,gf,bf)[-1]@wo+bo
    ids = [tokens.index(t) for t in ['ab','ab',' ', 'cd','é','<|unk|>']]
    print('ids',ids)
    for _ in range(5):
        values=forward(ids)
        token=int(values.argmax())
        print(token, repr(tokens[token]), values[[0,5,14,1000,1292,token]].tolist())
        ids.append(token)
    ids = [tokens.index(' ')]*126 + [tokens.index('ab'), tokens.index('cd')]
    for _ in range(3):
        values=forward(ids[-128:])
        token=int(values.argmax())
        print('window',token,repr(tokens[token]))
        ids.append(token)
if __name__ == '__main__': decode()
