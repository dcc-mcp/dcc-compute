from pathlib import Path
import numpy as np,json,hashlib,sys
D=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else Path.cwd();n=int(sys.argv[1]);ref=D/f'{n}-csr.rows'
ps=np.fromfile(str(ref)+'.points',dtype=np.dtype([('id','<u4'),('p','<f8',(3,))],align=False));assert len(ps)==n and len(np.unique(ps['id']))==n and np.isfinite(ps['p']).all()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()
sh={m:sha(D/f'{n}-{m}.rows') for m in ('csr','stream')};assert len(set(sh.values()))==1,sh
r=np.memmap(ref,dtype='<u4',mode='r');offs=np.empty(n+1,dtype=np.int64);offs[0]=0;count=0
for i in range(n):
 c=int(r[offs[i]]);offs[i+1]=offs[i]+1+c;count+=c
assert offs[-1]==len(r);ids=np.unique(np.concatenate([np.linspace(0,n-1,24,dtype=int),np.random.default_rng(8271).integers(0,n,8)]));p=ps['p'];original=ps['id'];
for i in ids:
 d=(p-p[i])/2.0;d2=d[:,0]*d[:,0]+d[:,1]*d[:,1]+d[:,2]*d[:,2];gt=np.sort(original[(d2<=1)&(np.arange(n)!=i)]);row=r[offs[i]+1:offs[i+1]];assert np.array_equal(gt,row),(i,gt,row)
res={'n':n,'canonical_sha':sh,'row_bytes':ref.stat().st_size,'points_sha':sha(Path(str(ref)+'.points')),'directed_neighbors':count,'brute_force_rows':len(ids),'sampled_source_ids':original[ids].tolist(),'exact_equal':True};(D/f'{n}-equivalence.json').write_text(json.dumps(res,indent=2));print(json.dumps(res))
