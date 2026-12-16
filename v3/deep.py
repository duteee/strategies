"""Two-head causal dilated temporal CNN + latest information, no padding from the future."""
from common import *
from panels import FULL, SOURCES
from learners import standard, transform, calibration
from flow import T,D
import torch
from torch import nn
import torch.nn.functional as F

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
WIDTH=24
BATCH=1024
EPOCHS=8
SCALE=(.03,.06)


def determinism():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    if DEVICE=="cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False


class Residual(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.lag=2*dilation
        self.conv=nn.Conv1d(WIDTH,WIDTH,3,dilation=dilation)
        self.norm=nn.LayerNorm(WIDTH)
        self.drop=nn.Dropout(.1)

    def forward(self,x):
        # LayerNorm over channels at each timestamp, never over the batch or future times.
        u=self.conv(F.pad(x,(self.lag,0)))
        u=self.norm(u.transpose(1,2)).transpose(1,2)
        return x+self.drop(F.gelu(u))


class TCN(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.tape=nn.Sequential(nn.Conv1d(D,WIDTH,1),*[Residual(d) for d in (1,2,4,8)])
        self.now=nn.Sequential(nn.Linear(n,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(.10))
        self.head=nn.Sequential(nn.Linear(WIDTH+48,32),nn.GELU(),nn.Linear(32,2))

    def forward(self,h,x):
        a=self.tape(h.transpose(1,2))[:,:,-1]
        return self.head(torch.cat([a,self.now(x)],dim=1))


def tensors(z,stats=None,tag=None):
    n=len(z)
    u=np.empty((n,T,D),dtype=np.float16)
    if tag is None:
        which=z.tag.to_numpy()
        assert set(which)<=set(SOURCES)
    else:
        which=np.full(n,tag)
    for k in np.unique(which):
        loc=np.flatnonzero(which==k)
        seq=np.load(STORE/f"{k}_seq.npy",mmap_mode="r")
        ix=z.idx.values[loc]
        for j in range(0,len(loc),8192):
            u[loc[j:j+8192]]=seq[ix[j:j+8192]]
    x=z[FULL].to_numpy(dtype="float32")
    ok=z.flow_ok.values.astype(bool)
    if stats is None:
        # The stride is fixed, reducing RAM used by robust location and scale estimates.
        ids=np.flatnonzero(ok)[::8]
        stats=(standard(x),standard(u[ids].reshape(-1,D)))
    a=torch.from_numpy(transform(x,stats[0])).to(DEVICE)
    h=torch.empty((n,T,D),dtype=torch.float32,device=DEVICE)
    for j in range(0,n,4096):
        s=slice(j,j+4096)
        y=transform(u[s],stats[1])
        y[~ok[s]]=0.
        h[s]=torch.from_numpy(y).to(DEVICE)
    return a,h,stats


@torch.no_grad()
def estimate(net,a,h):
    net.eval()
    y=[]
    for j in range(0,len(a),BATCH):
        s=slice(j,j+BATCH)
        y.append(net(h[s],a[s])[:,1].cpu().numpy())
    return np.concatenate(y)*SCALE[1]


def fit(z,base):
    determinism()
    x,h,stats=tensors(z)
    y=z[["y1","y4"]].to_numpy(dtype=np.float32)
    y=torch.tensor(np.clip(y,-.2,.2)/np.array(SCALE,dtype=np.float32),device=DEVICE)
    assert torch.isfinite(y).all()
    net=TCN(x.shape[1]).to(DEVICE)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.005)
    losses=[]
    for epoch in range(EPOCHS):
        net.train()
        perm=torch.randperm(len(x),device=DEVICE)
        total=torch.zeros((),device=DEVICE)
        for j in range(0,len(x),BATCH):
            idx=perm[j:j+BATCH]
            optimizer.zero_grad(set_to_none=True)
            error=net(h[idx],x[idx])-y[idx]
            loss=(.3*error[:,0].square()+.7*error[:,1].square()).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            total+=loss.detach()*len(idx)
        losses.append(float(total.item()/len(x)))
        print(base.name,DEVICE,"epoch",epoch+1,losses[-1],flush=True)
    np.savez(base/"N_scale.npz",state=stats[0],tape=stats[1])
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},base/"N.pt")
    record=dict(epochs=EPOCHS,batch=BATCH,training_loss=losses,device=DEVICE,
                adapter=torch.cuda.get_device_name(0) if DEVICE=="cuda" else "cpu",
                params=sum(v.numel() for v in net.parameters()),torch=str(torch.__version__))
    (base/"N_training.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    pred=estimate(net,x,h)
    assert np.isfinite(pred).all()
    return calibration(pred)


def predict(z,base,tag):
    determinism()
    net=TCN(len(FULL)).to(DEVICE)
    net.load_state_dict(torch.load(base/"N.pt",map_location=DEVICE,weights_only=True))
    stats=np.load(base/"N_scale.npz")
    parts=[]
    for i in range(0,len(z),32768):
        x,h,_=tensors(z.iloc[i:i+32768],(stats["state"],stats["tape"]),tag)
        parts.append(estimate(net,x,h))
    return np.concatenate(parts)
