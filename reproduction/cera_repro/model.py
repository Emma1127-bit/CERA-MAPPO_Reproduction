from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .routing import RoutingEnv,evaluate,repair

class EdgeAttention(nn.Module):
    def __init__(self,d=128,heads=8,ff=512,edge_bias=True):
        super().__init__();self.h=heads;self.d=d;self.dh=d//heads;self.use_edge=edge_bias
        self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d)
        self.edge=nn.Sequential(nn.Linear(5,32),nn.ReLU(),nn.Linear(32,heads))
        self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,ff),nn.ReLU(),nn.Linear(ff,d))
    def forward(self,x,e,adj):
        N=len(x);q,k,v=self.qkv(x).reshape(N,3,self.h,self.dh).permute(1,2,0,3)
        scores=q@k.transpose(-1,-2)/math.sqrt(self.dh)
        if self.use_edge:scores=scores+self.edge(e).permute(2,0,1)-.45*e[:,:,3]-.1*e[:,:,4]
        scores=scores.masked_fill(~adj[None],-torch.inf)
        z=(torch.softmax(scores,dim=-1)@v).transpose(0,1).reshape(N,self.d)
        x=self.norm1(x+self.out(z));return self.norm2(x+self.ff(x))

class CERAReconstruction(nn.Module):
    def __init__(self,d=128,heads=8,layers=4,ff=512,edge_bias=True):
        super().__init__();self.d=d
        self.input=nn.Linear(11,d);self.layers=nn.ModuleList([EdgeAttention(d,heads,ff,edge_bias) for _ in range(layers)])
        self.query=nn.Linear(3*d+6,d);self.key=nn.Linear(d,d)
        self.edge_pointer=nn.Linear(11,1)
        self.critic=nn.Sequential(nn.Linear(3*d+6,d),nn.Tanh(),nn.Linear(d,1))
    def encode(self,g):
        device=next(self.parameters()).device
        x=torch.as_tensor(g.nodes,device=device);e=torch.as_tensor(g.edges,device=device);adj=torch.as_tensor(g.adjacency,device=device)
        h=self.input(x)
        for layer in self.layers:h=layer(h,e,adj)
        return h,e
    def decide(self,g,h,e,obs):
        device=h.device;cs=h[g.m:g.m+g.n];remaining=torch.as_tensor(obs['unserved'],device=device)
        mean=cs[remaining].mean(0) if remaining.any() else cs.mean(0)*0
        dynamic=torch.as_tensor(obs['dynamic'],device=device);global_state=torch.as_tensor(obs['global_state'],device=device)
        # Pool a station with its local corridor neighborhood.
        neighborhood=torch.as_tensor(g.adjacency[obs['station']],device=device)
        station_context=h[neighborhood].mean(0)
        q=self.query(torch.cat([h[obs['current']],station_context,mean,dynamic]))
        logits=self.key(cs)@q/math.sqrt(self.d)
        descriptors=dynamic.expand(g.n,-1)
        logits=logits+self.edge_pointer(torch.cat([e[obs['current'],g.m:g.m+g.n],descriptors],-1)).squeeze(-1)
        mask=torch.as_tensor(obs['mask'],device=device)
        logits=logits.masked_fill(~mask,-torch.inf)
        value=self.critic(torch.cat([h.mean(0),h[:g.m].mean(0),mean,global_state])).squeeze(-1)
        return Categorical(logits=logits),value

@torch.no_grad()
def rollout(model,g,greedy=False,repair_budget=0,repair_seed=0):
    env=RoutingEnv(g);h,e=model.encode(g);records=[]
    while (item:=env.next()) is not None:
        k,mask=item;obs=env.observation(k,mask);dist,val=model.decide(g,h,e,obs)
        a=torch.argmax(dist.logits) if greedy else dist.sample();reward=env.step(k,int(a))
        records.append(dict(obs=obs,action=int(a),old_logp=float(dist.log_prob(a)),old_value=float(val),reward=float(reward)))
    before=evaluate(g,env.routes);routes=env.routes;diag=None
    if repair_budget:
        routes,diag=repair(g,routes,budget=repair_budget,seed=repair_seed)
    after=evaluate(g,routes)
    terminal=env.extra_reward-.30*after['station_cv']-after['violation_penalty']+2.5*after['served_fraction']+before['cost']-after['cost']
    if records:records[-1]['reward']+=terminal
    return records,routes,after,diag

def gae(records,gamma=.99,lam=.95):
    advantages=np.zeros(len(records),np.float32);running=0.;next_value=0.
    for i in range(len(records)-1,-1,-1):
        delta=records[i]['reward']+gamma*next_value-records[i]['old_value']
        running=delta+gamma*lam*running;advantages[i]=running;next_value=records[i]['old_value']
    returns=advantages+np.array([r['old_value'] for r in records],np.float32)
    return advantages,returns

def ppo_update(model,optimizer,episodes,entropy_coef=.015,passes=2):
    collected=[]
    for g,records in episodes:
        if records:
            a,r=gae(records);collected.append((g,records,a,r))
    if not collected:return dict(loss=0.,transitions=0)
    all_adv=np.concatenate([item[2] for item in collected]);mu=float(all_adv.mean());sd=float(all_adv.std())+1e-8
    device=next(model.parameters()).device;loss_values=[]
    for _ in range(passes):
        optimizer.zero_grad();total=sum(len(x[1]) for x in collected);total_loss=0.
        for g,records,adv,ret in collected:
            h,e=model.encode(g);logps=[];values=[];entropies=[]
            for record in records:
                dist,val=model.decide(g,h,e,record['obs']);action=torch.tensor(record['action'],device=device)
                logps.append(dist.log_prob(action));values.append(val);entropies.append(dist.entropy())
            lp=torch.stack(logps);value=torch.stack(values);ent=torch.stack(entropies)
            old=torch.tensor([r['old_logp'] for r in records],device=device)
            advantages=torch.tensor((adv-mu)/sd,device=device);returns=torch.tensor(ret,device=device)
            ratio=torch.exp(lp-old);policy=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
            loss=policy+.5*(value-returns).square().mean()-entropy_coef*ent.mean()
            weight=len(records)/total;(loss*weight).backward();total_loss+=float(loss.detach())*weight
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
        if not torch.isfinite(grad):raise RuntimeError('Non-finite gradient')
        optimizer.step();loss_values.append(total_loss)
    return dict(loss=float(np.mean(loss_values)),transitions=total,advantage_mean=mu,advantage_sd=sd,gradient_norm=float(grad))
