"""Generate a tiny deterministic F32 checkpoint and independent NumPy oracle.

Development-only numpy/safetensors dependencies; Rust tests consume checked-in
outputs and do not execute this script or any remote model code.
"""
from pathlib import Path
import json
import numpy as np
from safetensors.numpy import save_file

root=Path(__file__).resolve().parents[1]/'tests/data/lfm3'
root.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(42)
h,intermediate,heads,kv,dim,vocab=8,12,2,1,4,13
kinds=['conv','full_attention','sliding_attention']
config=dict(model_type='lfm3',architectures=['Lfm3ForCausalLM'],hidden_size=h,intermediate_size=intermediate,
 num_hidden_layers=len(kinds),num_attention_heads=heads,num_key_value_heads=kv,head_dim=dim,vocab_size=vocab,
 max_position_embeddings=32,tie_word_embeddings=True,conv_L_cache=3,conv_bias=False,norm_eps=1e-5,
 use_sandwich_norm=True,layer_types=kinds,sliding_window=2,
 rope_parameters={kind:dict(rope_type='default',rope_theta=10000,partial_rotary_factor=.5 if kind=='full_attention' else 1.) for kind in kinds if kind!='conv'})
w={}
def matrix(name,shape):w[name]=rng.normal(0,.2,shape).astype(np.float32)
def norm(name,size):w[name]=(1+rng.normal(0,.1,size)).astype(np.float32)
matrix('model.embed_tokens.weight',(vocab,h));norm('model.embedding_norm.weight',h)
for i,kind in enumerate(kinds):
 p=f'model.layers.{i}'
 for name in ['operator_norm','ffn_norm','post_operator_norm','post_ffn_norm']:norm(f'{p}.{name}.weight',h)
 for name,shape in [('w1',(intermediate,h)),('w3',(intermediate,h)),('w2',(h,intermediate))]:matrix(f'{p}.feed_forward.{name}.weight',shape)
 if kind=='conv':
  for name,shape in [('in_proj',(3*h,h)),('out_proj',(h,h)),('conv',(h,1,3))]:matrix(f'{p}.conv.{name}.weight',shape)
 else:
  for name,shape in [('q_proj',(heads*dim,h)),('k_proj',(kv*dim,h)),('v_proj',(kv*dim,h)),('o_proj',(h,heads*dim)),('gate_proj',(heads,h))]:matrix(f'{p}.self_attn.{name}.weight',shape)
  norm(f'{p}.self_attn.q_norm.weight',dim);norm(f'{p}.self_attn.k_norm.weight',dim)
def rms(x,weight):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(config['norm_eps']))*weight
def oracle(tokens):
 x=w['model.embed_tokens.weight'][tokens]
 for i,kind in enumerate(kinds):
  p=f'model.layers.{i}';n=rms(x,w[p+'.operator_norm.weight'])
  if kind=='conv':
   b,c,z=np.split(n@w[p+'.conv.in_proj.weight'].T,3,axis=-1);z=b*z;y=np.zeros_like(z)
   for t in range(len(tokens)):
    for lag in range(min(3,t+1)):y[t]+=z[t-lag]*w[p+'.conv.conv.weight'][:,0,2-lag]
   y=(y*c)@w[p+'.conv.out_proj.weight'].T
  else:
   a=p+'.self_attn.'
   q=rms((n@w[a+'q_proj.weight'].T).reshape(-1,heads,dim),w[a+'q_norm.weight'])
   k=rms((n@w[a+'k_proj.weight'].T).reshape(-1,kv,dim),w[a+'k_norm.weight'])
   v=(n@w[a+'v_proj.weight'].T).reshape(-1,kv,dim)
   rope=config['rope_parameters'][kind];angles=int(dim*rope['partial_rotary_factor'])//2
   freq=np.zeros(dim//2,dtype=np.float32);freq[:angles]=1/np.float32(rope['rope_theta'])**(2*np.arange(angles,dtype=np.float32)/dim)
   phase=np.arange(len(tokens),dtype=np.float32)[:,None,None]*freq[None,None,:]
   def rotate(value):
    first,last=np.split(value,2,axis=-1)
    return np.concatenate([first*np.cos(phase)-last*np.sin(phase),last*np.cos(phase)+first*np.sin(phase)],axis=-1)
   q,k=rotate(q),rotate(k);result=np.zeros_like(q)
   for t in range(len(tokens)):
    start=max(0,t-1) if kind=='sliding_attention' else 0
    for head in range(heads):
     group=head//(heads//kv);scores=k[start:t+1,group]@q[t,head]/np.sqrt(np.float32(dim));scores=np.exp(scores-np.max(scores));scores/=scores.sum()
     result[t,head]=scores@v[start:t+1,group]
   gate=1/(1+np.exp(-(n@w[a+'gate_proj.weight'].T)))
   y=(result*gate[:,:,None]).reshape(-1,h)@w[a+'o_proj.weight'].T
  x=x+rms(y,w[p+'.post_operator_norm.weight'])
  n=rms(x,w[p+'.ffn_norm.weight']);a=n@w[p+'.feed_forward.w1.weight'].T;b=n@w[p+'.feed_forward.w3.weight'].T
  y=(a/(1+np.exp(-a))*b)@w[p+'.feed_forward.w2.weight'].T
  x=x+rms(y,w[p+'.post_ffn_norm.weight'])
 return (rms(x[-1:],w['model.embedding_norm.weight'])@w['model.embed_tokens.weight'].T)[0].tolist()
sequences=[[1],[1,2],[1,2,3],[1,2,3,4,5,6],[2,3,1]]
(root/'config.json').write_text(json.dumps(config,indent=2)+'\n')
(root/'tokenizer.json').write_text('{}\n')
save_file(w,str(root/'model.safetensors'))
(root/'expected.json').write_text(json.dumps([{'tokens':tokens,'logits':oracle(tokens)} for tokens in sequences],indent=2)+'\n')
print(root)
