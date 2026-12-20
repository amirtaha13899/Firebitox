window.FirebitoxInference = (function(){
  let MODEL = null, TOK = null, LOADED = false, LOADING = null;

  async function load() {
    if (LOADED) return true;
    if (LOADING) return LOADING;
    LOADING = (async () => {
      const res = await fetch('/model.json');
      MODEL = await res.json();
      TOK = MODEL.tokenizer;
      // flatten 2D weight matrices for matmul
      for (const key in MODEL.weights) {
        const w = MODEL.weights[key];
        if (Array.isArray(w) && Array.isArray(w[0])) {
          MODEL.weights[key] = w.flat();
        }
      }
      TOK.mergeList = Object.entries(TOK.merges).map(([k,v]) => {
        const [a,b] = k.split(',').map(Number);
        return {a,b,nid:v};
      }).sort((x,y) => x.nid - y.nid);
      LOADED = true;
      return true;
    })();
    return LOADING;
  }

  function encodeText(text) {
    const data = new TextEncoder().encode(text);
    let ids = Array.from(data).map(b => 9 + b);
    let changed = true;
    while (changed && ids.length > 1) {
      changed = false;
      let bestIdx=-1, bestNid=Infinity, bestPair=null;
      for (let i=0;i<ids.length-1;i++){
        const m = TOK.mergeList.find(x=>x.a===ids[i] && x.b===ids[i+1]);
        if (m && m.nid < bestNid){ bestNid=m.nid; bestIdx=i; bestPair=m; }
      }
      if (bestPair){
        ids = ids.slice(0,bestIdx).concat([bestPair.nid], ids.slice(bestIdx+2));
        changed = true;
      }
    }
    return [1, ...ids];
  }

  function decodeIds(ids){
    const out = [];
    for (const tid of ids){
      if (tid < 9) continue;
      const hex = MODEL.tokenizer.id_to_bytes[String(tid)];
      if (!hex) continue;
      for (let i=0;i<hex.length;i+=2) out.push(parseInt(hex.substr(i,2),16));
    }
    return new TextDecoder().decode(new Uint8Array(out));
  }

  function matmul(A,B,m,k,n){
    const C = new Array(m*n).fill(0);
    for (let i=0;i<m;i++){
      for (let t=0;t<k;t++){
        const a = A[i*k+t];
        if (a===0) continue;
        for (let j=0;j<n;j++) C[i*n+j] += a * B[t*n+j];
      }
    }
    return C;
  }
  function rmsNorm(x,w,eps){
    const n=x.length; let sq=0;
    for (let i=0;i<n;i++) sq+=x[i]*x[i];
    const inv = 1/Math.sqrt(sq/n + eps);
    return x.map((v,i)=>v*inv*w[i]);
  }
  function silu(x){ return x/(1+Math.exp(-x)); }

  function forwardOne(tokenIds){
    const c = MODEL.config;
    const T = tokenIds.length, D = c.d_model, H = c.n_heads, Dh = D/H, FF = c.d_ff, L = c.n_layers;
    const tokEmb = MODEL.weights['tok_emb.weight'];
    let x = [];
    for (let t=0;t<T;t++){
      const off = tokenIds[t]*D;
      for (let d=0;d<D;d++) x.push(tokEmb[off+d]);
    }
    const cosArr=[], sinArr=[];
    for (let pos=0;pos<T;pos++){
      const cos=[], sin=[];
      for (let d=0;d<Dh;d+=2){
        const angle = pos * (1.0/Math.pow(10000.0, d/Dh));
        cos.push(Math.cos(angle)); sin.push(Math.sin(angle));
      }
      cosArr.push(cos); sinArr.push(sin);
    }
    for (let layer=0;layer<L;layer++){
      const prefix = `blocks.${layer}`;
      let xn=[];
      for (let t=0;t<T;t++){
        const slice = x.slice(t*D,(t+1)*D);
        xn.push(...rmsNorm(slice, MODEL.weights[`${prefix}.norm1.weight`], 1e-6));
      }
      const Wq = MODEL.weights[`${prefix}.attn.q_proj.weight`];
      const Wk = MODEL.weights[`${prefix}.attn.k_proj.weight`];
      const Wv = MODEL.weights[`${prefix}.attn.v_proj.weight`];
      const Wo = MODEL.weights[`${prefix}.attn.o_proj.weight`];
      const Q = matmul(xn, Wq, T, D, D);
      const K = matmul(xn, Wk, T, D, D);
      const V = matmul(xn, Wv, T, D, D);
      for (let t=0;t<T;t++){
        for (let h=0;h<H;h++){
          const off = h*Dh;
          for (let i=0;i<Dh/2;i++){
            const q1=Q[t*D+off+i], q2=Q[t*D+off+(Dh/2)+i];
            const c=cosArr[t][i], s=sinArr[t][i];
            Q[t*D+off+i]=q1*c - q2*s;
            Q[t*D+off+(Dh/2)+i]=q1*s + q2*c;
          }
          for (let i=0;i<Dh/2;i++){
            const k1=K[t*D+off+i], k2=K[t*D+off+(Dh/2)+i];
            const c=cosArr[t][i], s=sinArr[t][i];
            K[t*D+off+i]=k1*c - k2*s;
            K[t*D+off+(Dh/2)+i]=k1*s + k2*c;
          }
        }
      }
      const scale = 1/Math.sqrt(Dh);
      const attnOut = new Array(T*D).fill(0);
      for (let h=0;h<H;h++){
        const off = h*Dh;
        for (let tq=0;tq<T;tq++){
          const scores=[]; let maxS=-Infinity;
          for (let tk=0;tk<=tq;tk++){
            let dot=0;
            for (let d=0;d<Dh;d++) dot += Q[tq*D+off+d]*K[tk*D+off+d];
            const s = dot*scale; scores.push(s);
            if (s>maxS) maxS=s;
          }
          let sumExp=0;
          const exps = scores.map(s=>{const e=Math.exp(s-maxS);sumExp+=e;return e;});
          for (let d=0;d<Dh;d++){
            let acc=0;
            for (let tk=0;tk<=tq;tk++) acc += (exps[tk]/sumExp)*V[tk*D+off+d];
            attnOut[tq*D+off+d]=acc;
          }
        }
      }
      const attnProj = matmul(attnOut, Wo, T, D, D);
      for (let i=0;i<T*D;i++) x[i]+=attnProj[i];
      let xn2=[];
      for (let t=0;t<T;t++){
        const slice = x.slice(t*D,(t+1)*D);
        xn2.push(...rmsNorm(slice, MODEL.weights[`${prefix}.norm2.weight`], 1e-6));
      }
      const FFd = c.d_ff;
      const Wgate = MODEL.weights[`${prefix}.ffn.gate.weight`];
      const Wup = MODEL.weights[`${prefix}.ffn.up.weight`];
      const Wdown = MODEL.weights[`${prefix}.ffn.down.weight`];
      const gate = matmul(xn2, Wgate, T, D, FFd);
      const up = matmul(xn2, Wup, T, D, FFd);
      const hidden = gate.map((g,i)=>silu(g)*up[i]);
      const ffnOut = matmul(hidden, Wdown, T, FFd, D);
      for (let i=0;i<T*D;i++) x[i]+=ffnOut[i];
    }
    const wF = MODEL.weights['norm_f.weight'];
    let xFinal=[];
    for (let t=0;t<T;t++){
      const slice = x.slice(t*D,(t+1)*D);
      xFinal.push(...rmsNorm(slice, wF, 1e-6));
    }
    const last = xFinal.slice((T-1)*D, T*D);
    const Wemb = MODEL.weights['tok_emb.weight'];
    const vocab = c.vocab_size;
    const logits = new Array(vocab).fill(0);
    for (let v=0;v<vocab;v++){
      let dot=0;
      const off = v*D;
      for (let d=0;d<D;d++) dot += last[d]*Wemb[off+d];
      logits[v]=dot;
    }
    return logits;
  }

  function softmax(arr){
    const max = Math.max(...arr);
    const exps = arr.map(x=>Math.exp(x-max));
    const sum = exps.reduce((a,b)=>a+b,0);
    return exps.map(e=>e/sum);
  }

  async function generate(prompt, maxNew, temperature, onToken){
    await load();
    let full = `<user>${prompt}</user>\n<assistant>`;
    const ids = encodeText(full);
    const generated = [];
    const eosId = 2;
    for (let step=0; step<maxNew; step++){
      const ctx = ids.length > 128 ? ids.slice(-128) : ids.slice();
      const logits = forwardOne(ctx);
      const scaled = logits.map(l => l / Math.max(temperature, 1e-5));
      const indexed = scaled.map((v,i)=>({v,i})).sort((a,b)=>b.v-a.v);
      const topK = indexed.slice(0,40);
      const minVal = topK[topK.length-1].v;
      const filtered = scaled.map(v => v < minVal ? -Infinity : v);
      const probs = softmax(filtered);
      let r = Math.random();
      let chosen = 0;
      for (let i=0;i<probs.length;i++){ r -= probs[i]; if (r<=0){chosen=i;break;} }
      if (chosen === eosId) break;
      ids.push(chosen);
      generated.push(chosen);
      if (onToken) {
        const partial = decodeIds(generated);
        onToken(partial);
      }
    }
    return decodeIds(generated);
  }

  return { load, generate, isLoaded: () => LOADED };
})();
