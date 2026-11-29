import os, json, math, statistics

def med(a):
    return statistics.median(a) if a else 0.0

def robust_clean(t, v):
    # Remove isolated extreme glitches using a local median. Keep boundary points.
    if len(v) < 5: return list(t), list(v)
    out = list(v)
    scale = med([abs(x-med(v)) for x in v]) * 3 + 1e-9
    for i in range(1, len(v)-1):
        m = med(v[max(0,i-2):min(len(v),i+3)])
        if abs(v[i]-m) > max(scale, abs(m)*1.8) and abs(v[i-1]-m) < max(scale,abs(m)*.5) and abs(v[i+1]-m) < max(scale,abs(m)*.5):
            out[i] = m
    return list(t), out

def classify(t, v):
    n=len(v)
    if n < 4: return 'insufficient_data', None
    t,v = robust_clean(t,v)
    # infer floor and active readings. A very low cluster separated from the main signal is downtime.
    sv=sorted(v); q1=sv[max(0,n//4-1)]; q3=sv[min(n-1,3*n//4)]
    floor_cut = q1 + max((q3-q1)*0.18, abs(q3)*0.03, 1e-6)
    active=[i for i,x in enumerate(v) if x>=floor_cut]
    # If values are essentially unimodal, all readings are active.
    if len(active) < n*0.35 or (q3 > 3*q1 and q1 < q3*0.35):
        ai=active
    else: ai=list(range(n))
    if len(ai)<15:
        return 'insufficient_data',None
    at=[t[i] for i in ai]
    if at[-1]-at[0] < 14:
        return 'insufficient_data',None
    av=[v[i] for i in ai]
    # rolling block medians for robust shape
    k=max(3,min(8,len(ai)//10))
    blocks=[]
    for j in range(0,len(ai),k):
        inds=ai[j:j+k]; blocks.append((med([t[x] for x in inds]),med([v[x] for x in inds]),inds))
    if len(blocks)<4: return 'insufficient_data',None
    bvals=[x[1] for x in blocks]
    base=med(bvals[:max(2,len(bvals)//4)]); end=med(bvals[-max(2,len(bvals)//4):])
    rng=max(med([abs(x-base) for x in bvals]), (max(bvals)-min(bvals))*0.1, 1e-9)
    # locate strongest persistent level change
    best=None
    for j in range(2,len(blocks)-2):
        left=med(bvals[:j]); right=med(bvals[j:])
        score=abs(right-left)/(rng+1e-9)
        if best is None or score>best[0]: best=(score,j,left,right)
    # identify rise/fall shape
    peak=max(range(len(bvals)), key=lambda j:bvals[j])
    pre=med(bvals[:max(2,peak//2+1)])
    post=med(bvals[min(len(bvals)-1,peak+1):]) if peak<len(bvals)-1 else bvals[-1]
    peakv=bvals[peak]
    # tail-only change with too few readings is insufficient rule C
    if best:
        j=best[1]; tail_count=sum(len(x[2]) for x in blocks[j:])
        if j>=len(blocks)-2 and tail_count<=5 and at[-1]-blocks[j][0] < 7:
            return 'insufficient_data',None
    if peak < len(bvals)-2 and peakv > base*1.35 and post < base + (peakv-base)*0.40 and peakv-post > max((peakv-base)*0.2, rng):
        onset=blocks[max(0,peak-1)][0]
        return 'spike_recovery', onset
    # sustained rise if monotonic trend dominates and endpoint clearly elevated
    slope=sum((i-(len(bvals)-1)/2)*(x-med(bvals)) for i,x in enumerate(bvals))/max(1,sum((i-(len(bvals)-1)/2)**2 for i in range(len(bvals))))
    if end > base + max(rng*1.4, abs(base)*0.18) and slope>0 and peak >= len(bvals)-2:
        delta=end-base
        j=max(1, min(len(blocks)-1, len(bvals)//2-1))
        return 'sustained_rise', blocks[j][0]
    if end > base*1.5 and peak >= len(bvals)//2:
        j=next((z for z,x in enumerate(bvals) if x>base*1.3), len(bvals)//2)
        return 'step_stable', blocks[j][0]
    if best and best[0]>2.0 and best[3] > best[2]*1.12:
        j=best[1]
        return 'step_stable', blocks[j][0]
    return 'no_change',None

def main():
    idir=os.environ.get('MAKEFUN_INPUT_DIR','.')
    odir=os.environ.get('MAKEFUN_OUTPUT_DIR','.')
    os.makedirs(odir,exist_ok=True)
    for fn in os.listdir(idir):
        if not fn.endswith('.in'): continue
        try:
            d=json.load(open(os.path.join(idir,fn),encoding='utf-8'))
            label,onset=classify(d['timestamps'],d['values'])
            out={'label':label,'onset_time':onset if onset is None or math.isfinite(onset) else None}
            with open(os.path.join(odir,fn[:-3]+'.out'),'w',encoding='utf-8') as f: json.dump(out,f,separators=(',',':'))
        except Exception:
            out={'label':'insufficient_data','onset_time':None}
            with open(os.path.join(odir,fn[:-3]+'.out'),'w') as f: json.dump(out,f)
if __name__=='__main__': main()
