"""CPU checks and reductions shared by the stock G1 suites and X-Ray."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from freeze import Geometry


def save(path, data):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def stats(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return None
    return dict(n=len(v), mean=float(v.mean()), p50=float(np.percentile(v, 50)),
                p95=float(np.percentile(v, 95)), max=float(v.max()))


class Checker(Geometry):
    """Test every returned sample using FP64 URDF FK, the scene box and allowed sphere pairs."""
    def __init__(self, root, dim):
        super().__init__(root, dim)
        counts = np.array([len(self.local[n]) for n in self.links])
        self.offset = np.r_[0, np.cumsum(counts)]
        ids = np.repeat(np.arange(len(counts)), counts)
        self.pairs = np.unique(np.stack((ids[self.a], ids[self.b]), axis=1), axis=0)

    def overlapping(self, pts):
        # Cull disjoint link bounding boxes, then evaluate every remaining sphere pair.
        r = self.radii[None,:,None]
        lo = np.minimum.reduceat(pts-r, self.offset[:-1], axis=1)
        hi = np.maximum.reduceat(pts+r, self.offset[:-1], axis=1)
        a,b = self.pairs.T
        active = np.all((hi[:,a] >= lo[:,b]) & (hi[:,b] >= lo[:,a]), axis=2)
        bad = np.zeros(len(pts), dtype=bool)
        for idx in np.flatnonzero(active.any(axis=0)):
            i,j = self.pairs[idx]
            s,t = slice(*self.offset[i:i+2]),slice(*self.offset[j:j+2])
            rows = np.flatnonzero(active[:,idx] & ~bad)
            if len(rows):
                delta = pts[rows,s,None,:] - pts[rows,None,t,:]
                limit = self.radii[s,None] + self.radii[None,t]
                bad[rows] |= (np.einsum('...i,...i->...',delta,delta) < limit**2).any(axis=(1,2))
        return bad

    def validate(self, q, target, *, extra_nonfinite=()):
        q = np.asarray(q, dtype=np.float64)
        assert len(q) and q.shape[1:] == (len(self.names),)
        bad = {k: np.zeros(len(q), dtype=bool) for k in CATEGORIES}
        bad['nonfinite'] = ~np.isfinite(q).all(axis=1)
        for idx in extra_nonfinite:
            bad['nonfinite'][idx] = True
        for i in range(0,len(q),128):
            chunk = q[i:i+128]
            finite = np.isfinite(chunk).all(axis=1)
            indices = i + np.flatnonzero(finite)
            chunk = chunk[finite]
            if not len(chunk):
                continue
            bad['joint_limit'][indices] = ((chunk < self.lo) | (chunk > self.hi)).any(axis=1)
            frames = self.frames(chunk)
            pts = np.concatenate([self.local[n] @ frames[n][0].transpose(0,2,1) + frames[n][1][:,None,:]
                                  for n in self.links], axis=1)
            delta = abs(pts - self.table['pose'][:3]) - np.array(self.table['dims']) / 2
            bad['collision'][indices] = (np.linalg.norm(np.maximum(delta,0),axis=2) < self.radii).any(axis=1)
            bad['self_collision'][indices] = self.overlapping(pts)
        counts = {k:int(mask.sum()) for k,mask in bad.items()}
        indices = {k:np.flatnonzero(mask).tolist() for k,mask in bad.items() if counts[k]}
        result = dict(samples=len(q), violations=counts, violation_samples=indices)
        if not np.isfinite(q[-1]).all():
            return dict(result,pos_err_mm=None,rot_err_deg=None,per_tool_mm=None,per_tool_deg=None)
        frames = self.frames(np.stack((q[-1],target)))
        pos,rot = [],[]
        for name in self.meta['tool_frames']:
            R,x = frames[name]
            pos.append(float(np.linalg.norm(x[0]-x[1])*1000))
            rot.append(float(np.degrees(np.arccos(np.clip((np.trace(R[0].T @ R[1])-1)/2,-1,1)))))
        return dict(result,pos_err_mm=max(pos),rot_err_deg=max(rot),
                    per_tool_mm=pos,per_tool_deg=rot)


CATEGORIES = ('nonfinite','joint_limit','collision','self_collision')


def annotate(row):
    """Count states by category and reject each affected request only once."""
    counts = Counter(dict.fromkeys(CATEGORIES,0))
    ok = row['success']
    verified = ok.copy()
    bad_outputs = {j for indices in row.get('nonfinite_fields',{}).values() for j in indices}
    for j in bad_outputs:
        verified[j] = False
    seen = set()
    for solution in row['solutions']:
        j = solution.get('batch_index',0)
        if j in seen or not ok[j]:
            raise ValueError('Invalid or duplicate solution index')
        seen.add(j)
        bad = solution['violations']
        counts.update(bad)
        if bad['nonfinite']:
            bad_outputs.discard(j)
        if any(bad.values()):
            verified[j] = False
    if len(seen) != sum(ok):
        raise ValueError('Missing validation for a solver success')
    # A nonfinite scalar or failed output has no corresponding bad path sample.
    counts['nonfinite'] += len(bad_outputs)
    if row.get('start_mismatch') or row.get('invalid_duration'):
        verified[0] = False
    row.update(violations=dict(counts),verified_success=verified,
               validation_passed=not any(counts.values()) and ok==verified)
    return row


def totals(items):
    counts = Counter(dict.fromkeys(CATEGORIES,0))
    for item in items:
        counts.update(item['violations'])
    return dict(violations=dict(counts), validation_passed=all(r['validation_passed'] for r in items))


def summary(rows):
    checked = [s for r in rows for s in r['solutions']]
    aggregate = totals(rows)
    verified = sum(sum(r['verified_success']) for r in rows)
    return dict(success=len(checked), verified_success=verified,invalid_success=len(checked)-verified,
                total=sum(len(r['success']) for r in rows), calls=len(rows),
                violation_rows=[r['idx'] for r in rows if not r['validation_passed']],
                plan_ms=stats(r['plan_ms'] for r in rows),
                planned_duration_s=stats(r.get('planned_duration_s') for r in rows),
                pos_err_mm=stats(s['pos_err_mm'] for s in checked),
                rot_err_deg=stats(s['rot_err_deg'] for s in checked),
                attempts=stats(r.get('attempts') for r in rows),
                attempt_histogram=dict(Counter(str(r['attempts']) for r in rows if 'attempts' in r)),
                checked_states=sum(s['samples'] for s in checked),**aggregate,
                timed_graph={k:sum(r['graph'][k] for r in rows) for k in ('captures','fallbacks','replays')})


def parse_profile(directory, wall_ms):
    files=list(Path(directory).rglob('kernel_details.csv'))
    if len(files)!=1:
        raise RuntimeError(f'Expected one kernel_details.csv: {files}')
    events=[]
    by_name=defaultdict(list)
    with files[0].open(encoding='utf-8-sig',newline='') as fp:
        reader=csv.DictReader(fp)
        cols=reader.fieldnames
        start=next(c for c in cols if 'start time' in c.lower())
        duration=next(c for c in cols if 'duration' in c.lower())
        name=next(c for c in cols if c.lower() in ('name','kernel name','op name'))
        for row in reader:
            a=float(row[start].strip())
            d=float(row[duration].strip())
            if not math.isfinite(a+d) or d<0:
                raise ValueError(row)
            events.append((a,a+d))
            by_name[row[name].strip()].append(d)
    if not events:
        raise RuntimeError('No kernel events')
    end=-math.inf
    busy=0.
    for a,b in sorted(events):
        busy+=max(0.,b-max(a,end))
        end=max(end,b)
    device_ms=busy/1000
    if device_ms<=0 or device_ms>wall_ms:
        raise RuntimeError(f'Bad trace window {device_ms} vs {wall_ms} ms')
    top=sorted(by_name.items(),key=lambda p:-sum(p[1]))[:20]
    return dict(csv=str(files[0]),profiled_wall_ms=wall_ms,device_ms=device_ms,
                host_gap_ms=wall_ms-device_ms,events=len(events),
                lbfgs_kernel_events=sum(len(v) for k,v in by_name.items() if 'lbfgs' in k.lower()),
                kernel_sum_ms=sum(map(sum,by_name.values()))/1000,
                top20=[dict(name=k,calls=len(v),sum_ms=sum(v)/1000) for k,v in top])
