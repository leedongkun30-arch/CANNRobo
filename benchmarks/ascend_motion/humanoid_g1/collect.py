"""Generate reports only from complete, signed-by-content run receipts."""
import sys
import re
import json
import hashlib
from collections import Counter
from compare import ROOT,DEST,REF,reduce_suite
import numpy as np


def read(p):
    return json.loads(p.read_text())


def write(p,data):
    p.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def aggregate(items):
    totals=Counter()
    for x in items:
        totals.update(x['violations'])
    return dict(validation_passed=all(x['validation_passed'] for x in items),violations=dict(totals))


stock=read(REF/'g1_baseline_report.json')['suites']
control={k:read(DEST/'control'/f'h1_{k}.json') for k in stock}


def describe(suite):
    m=suite['summary']
    return [m['success'],m['verified_success'],m['plan_ms']['mean'],m['plan_ms']['p50'],
            (m['planned_duration_s'] or {}).get('mean'),m['timed_graph'],m['violations']]


def validate(k,candidate):
    base=stock[k]
    env=candidate['environment']
    paired=control[k]
    for attr in ('physical','logical','device','torch','torch_npu','triton','tasks_sha256','manifest_sha256'):
        assert env[attr]==paired['environment'][attr],attr
    official=reduce_suite(candidate,base)
    rerun=reduce_suite(candidate,paired)
    assert candidate['suite']==k
    rows=candidate['rows']
    assert all(len(x['success'])==len(y['success']) for x,y in zip(rows,base['rows']))
    assert sum(sum(x['verified_success']) for x in rows)==candidate['summary']['verified_success']
    assert candidate['summary']['plan_ms']['mean']==np.mean([x['plan_ms'] for x in rows])
    assert aggregate(rows)['violations']==candidate['summary']['violations']
    if k.startswith('plan'):
        assert all(1<=x['attempts']<=5 for x in rows)
        native=env['native_graph']
        assert native['p6a_cpp_trajopt']['replays']>0 and all(not x['captures'] for x in native.values())
        kept=[x['planned_duration_s'] for x in rows if x['success'][0]]
        assert np.mean(kept)==candidate['summary']['planned_duration_s']['mean']
    return dict(h1=official,matched=rerun)


def assemble(group,stem):
    files=DEST/group
    suites={k:read(files/('h1_'+k+'.json')) for k in stock}
    checks={}
    sources={}
    for k,candidate in suites.items():
        checks[k]=validate(k,candidate)
        print(k,describe(candidate),checks[k]['h1']['gates'])
        sources[k]=digest(files/('h1_'+k+'.json'))
        if 'optimized' in stem:
            env=candidate['environment']
            if env['dof']==49:
                assert 'h4' not in env
            else:
                assert env['h4']['sha256']==read(REF/'accepted.json')['29']
                print(k,'H4 timed',env['h4']['timed_replays'])
    code={p.name:digest(p) for p in ROOT.glob('*.cpp')}
    count=0
    for file in code:
        args=re.findall(r'\.stream\((.*?)\)',(ROOT/file).read_text())
        count+=len(args)
        assert all(x=='true' for x in args)
    assert count>0
    result=dict(suites=suites,comparisons=checks,physical_by_suite={k:1 for k in suites},
                baseline='Frozen H1 Step 3. Original hardware by suite in g1_baseline_report.json.',
                matched='Stock solver in the same single-NPU container, using the same Triton 3.6 FK lowering.',
                timing='Synchronized wall ms for solve_pose or plan_pose, excluding target FK, validation and profiler.',
                quality='FP64 checks of returned FP32 states, including all four tool frames and every interpolated sample.',
                duration='Mean over successful motions, paired means cover common verified successes.',
                graph='Timed NPUGraph and native C++ replay counters. Planner route misses are counted separately.',
                sources=sources,cpp_sources=code,stream_true_count=count,
                **aggregate([x['summary'] for x in suites.values()]))
    result['gates_passed']=all(x['passed'] for pair in checks.values() for x in pair.values())
    write(DEST/(stem+'_report.json'),result)
    if all((files/f'h1_xray_{k}.json').exists() for k in ('plan29','plan49')):
        profiles={k:read(files/f'h1_xray_{k}.json') for k in ('plan29','plan49')}
        for k,x in profiles.items():
            assert x['runner']==suites[k]['runner']
            assert x['baseline_receipt_sha256']==sources[k]
            assert set(x['profiles'])=={'Direct','L-BFGS'}
            for tag,row in x['profiles'].items():
                assert row['graph']['captures']==row['graph']['fallbacks']==0 and row['graph']['replays']>0
                p=row['profile']
                print(k,tag,row['outcome'],row['unprofiled_wall_ms'],p['profiled_wall_ms'],p['device_ms'],p['host_gap_ms'])
        xray=dict(suites=profiles,physical_by_suite={k:1 for k in profiles},**aggregate(list(profiles.values())),
                  definition='Same inputs as H1. Host gap is profiled wall minus union of device intervals, including profiler overhead.')
        write(DEST/(stem+'_xray.json'),xray)


if __name__=='__main__':
    assemble(*sys.argv[1:])
