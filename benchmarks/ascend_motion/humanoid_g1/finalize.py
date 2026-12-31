"""Verify the independent replay receipts and create the two release JSONs."""
from collect import *

group='combined_final'
assemble(group,'g1_optimized')
r=read(DEST/'g1_optimized_report.json')
x=read(DEST/'g1_optimized_xray.json')
h4=read(DEST/'h4_parity.json')
accepted=read(REF/'accepted.json')
assert accepted=={'29':h4['kernel_sha256']} and h4['kernel_sha256']==digest(REF/'h4_collision.py')
assert len(h4['cases'])==8 and h4['max_abs_error']<1e-4
assert all(b['graph']==dict(captures=0,replays=20,fallbacks=0) for c in h4['cases'] for b in c['blocks'])
diag=read(DEST/'rejection.json')
failed=[d for d in diag if not d['success']]
assert [d['success'] for d in diag]==[d['success'][0] for d in stock['plan29']['rows']]
assert all(d['finite']==d['path_and_pose']==4 and d['timeopt']==0 for d in failed)
assert r['gates_passed'] and r['validation_passed'] and x['validation_passed']
assert len({s['runner'] for s in r['suites'].values()})==1
solo=read(DEST/'g1_h2_report.json')
assert solo['gates_passed']
for k,v in r['suites'].items():
    env=v['environment']
    if k.startswith('plan'):
        assert env['timed_cpp_fallbacks']==0
        assert env['h2']['trajopt_cpp_calls']>0
        assert all(n['captures']==0 for n in env['native_graph'].values())
    if k in ('plan29','ik_batch'):
        assert env['h4']['timed_replays']>0
    assert all(not row['nonfinite_fields'] and row['validation_passed'] for row in v['rows'])
    v['baseline_success_changes']={name:[row['idx'] for row,old in zip(v['rows'],stock[k]['rows'])
        if sum(row['verified_success'])*sign>sum(old['verified_success'])*sign] for name,sign in [('gains',1),('losses',-1)]}
    if 'plan' in k:
        s=solo['suites'][k]
        assert [row['success'] for row in s['rows']]==[row['success'] for row in v['rows']]
        v['standalone_max_abs_duration_delta_s']=max(abs((row['planned_duration_s'] or 0)-(a['planned_duration_s'] or 0))
            for row,a in zip(v['rows'],s['rows']))
        assert v['standalone_max_abs_duration_delta_s']<1e-4
r.update(status='passed',baseline_sha256=digest(REF/'g1_baseline_report.json'),
  planning=dict(max_attempts=5,primary_seeds=4,wide_seeds=16,primary_attempts=4,primary_ik_seeds=16,wide_ik_seeds=64,
                timeopt_iterations=16,primary_optimizer_clearance_cap_m=.001,
                floating_base='Nearest periodic XYZ rotation representation of the same IK endpoint, within joint limits.',
                direct='Native Direct is profiled separately. The wide retry can evaluate a seed before TrajOpt.',
                validation='Original limits and sphere radii. For long Direct paths the clearance check covers samples and midpoints.'),
  h4=dict(sha256=h4['kernel_sha256'],accepted_for=[29],excluded_from=[49],
          npu1_max_abs_error=h4['max_abs_error'],npu1_cases=h4['cases'],npu1_mix_ms=h4['mix_ms'],
          padding_m=h4['padding_m'],source='H1 task4683/h4_collision.py'),
  baseline_plan29_diagnostic=dict(failed=len(failed),all_four_final_paths_pass_pose_and_path_but_fail_timeopt=True,
                                  replay_matches_all_success_flags=True),
  matched_control={k:c['summary'] for k,c in control.items()},
  standalone={k:c['summary'] for k,c in solo['suites'].items()},
  receipts={k:'combined_'+v['runner'][:10]+'/h1_'+k+'.json' for k,v in r['suites'].items()},
  fp32_scope='FK, linear and PRM seeds, 49-DoF torque, and H4 distance and gradient against the stock dispatcher.',
  graph_scope='Timed NPUGraph capture, GraphExecutor direct execution, C++ dispatcher graph events and loop fallbacks. The h2 counters also include warmup.')
x['baseline_sha256']=digest(REF/'g1_baseline_xray.json')
for k,v in x['suites'].items():
    ref=read(REF/'g1_baseline_xray.json')['suites'][k]
    assert v['environment']['timed_cpp_fallbacks']==0
    assert v['environment']['native_graph']['p6b_cpp_direct']['replays']>0
    for route,row in v['profiles'].items():
        assert row['idx']==ref['profiles'][route]['idx'] and row['outcome']=='verified'
        assert row['graph']['captures']==row['graph']['fallbacks']==0
        m=row['profile']
        assert m['events'] and abs(m['profiled_wall_ms']-m['host_gap_ms']-m['device_ms'])<1e-7
        row['baseline']['unprofiled_wall_ms']=ref['profiles'][route]['unprofiled_wall_ms']
write(DEST/'g1_optimized_report.json',r)
write(DEST/'g1_optimized_xray.json',x)
