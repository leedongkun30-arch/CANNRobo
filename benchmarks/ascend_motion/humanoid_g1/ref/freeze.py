"""Offline G1 task generation and endpoint validation. No accelerator calls."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rot(axis, angle):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    mat = np.broadcast_to(np.eye(3), np.shape(angle) + (3, 3)).copy()
    mat[..., i, i] = mat[..., j, j] = np.cos(angle)
    mat[..., j, i] = np.sin(angle)
    mat[..., i, j] = -np.sin(angle)
    return mat


class Geometry:
    def __init__(self, root, dim):
        content = root / 'shared/curobo_patched/curobo/content'
        cfg = content / 'configs/robot' / ('unitree_g1_29dof.yml' if dim == 29 else 'unitree_g1.yml')
        scene = content / 'configs/scene/collision_table.yml'
        k = yaml.safe_load(cfg.read_bytes())['kinematics']
        urdf = content / 'assets' / k['urdf_path']
        self.table = yaml.safe_load(scene.read_bytes())['cuboid']['table']
        assert self.table['pose'][3:] == [1, 0, 0, 0]
        assert k['collision_sphere_buffer'] == 0 and not any(k['self_collision_buffer'].values())
        assert not k.get('lock_joints')
        base = list(k['extra_links'].values())
        assert [x['joint_type'] for x in base] == ['X_PRISM','Y_PRISM','Z_PRISM','X_ROT','Y_ROT','Z_ROT']
        assert all(x['fixed_transform'] == [0,0,0,1,0,0,0] for x in base)
        self.base = [x['joint_name'] for x in base]
        self.fixed = dict(zip(self.base, [0, 0, 0.8, 0, 0, 0])) if dim == 29 else {}
        self.names = [n for n in k['cspace']['joint_names'] if n not in self.fixed]
        # cuRobo KinematicsLoader._build_chain visits tools first, then collision links.
        # Preserve the YAML sampling order, but store each row in the solver's order.
        source_order = self.names
        edges = {j.find('child').get('link'): (j.find('parent').get('link'), j.get('name'))
                 for j in ET.parse(urdf).getroot().findall('joint')}
        self.names = [] if self.fixed else list(self.base)
        for tip in k['tool_frames'] + k['collision_link_names']:
            stack = []
            while tip != 'base_link':
                tip, joint_name = edges[tip]
                stack.append(joint_name)
            for joint_name in reversed(stack):
                if joint_name in source_order and joint_name not in self.names:
                    self.names.append(joint_name)
        assert set(self.names) == set(source_order)
        self.source_order = source_order
        self.perm = [source_order.index(n) for n in self.names]
        limits = {x['joint_name']: x['joint_limits'] for x in base if x['joint_name'] not in self.fixed}
        self.chain = []
        visited = {'base_link'}
        todo = list(ET.parse(urdf).getroot().findall('joint'))
        while todo:
            joint = next(j for j in todo if j.find('parent').get('link') in visited)
            todo.remove(joint)
            parent, child = [joint.find(tag).get('link') for tag in ('parent', 'child')]
            visited.add(child)
            origin = joint.find('origin')
            xyz, (x, y, z) = [np.fromstring(origin.get(tag, '0 0 0') if origin is not None else '0 0 0', sep=' ')
                              for tag in ('xyz', 'rpy')]
            R = rot(2, z) @ rot(1, y) @ rot(0, x)
            index = axis = None
            if joint.get('type') != 'fixed':
                assert joint.get('type') == 'revolute' and joint.find('mimic') is None
                name = joint.get('name')
                index = self.names.index(name)
                axis = ['1 0 0','0 1 0','0 0 1'].index(joint.find('axis').get('xyz'))
                limits[name] = [float(joint.find('limit').get(tag)) for tag in ('lower','upper')]
            self.chain.append((parent, child, xyz, R, index, axis))
        assert len(self.names) == dim == len(limits) and set(self.names) == set(limits)
        self.lo, self.hi = np.array([limits[n] for n in self.names]).T
        self.draw_lo = self.lo + .01 * (self.hi - self.lo)
        self.draw_hi = self.hi - .01 * (self.hi - self.lo)
        if not self.fixed:
            # Sample the floating base over the table rather than across the +/-10 m URDF range.
            for name, lo, hi in zip(self.base, [-.5,-.5,.75,-.15,-.15,-np.pi], [.5,.5,.95,.15,.15,np.pi]):
                self.draw_lo[self.names.index(name)] = lo
                self.draw_hi[self.names.index(name)] = hi
        self.links = k['collision_link_names']
        self.local = {}
        radii, ids = [], []
        for i, name in enumerate(self.links):
            spheres = k['collision_spheres'][name]
            self.local[name] = np.array([s['center'] for s in spheres])
            radii.extend(s['radius'] for s in spheres)
            ids.extend([i] * len(spheres))
        self.radii = np.array(radii)
        ignore = k['self_collision_ignore']
        allowed = np.array([[a != b and a not in ignore.get(b, []) and b not in ignore.get(a, [])
                            for b in self.links] for a in self.links])
        self.a, self.b = np.where(np.triu(allowed[np.ix_(ids, ids)], 1))
        self.rsum = self.radii[self.a] + self.radii[self.b]
        self.meta = dict(robot=cfg.name, scene=scene.name, dof=dim, joint_names=self.names,
                         lock_joints=self.fixed, tool_frames=k['tool_frames'], total_spheres=len(radii),
                         source_sha256={p.name: sha(p) for p in (cfg, scene, urdf)},
                         sampling=dict(rng='PCG64', draw_order=self.source_order, lower=self.draw_lo.tolist(), upper=self.draw_hi.tolist(),
                                       scene_clearance_m=.01, self_clearance_m=.0001,
                                       ik_seeds=[42,100,101,102,103,104] if dim == 29 else [],
                                       plan_seeds=[200,300]))
        assert len(k['tool_frames']) == 4

    def frames(self, q):
        base = (np.broadcast_to(list(self.fixed.values()), (len(q),6)) if self.fixed
                else q[:, [self.names.index(n) for n in self.base]])
        R = rot(0,base[:,3]) @ rot(1,base[:,4]) @ rot(2,base[:,5])
        frames = {'base_link': (R, base[:,:3])}
        for parent, child, xyz, local, index, axis in self.chain:
            Rp, t = frames[parent]
            R = Rp @ local
            if index is not None:
                R = R @ rot(axis, q[:,index])
            frames[child] = R, t + Rp @ xyz
        return frames

    def checks(self, q):
        assert q.ndim == 2 and q.shape[1] == len(self.names) and np.isfinite(q).all()
        frames = self.frames(q.astype(np.float64))
        pts = np.concatenate([self.local[n] @ frames[n][0].transpose(0,2,1) + frames[n][1][:,None,:]
                              for n in self.links], axis=1)
        delta = abs(pts - self.table['pose'][:3]) - np.array(self.table['dims']) / 2
        table = (np.linalg.norm(np.maximum(delta, 0), axis=2) - self.radii).min(axis=1)
        gap = np.full(len(q), np.inf)
        for start in range(0, len(self.a), 4096):
            sl = slice(start, start + 4096)
            diff = pts[:,self.a[sl]] - pts[:,self.b[sl]]
            d = np.sqrt(np.einsum('bsi,bsi->bs', diff, diff)) - self.rsum[sl]
            gap = np.minimum(gap, d.min(axis=1))
        return np.stack([table,gap,np.minimum(q-self.lo,self.hi-q).min(axis=1)],axis=1)

    def sample(self, seed, count):
        rng = np.random.Generator(np.random.PCG64(seed))
        rows = []
        for _ in range(128):
            u = rng.random((32,len(self.names)))[:,self.perm]
            q = (self.draw_lo + u * (self.draw_hi - self.draw_lo)).astype(np.float32)
            rows.extend(q[(self.checks(q) > [.01,.0001,0]).all(axis=1)].tolist())
            if len(rows) >= count:
                return rows[:count]
        raise RuntimeError(f'Only {len(rows)} valid rows for seed {seed}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generate', type=Path)
    mode.add_argument('--verify', type=Path)
    parser.add_argument('--publish', type=Path)
    args = parser.parse_args()
    outputs = {}
    for dim, count in [(29,32),(49,24)]:
        g = Geometry(args.root, dim)
        filename = f'g1_{dim}dof_tasks_{count}.json'
        file = (args.generate or args.verify) / filename
        if args.generate:
            data = dict(g.meta, ik_single_q=g.sample(42,16) if dim == 29 else [],
                        ik_batch_q=[g.sample(100+i,16) for i in range(5)] if dim == 29 else [],
                        plan_start_q=g.sample(200,count), plan_goal_q=g.sample(300,count))
            raw = (json.dumps(data, allow_nan=False, separators=(',',':'))+'\n').encode()
        else:
            raw = file.read_bytes()
        data = json.loads(raw)
        assert all(data[k] == v for k,v in g.meta.items())
        assert len(data['ik_batch_q']) == (5 if dim == 29 else 0)
        assert len(data['ik_single_q']) == (16 if dim == 29 else 0)
        assert all(len(b) == 16 for b in data['ik_batch_q'])
        assert len(data['plan_start_q']) == len(data['plan_goal_q']) == count
        q = np.array(data['ik_single_q'] + sum(data['ik_batch_q'],[]) +
                     data['plan_start_q'] + data['plan_goal_q'], dtype=np.float32)
        assert len(np.unique(q, axis=0)) == len(q)
        check = np.vstack([g.checks(q[start:start+16]) for start in range(0,len(q),16)])
        assert (check > [.01,.0001,0]).all(), check.min(axis=0)
        print(f'H1_ENDPOINTS_OK D={dim} rows={len(q)} plans={count} spheres={len(g.radii)} '
              f'pairs={len(g.a)} min_table_m={check[:,0].min():.7g} min_self_m={check[:,1].min():.7g} '
              f'min_limit_margin={check[:,2].min():.7g} violations=0')
        outputs[filename] = raw
    dst = args.publish or args.generate
    if dst:
        dst.mkdir(exist_ok=True, parents=True)
        for name, raw in outputs.items():
            path = dst / name
            if path.exists() and path.read_bytes() != raw:
                raise RuntimeError(f'Existing frozen input differs: {path}')
        for name, raw in outputs.items():
            path = dst / name
            if not path.exists():
                with path.open('xb') as out:
                    out.write(raw)
            assert path.read_bytes() == raw
            print(sha(path), path)
        print('H1_TASKS_OK')


if __name__ == '__main__':
    main()
