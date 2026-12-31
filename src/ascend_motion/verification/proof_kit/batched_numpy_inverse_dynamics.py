"""Batched float64 trial of the independent, tagged body-frame RNEA oracle."""

import numpy as np


def transform_motion(rotation, offset, incoming):
    inverse = rotation.swapaxes(-2, -1)
    angular = incoming[..., :3]
    linear = incoming[..., 3:] + np.cross(angular, offset)
    return np.concatenate((matvec(inverse, angular), matvec(inverse, linear)), axis=-1)


def transform_force(rotation, offset, incoming):
    linear = matvec(rotation, incoming[..., 3:])
    angular = matvec(rotation, incoming[..., :3]) + np.cross(offset, linear)
    return np.concatenate((angular, linear), axis=-1)


def matvec(matrix, values):
    return (matrix @ values[..., None])[..., 0]


class BatchedInverseDynamics:
    """Vectorize independent samples, retaining the scalar oracle's tree sweeps."""

    def __init__(self, reference):
        args = reference.arguments
        self.transforms = args["fixed_transforms"].copy()
        masses_com = args["link_masses_com"].copy()
        self.masses = masses_com[:, 3]
        self.centers = masses_com[:, :3]
        self.inertias = args["link_inertias"][:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
        self.parents = tuple(map(int, args["link_map"]))
        self.joints = tuple(map(int, args["joint_map"]))
        self.types = tuple(map(int, args["joint_map_type"]))
        self.mimic = args["joint_offset_map"].copy()
        self.dof = 1 + max((joint for joint, kind in zip(self.joints, self.types, strict=True)
                            if kind >= 0 and joint >= 0), default=-1)
        for link, parent in enumerate(self.parents):
            if parent > link or self.types[link] not in range(-1, 6):
                raise ValueError("Expected topologically ordered rigid one-axis joints")
        self.gravity = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 9.81])

    def inertia(self, link, motion):
        angular = motion[..., :3]
        center = self.centers[link]
        translated = motion[..., 3:] + np.cross(angular, center)
        linear = self.masses[link] * translated
        rotational = matvec(self.inertias[link], angular) + self.masses[link] * np.cross(center, translated)
        return np.concatenate((rotational, linear), axis=-1)

    def evaluate(self, q, qd, qdd):
        q, qd, qdd = map(np.asarray, (q, qd, qdd))
        if q.ndim < 1 or q.shape[-1] != self.dof or q.shape != qd.shape or q.shape != qdd.shape:
            raise ValueError("Joint states must have matching shapes and cover the complete frozen model")
        if any(state.dtype.kind != "f" or not np.isfinite(state).all() for state in (q, qd, qdd)):
            raise ValueError("The independent inverse dynamics needs finite real floating-point states")
        prefix = q.shape[:-1]
        n_links = len(self.parents)
        velocities, accelerations, forces = (
            np.zeros((n_links, *prefix, 6), dtype=np.float64) for _ in range(3)
        )
        rotations, offsets, motion_axes = [], [], []
        torque = np.zeros(q.shape, dtype=np.float64)
        for link, (parent, joint, kind) in enumerate(zip(self.parents, self.joints, self.types, strict=True)):
            rotation = self.transforms[link, :, :3]
            offset = self.transforms[link, :, 3]
            joint_velocity = np.zeros((*prefix, 6), dtype=np.float64)
            joint_acceleration = np.zeros_like(joint_velocity)
            motion_axis = None
            if kind >= 0:
                multiplier, bias = self.mimic[link]
                coordinate = multiplier * q[..., joint] + bias if joint >= 0 else np.zeros(prefix)
                if kind < 3:
                    motion_axis = 3 + kind
                    offset = offset + coordinate[..., None] * rotation[:, kind].astype(np.float64)
                else:
                    motion_axis = kind - 3
                    tangent_a, tangent_b = (motion_axis + 1) % 3, (motion_axis + 2) % 3
                    local = np.zeros((*prefix, 3, 3), dtype=np.float64)
                    sine, cosine = np.sin(coordinate), np.cos(coordinate)
                    local[..., motion_axis, motion_axis] = 1
                    local[..., tangent_a, tangent_a] = local[..., tangent_b, tangent_b] = cosine
                    local[..., tangent_a, tangent_b] = -sine
                    local[..., tangent_b, tangent_a] = sine
                    rotation = rotation @ local
                if joint >= 0:
                    joint_velocity[..., motion_axis] = multiplier * qd[..., joint]
                    joint_acceleration[..., motion_axis] = multiplier * qdd[..., joint]
            rotations.append(rotation)
            offsets.append(offset)
            motion_axes.append(motion_axis)
            if parent < 0 or parent == link:
                velocity = joint_velocity
                acceleration = transform_motion(rotation, offset, self.gravity) + joint_acceleration
            else:
                velocity = transform_motion(rotation, offset, velocities[parent]) + joint_velocity
                acceleration = transform_motion(rotation, offset, accelerations[parent]) + joint_acceleration
            omega, linear = velocity[..., :3], velocity[..., 3:]
            joint_omega, joint_linear = joint_velocity[..., :3], joint_velocity[..., 3:]
            acceleration[..., :3] += np.cross(omega, joint_omega)
            acceleration[..., 3:] += np.cross(linear, joint_omega) + np.cross(omega, joint_linear)
            momentum = self.inertia(link, velocity)
            force = self.inertia(link, acceleration)
            force[..., :3] += np.cross(omega, momentum[..., :3]) + np.cross(linear, momentum[..., 3:])
            force[..., 3:] += np.cross(omega, momentum[..., 3:])
            velocities[link], accelerations[link], forces[link] = velocity, acceleration, force

        for link in range(n_links - 1, -1, -1):
            joint, parent = self.joints[link], self.parents[link]
            motion_axis = motion_axes[link]
            if motion_axis is not None and joint >= 0:
                torque[..., joint] += self.mimic[link, 0] * forces[link, ..., motion_axis]
            if parent >= 0 and parent != link:
                forces[parent] += transform_force(rotations[link], offsets[link], forces[link])
        return torque
