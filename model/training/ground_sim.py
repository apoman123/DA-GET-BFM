"""Ground-contact simulation with MuJoCo, built from an embodiment graph.

``build_mjcf`` turns an ``EmbodimentGraph`` into MJCF: one MuJoCo body per
token with the graph's merged inertia, the root body with a free joint, one
hinge or slide joint per DoF, position actuators (PD inside the simulator, so
stiff gains stay stable), and collision spheres at the contact links (one
sphere for point feet, four corner spheres for flat feet) above a floor plane.
Only the feet collide, so contact is foot-ground only.

``simulate_ground`` drives the robot around a standing pose: smoothly varying
joint targets (crouching, leaning, shifting weight), random base pushes, and
randomized floor friction. A plain PD controller cannot balance a biped, so
bipeds get a "spotter" by default: a soft spring-damper on the base that pulls
it upright and over its start point, like a person steadying the robot. The
feet still carry the weight, and the spotter's wrench is recorded as a known
external wrench, so the labels stay exact. Everything recorded is exact for the simulated
system: applied joint torques, joint and base accelerations, contact flags
and forces, the push wrench, and the accelerations of probe torques computed
with the contacts in place. Episodes end early if the robot falls.

Requires ``mujoco`` (``uv sync --extra sim``).

References:
    * MuJoCo: Todorov, Erez & Tassa, "MuJoCo: A physics engine for model-based
      control", IROS 2012, pp. 5026-5033, DOI 10.1109/IROS.2012.6386109 (Apache-2.0,
      https://github.com/google-deepmind/mujoco). MJCF elements, the default
      ``solimp`` "0.9 0.95 0.001 0.5 2" and the ``implicitfast`` integrator are from the
      MuJoCo documentation (https://mujoco.readthedocs.io, Modeling: Solver parameters;
      XML reference: option/integrator).
    * Quaternion and rotation-matrix conversions: Lynch & Park, Modern Robotics,
      Cambridge University Press 2017, App. B.3 (eqs. B.10-B.12), DOI
      10.1017/9781316661239; the branch on the largest diagonal entry follows
      Shepperd, J. Guidance and Control 1(3):223-224, 1978, DOI 10.2514/3.55767b.
    * The spotter's frequency ``sqrt(g / h)`` is that of the linear inverted pendulum:
      Kajita, Kanehiro, Kaneko, Yokoi & Hirukawa, IROS 2001, pp. 239-246, DOI
      10.1109/IROS.2001.973365.
    * Mass-proportional gains (``ground_specs``): GenLoco, Feng, Zhang, Li, Peng,
      Basireddy, Yue, Song, Yang, Liu, Sreenath & Levine, CoRL 2022, PMLR 205:1893-1903,
      Sec. 3.1 and Table 1.
    * ``GRAVITY`` is the standard acceleration of gravity, 9.80665 m/s^2 (exact; CODATA,
      https://physics.nist.gov/cgi-bin/cuu/Value?gn).
    * The spotter, the gain rule ``K_p = 2 tau^peak``, ``K_d = 0.03 K_p``, the stiff
      ``solimp`` and the push and target schedules are this repository's choices.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from model.physics import ActuatorSpec, actuator_tensors
from model.training.episodes import EmbodimentRecord, Trajectory

GRAVITY = 9.80665
STIFF_SOLIMP = (0.99, 0.999, 0.001)  # contact impedance; MuJoCo's default is "0.9 0.95 0.001 0.5 2"


@dataclass
class ContactGeometry:
    """Foot collision geometry, in each contact link's frame.

    Attributes:
        radius (float): Sphere radius in m.
        sole_offset (tuple): Offset from the link frame to the sole center in m.
        foot_size (tuple): Length and width of a flat foot in m.
    """

    radius: float = 0.02
    sole_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    foot_size: tuple[float, float] = (0.16, 0.06)


def _quaternion(rotation: np.ndarray) -> np.ndarray:
    """Rotation matrix to a w, x, y, z quaternion (Lynch & Park eqs. B.10-B.11; Shepperd 1978)."""
    trace = np.trace(rotation)
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        return np.array([0.25 * s, (rotation[2, 1] - rotation[1, 2]) / s, (rotation[0, 2] - rotation[2, 0]) / s, (rotation[1, 0] - rotation[0, 1]) / s])
    index = int(np.argmax(np.diag(rotation)))
    if index == 0:
        s = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
        return np.array([(rotation[2, 1] - rotation[1, 2]) / s, 0.25 * s, (rotation[0, 1] + rotation[1, 0]) / s, (rotation[0, 2] + rotation[2, 0]) / s])
    if index == 1:
        s = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
        return np.array([(rotation[0, 2] - rotation[2, 0]) / s, (rotation[0, 1] + rotation[1, 0]) / s, 0.25 * s, (rotation[1, 2] + rotation[2, 1]) / s])
    s = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
    return np.array([(rotation[1, 0] - rotation[0, 1]) / s, (rotation[0, 2] + rotation[2, 0]) / s, (rotation[1, 2] + rotation[2, 1]) / s, 0.25 * s])


def _vector(values) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)


def _inertial(mass: float, com, inertia) -> str:
    inertia = np.asarray(inertia, dtype=np.float64)
    inertia = 0.5 * (inertia + inertia.T) + 1e-8 * np.eye(3)
    full = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]
    return f'<inertial pos="{_vector(com)}" mass="{max(float(mass), 1e-4):.9g}" fullinertia="{_vector(full)}"/>'


def foot_points(record: EmbodimentRecord, geometry: ContactGeometry, surface: bool) -> list[tuple[int, int, np.ndarray]]:
    """Return ``(contact index, carrying body, point in body frame)`` sphere centers."""
    graph = record.graph
    points = []
    offsets = [np.zeros(3)]
    if surface:
        half_length, half_width = geometry.foot_size[0] / 2, geometry.foot_size[1] / 2
        offsets = [np.array([sx * half_length, sy * half_width, 0.0]) for sx in (-1, 1) for sy in (-1, 1)]
    for contact, link in enumerate(record.contact_links):
        index = graph.link_names.index(link)
        body = int(graph.link_bodies[index])
        transform = graph.link_transforms[index].numpy()
        for offset in offsets:
            point = transform[:3, 3] + transform[:3, :3] @ (np.asarray(geometry.sole_offset) + offset)
            points.append((contact, body, point))
    return points


def build_mjcf(
    record: EmbodimentRecord,
    kp: np.ndarray,
    kd: np.ndarray,
    geometry: ContactGeometry,
    friction: float = 0.9,
    timestep: float = 0.002,
    body_collision_radius: float | None = None,
    armature: float | None = None,
    actuator_type: str = "position",
    contact_solimp: tuple[float, float, float] | None = STIFF_SOLIMP,
) -> str:
    """Write MJCF for a robot with foot contacts and actuators.

    The root gets a free joint only if the graph has a floating base. Contacts are stiff
    by default (``STIFF_SOLIMP``): MuJoCo's default impedance (0.9 to 0.95) lets feet
    sink and accelerate, which moves the simulated response about 20% away from the
    rigid-contact response ``G(q)`` the response labels use; with 0.99 to 0.999 it is
    about 3% (``docs/dynamics.md``).

    Args:
        record (EmbodimentRecord): Robot, with ``contact_links`` if it has feet.
        kp (np.ndarray): ``[J]`` position gains.
        kd (np.ndarray): ``[J]`` velocity gains.
        geometry (ContactGeometry): Foot geometry.
        friction (float): Floor sliding friction.
        timestep (float): Physics step in s.
        body_collision_radius (float | None): Also give every link a floor-colliding
            sphere of this radius at its center of mass, so a fallen robot lies on the floor.
        armature (float | None): Rotor inertia of every joint; None (the default) takes
            each joint's value from ``record.graph.armature``, so the simulated robot
            and the analytic labels have the same inertia. URDFs have none, and light
            links with stiff gains need some to stay numerically stable.
        actuator_type (str): ``position`` (MuJoCo's PD with ``kp``, ``kv`` and a peak force
            range) or ``motor`` (torque in ``ctrl``, gear 1, peak force range; the caller
            computes the PD torque, for example with ``model.physics.pd_envelope_torque``).
        contact_solimp (tuple | None): ``solimp`` (d0, d_width, width) of every collision
            geom and the floor; None keeps MuJoCo's default.

    Returns:
        str: MJCF XML.
    """
    if actuator_type not in ("position", "motor"):
        raise ValueError(f"actuator_type must be 'position' or 'motor', not {actuator_type!r}")
    graph = record.graph
    rotor = graph.joint_armature.numpy() if armature is None else np.full(graph.num_joints, float(armature))
    surface = record.surface_contacts if record.surface_contacts is not None else len(record.contact_links) <= 2
    actuator = actuator_tensors(record.specs)

    def _link_sphere(name: str, center) -> list[str]:
        if body_collision_radius is None:
            return []
        return [f'<geom name="{name}" type="sphere" size="{body_collision_radius:.6g}" pos="{_vector(center)}" friction="{friction} 0.02 0.002" condim="3"/>']

    spheres: dict[int, list[str]] = {}
    for contact, body, point in foot_points(record, geometry, surface):
        spheres.setdefault(body, []).append(
            f'<geom name="foot{contact}_{len(spheres.get(body, []))}" type="sphere" size="{geometry.radius}" '
            f'pos="{_vector(point)}" friction="{friction} 0.02 0.002" condim="3"/>'
        )
    children: dict[int, list[int]] = {}
    for index, parent in enumerate(graph.parent_indices.tolist()):
        children.setdefault(parent, []).append(index)

    def body_xml(index: int, indent: str) -> str:
        transform = graph.tree_transforms[index].numpy()
        name = graph.joint_names[index]
        kind = "slide" if graph.joint_types[index] == "prismatic" else "hinge"
        limited = graph.joint_types[index] != "continuous" and float(graph.upper[index]) > float(graph.lower[index])
        limits = f' range="{float(graph.lower[index]):.6g} {float(graph.upper[index]):.6g}" limited="true"' if limited else ' limited="false"'
        lines = [
            f'{indent}<body name="b_{name}" pos="{_vector(transform[:3, 3])}" quat="{_vector(_quaternion(transform[:3, :3]))}">',
            f'{indent}  <joint name="{name}" type="{kind}" axis="{_vector(graph.axes[index].numpy())}"{limits} '
            f'damping="{float(graph.damping[index]):.6g}" frictionloss="{float(graph.friction[index]):.6g}" armature="{rotor[index]:.6g}"/>',
            f"{indent}  " + _inertial(float(graph.body_mass[index]), graph.body_com[index].numpy(), graph.body_inertia[index].numpy()),
        ]
        lines += [f"{indent}  {geom}" for geom in spheres.get(index, [])]
        lines += [f"{indent}  {geom}" for geom in _link_sphere(f"link{index}", graph.body_com[index].numpy())]
        for child in children.get(index, []):
            lines.append(body_xml(child, indent + "  "))
        lines.append(f"{indent}</body>")
        return "\n".join(lines)

    base_lines = ['    <body name="base" pos="0 0 1">']
    if graph.floating_base:
        base_lines.append("      <freejoint/>")
    base_lines.append("      " + _inertial(max(graph.base_mass, 1e-3), graph.base_com.numpy(), graph.base_inertia.numpy()))
    base_lines += [f"      {geom}" for geom in spheres.get(-1, [])]
    base_lines += [f"      {geom}" for geom in _link_sphere("link_base", graph.base_com.numpy())]
    base_lines += [body_xml(child, "      ") for child in children.get(-1, [])]
    base_lines.append("    </body>")
    actuators = []
    for index, name in enumerate(graph.joint_names):
        peak = float(actuator["peak_torque"][index])
        if peak <= 0:
            continue
        if actuator_type == "motor":
            actuators.append(
                f'    <motor name="a_{name}" joint="{name}" gear="1" '
                f'forcelimited="true" forcerange="{-peak:.6g} {peak:.6g}" ctrllimited="false"/>'
            )
        else:
            actuators.append(
                f'    <position name="a_{name}" joint="{name}" kp="{kp[index]:.6g}" kv="{kd[index]:.6g}" '
                f'forcelimited="true" forcerange="{-peak:.6g} {peak:.6g}" ctrllimited="false"/>'
            )
    solimp = "" if contact_solimp is None else f' solimp="{_vector(contact_solimp)}"'
    return "\n".join(
        [
            f'<mujoco model="{graph.name}">',
            '  <compiler angle="radian"/>',
            f'  <option timestep="{timestep}" gravity="0 0 {-GRAVITY}" integrator="implicitfast"/>',
            f'  <default><geom contype="1" conaffinity="0"{solimp}/></default>',
            "  <worldbody>",
            f'    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="1" friction="{friction} 0.02 0.002"{solimp}/>',
            *base_lines,
            "  </worldbody>",
            "  <actuator>",
            *actuators,
            "  </actuator>",
            "</mujoco>",
        ]
    )


def _rotate_to_base(quaternion_wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion_wxyz
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return rotation.T @ vector, rotation


def simulate_ground(
    embodiment: int,
    record: EmbodimentRecord,
    settings: dict[str, Any],
    generator: torch.Generator,
) -> list[Trajectory]:
    """Simulate a legged robot standing and moving on flat ground.

    Settings keys: ``episodes``, ``steps``, ``dt`` (control period),
    ``timestep`` (physics), ``probes``, ``interval`` (target change period),
    ``target_amplitude`` (fraction of joint range), ``gain_scale``,
    ``push_probability`` and ``push_force`` (fraction of weight),
    ``friction`` ([low, high]), ``nominal_pose`` (joint name to position),
    ``geometry`` (``ContactGeometry``), ``probe_range``, ``probe_minimum``,
    ``assist`` (spotter stiffness as a fraction of ``m g h`` per rad of tilt;
    0.6 for two feet or fewer, 0 otherwise).

    Args:
        embodiment (int): Record index.
        record (EmbodimentRecord): Robot (floating base, with contact links).
        settings (dict): See above.
        generator (torch.Generator): Random source.

    Returns:
        list[Trajectory]: Episodes with instantaneous dynamics labels and
            independent, full-control-period torque probe rollouts. Probe
            integration never advances or modifies the executed trajectory.
    """
    import mujoco

    graph = record.graph
    if not record.contact_links:
        raise ValueError(f"{record.name}: ground simulation needs contact_links")
    rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))
    actuator = actuator_tensors(record.specs)
    joints = graph.num_joints
    peak = actuator["peak_torque"].numpy()
    max_power = actuator["max_power"].numpy()
    max_velocity = actuator["max_velocity"].numpy()
    kp = settings.get("gain_scale", 1.0) * 2.0 * peak  # peak torque at 0.5 rad of error
    kd = 0.03 * kp
    lower, upper = graph.lower.numpy(), graph.upper.numpy()
    limited = np.array([kind != "continuous" for kind in graph.joint_types]) & (upper > lower)
    nominal = np.zeros(joints)
    for name, value in (settings.get("nominal_pose") or {}).items():
        nominal[graph.joint_names.index(name)] = value
    nominal = np.where(limited, np.clip(nominal, lower, upper), nominal)
    # Target offsets scale with each joint's range, capped at 1 rad so joints
    # with very wide ranges do not swing wildly.
    half = np.minimum(np.where(limited, (upper - lower) / 2, 0.5), 1.0)
    geometry = settings.get("geometry") or ContactGeometry()
    dt, timestep = settings["dt"], settings.get("timestep", 0.002)
    substeps = max(1, int(round(dt / timestep)))
    trajectories = []
    for episode in range(settings["episodes"]):
        friction = float(rng.uniform(*settings.get("friction", [0.5, 1.2])))
        model = mujoco.MjModel.from_xml_string(build_mjcf(record, kp, kd, geometry, friction, timestep))
        data = mujoco.MjData(model)
        probe_model = mujoco.MjModel.from_xml_string(build_mjcf(
            record, kp, kd, geometry, friction, timestep, actuator_type="motor"
        ))
        probe_data = mujoco.MjData(probe_model)
        state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        snapshot = np.empty(mujoco.mj_stateSize(model, state_spec))
        foot_geoms = {}
        for geom in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if name.startswith("foot"):
                foot_geoms[geom] = int(name[4:].split("_")[0])
        joint_qpos = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in graph.joint_names])
        joint_dof = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in graph.joint_names])
        actuator_joint = np.array(
            [graph.joint_names.index(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)[2:]) for a in range(model.nu)]
        )
        start = nominal + np.where(limited, 0.05 * half * rng.uniform(-1, 1, joints), 0.0)
        data.qpos[joint_qpos] = start
        data.qpos[3:7] = [1, 0, 0, 0]
        data.qpos[2] = 0.0
        mujoco.mj_kinematics(model, data)
        lowest = min(
            (data.xpos[model.geom_bodyid[geom]] + data.xmat[model.geom_bodyid[geom]].reshape(3, 3) @ model.geom_pos[geom])[2]
            for geom in foot_geoms
        )
        data.qpos[2] = -lowest + geometry.radius + 0.005
        yaw = rng.uniform(-math.pi, math.pi)
        data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        target = start.copy()
        height0 = float(data.qpos[2])
        anchor = data.qpos[0:3].copy()
        assist = settings.get("assist")
        if assist is None:
            assist = 0.6 if len(record.contact_links) <= 2 else 0.0
        mgh = graph.total_mass * GRAVITY * max(height0, 0.1)
        omega_n = math.sqrt(GRAVITY / max(height0, 0.1))  # linear inverted pendulum (Kajita et al. 2001)
        push = np.zeros(3)
        push_left = 0
        log: dict[str, list] = {key: [] for key in ("q", "qd", "qdd", "tau", "cmd", "R", "x", "v", "w", "a", "alpha", "contact", "ext", "probe", "probe_exec", "probe_acc", "probe_base", "next_q", "next_qd", "next_R", "next_x", "next_v", "next_w", "next_valid")}
        settle = int(0.3 / dt)
        for step in range(settings["steps"] + settle):
            if step >= settle and (step - settle) % settings["interval"] == 0:
                offset = settings.get("target_amplitude", 0.15) * half * rng.uniform(-1, 1, joints)
                target = np.where(limited, np.clip(nominal + offset, lower, upper), nominal + offset)
            if push_left == 0 and step >= settle and rng.uniform() < settings.get("push_probability", 0.02):
                direction = rng.normal(size=3)
                direction[2] *= 0.2
                push = settings.get("push_force", 0.3) * graph.total_mass * GRAVITY * direction / np.linalg.norm(direction)
                push_left = int(0.1 / dt)
            push_left = max(push_left - 1, 0)
            current_push = push if push_left > 0 else np.zeros(3)

            def apply_external(state: Any) -> None:
                """Update the push and spotter wrench for one simulation state.

                Args:
                    state (mujoco.MjData): Executed or independently forked data.

                Returns:
                    None: Mutates the state's base applied wrench in world axes.
                """
                state.xfrc_applied[1, :3] = current_push
                state.xfrc_applied[1, 3:] = 0.0
                if assist > 0:
                    # Spotter: torque toward upright, horizontal spring to the start point.
                    rotation = state.xmat[1].reshape(3, 3)
                    tilt = np.cross(rotation[:, 2], np.array([0.0, 0.0, 1.0]))
                    angular = rotation @ state.qvel[3:6]
                    angular[2] = 0.0
                    state.xfrc_applied[1, 3:] = assist * mgh * (tilt - 0.15 / omega_n * angular)
                    horizontal = state.qpos[0:3] - anchor
                    velocity = state.qvel[0:3].copy()
                    horizontal[2] = velocity[2] = 0.0
                    state.xfrc_applied[1, :3] += -assist * graph.total_mass * omega_n**2 * (horizontal + 0.5 / omega_n * velocity)

            apply_external(data)
            command = target
            data.ctrl[:] = command[actuator_joint]
            mujoco.mj_forward(model, data)
            if step >= settle:
                quaternion = data.qpos[3:7].copy()
                linear, rotation = _rotate_to_base(quaternion, data.qvel[0:3])
                acceleration, _ = _rotate_to_base(quaternion, data.qacc[0:3])
                contact = np.zeros(len(record.contact_links), dtype=bool)
                for index in range(data.ncon):
                    item = data.contact[index]
                    for geom in (item.geom1, item.geom2):
                        if geom in foot_geoms:
                            contact[foot_geoms[geom]] = True
                external_force, _ = _rotate_to_base(quaternion, data.xfrc_applied[1, :3])
                external_torque, _ = _rotate_to_base(quaternion, data.xfrc_applied[1, 3:])
                center = data.xipos[1] - data.xpos[1]
                center_base, _ = _rotate_to_base(quaternion, center)
                log["q"].append(data.qpos[joint_qpos].copy())
                log["qd"].append(data.qvel[joint_dof].copy())
                log["qdd"].append(data.qacc[joint_dof].copy())
                log["tau"].append(data.qfrc_actuator[joint_dof].copy())
                log["cmd"].append(command.copy())
                log["R"].append(rotation)
                log["x"].append(data.qpos[0:3].copy())
                log["v"].append(linear)
                log["w"].append(data.qvel[3:6].copy())
                log["a"].append(acceleration)
                log["alpha"].append(data.qacc[3:6].copy())
                log["contact"].append(contact)
                log["ext"].append(np.concatenate([external_force, np.cross(center_base, external_force) + external_torque]))
                probes, executed, accelerations, base_accelerations = [], [], [], []
                next_values = {key: [] for key in ("q", "qd", "R", "x", "v", "w", "valid")}
                mujoco.mj_getState(model, data, snapshot, state_spec)
                for _ in range(settings.get("probes", 0)):
                    fraction = math.exp(rng.uniform(math.log(settings.get("probe_minimum", 0.02)), math.log(settings.get("probe_range", 2.0))))
                    torque = rng.choice([-1.0, 1.0], joints) * fraction * peak * rng.uniform(0, 1, joints)
                    mujoco.mj_setState(probe_model, probe_data, snapshot, state_spec)
                    speed = np.abs(probe_data.qvel[joint_dof])
                    limit = np.where(speed <= max_velocity,
                                     np.minimum(peak, max_power / np.maximum(speed, 1e-9)), 0.0)
                    probe_data.ctrl[:] = np.clip(torque, -limit, limit)[actuator_joint]
                    mujoco.mj_forward(probe_model, probe_data)
                    probe_acc, _ = _rotate_to_base(quaternion, probe_data.qacc[0:3])
                    probes.append(torque)
                    executed.append(probe_data.qfrc_actuator[joint_dof].copy())
                    accelerations.append(probe_data.qacc[joint_dof].copy())
                    base_accelerations.append(np.concatenate([probe_acc, probe_data.qacc[3:6]]))
                    # Re-evaluate actuator limits and contact dynamics at every
                    # physics step; never extrapolate a stiff contact impulse.
                    for _substep in range(substeps):
                        speed = np.abs(probe_data.qvel[joint_dof])
                        limit = np.minimum(peak, max_power / np.maximum(speed, 1e-9))
                        limit = np.where(speed <= max_velocity, limit, 0.0)
                        probe_data.ctrl[:] = np.clip(torque, -limit, limit)[actuator_joint]
                        apply_external(probe_data)
                        mujoco.mj_step(probe_model, probe_data)
                    next_linear, next_rotation = _rotate_to_base(probe_data.qpos[3:7], probe_data.qvel[:3])
                    next_values["q"].append(probe_data.qpos[joint_qpos].copy())
                    next_values["qd"].append(probe_data.qvel[joint_dof].copy())
                    next_values["R"].append(next_rotation)
                    next_values["x"].append(probe_data.qpos[:3].copy())
                    next_values["v"].append(next_linear)
                    next_values["w"].append(probe_data.qvel[3:6].copy())
                    next_values["valid"].append(
                        bool(np.isfinite(probe_data.qpos).all() and np.isfinite(probe_data.qvel).all()
                             and abs(probe_data.time - data.time - substeps * timestep) < 1e-8)
                    )
                if probes:
                    log["probe"].append(np.stack(probes))
                    log["probe_exec"].append(np.stack(executed))
                    log["probe_acc"].append(np.stack(accelerations))
                    log["probe_base"].append(np.stack(base_accelerations))
                    for key, values in next_values.items():
                        log[f"next_{key}"].append(np.stack(values))
            for _ in range(substeps):
                apply_external(data)
                mujoco.mj_step(model, data)
            up = data.xmat[1].reshape(3, 3)[2, 2]
            if step >= settle and (data.qpos[2] < 0.5 * height0 or up < math.cos(math.radians(50))):
                break
        if len(log["q"]) < 20:
            continue

        def tensor(key):
            return torch.from_numpy(np.asarray(log[key], dtype=np.float64))

        trajectories.append(
            Trajectory(
                embodiment=embodiment,
                dt=dt,
                positions=tensor("q"),
                velocities=tensor("qd"),
                accelerations=tensor("qdd"),
                applied_torque=tensor("tau"),
                actions=tensor("cmd"),
                action_type="position",
                base_orientation=tensor("R"),
                base_position=tensor("x"),
                base_linear_velocity=tensor("v"),
                base_angular_velocity=tensor("w"),
                base_linear_acceleration=tensor("a"),
                base_angular_acceleration=tensor("alpha"),
                contacts=torch.from_numpy(np.asarray(log["contact"])),
                base_external_wrench=tensor("ext"),
                exact_dynamics=True,
                probe_torques=tensor("probe") if log["probe"] else None,
                probe_executed=tensor("probe_exec") if log["probe"] else None,
                probe_accelerations=tensor("probe_acc") if log["probe"] else None,
                probe_base_accelerations=tensor("probe_base") if log["probe"] else None,
                probe_next_positions=tensor("next_q") if log["probe"] else None,
                probe_next_velocities=tensor("next_qd") if log["probe"] else None,
                probe_next_base_orientation=tensor("next_R") if log["probe"] else None,
                probe_next_base_position=tensor("next_x") if log["probe"] else None,
                probe_next_base_linear_velocity=tensor("next_v") if log["probe"] else None,
                probe_next_base_angular_velocity=tensor("next_w") if log["probe"] else None,
                probe_next_valid=tensor("next_valid").bool() if log["probe"] else None,
                fd_ground_geometry=dict(radius=geometry.radius, sole_offset=list(geometry.sole_offset),
                                        foot_size=list(geometry.foot_size), normal_world=[0., 0., 1.], plane_offset=0.),
                fd_ground_friction=friction,
            )
        )
    return trajectories


GAIN_MODES = ("peak_torque", "mass")


def ground_specs(
    specs: tuple[ActuatorSpec, ...],
    gain_scale: float = 1.0,
    gain_mode: str = "peak_torque",
    total_mass: float | None = None,
    kp_per_kg: float | None = None,
) -> tuple[ActuatorSpec, ...]:
    """Return specs in position mode with the simulator's PD gains.

    ``peak_torque`` (default) sets ``K_p = 2 gain_scale tau^peak`` (peak torque at
    0.5 rad of error). ``mass`` sets the same ``K_p = gain_scale kp_per_kg m`` on every
    joint, proportional to the robot's total mass as GenLoco scales its PD gains
    (Feng et al., CoRL 2022, PMLR 205:1893-1903, Sec. 3.1 "PD gains"; proposal G1).
    ``K_d = 0.03 K_p`` in both modes.

    Args:
        specs (tuple[ActuatorSpec, ...]): Actuator specs.
        gain_scale (float): Multiplier of the gains.
        gain_mode (str): ``peak_torque`` or ``mass``.
        total_mass (float | None): Robot mass in kg (``mass`` mode).
        kp_per_kg (float | None): Stiffness per kg of robot (``mass`` mode); no
            default, take it from a reference robot.

    Returns:
        tuple[ActuatorSpec, ...]: Updated specs.

    Raises:
        ValueError: The mode is unknown or ``mass`` mode lacks its inputs.
    """
    from dataclasses import replace

    if gain_mode not in GAIN_MODES:
        raise ValueError(f"gain_mode must be one of {GAIN_MODES}")
    if gain_mode == "mass" and (total_mass is None or kp_per_kg is None):
        raise ValueError("gain_mode 'mass' needs total_mass and kp_per_kg")
    output = []
    for spec in specs:
        if spec.mode == "passive":
            output.append(spec)
            continue
        if gain_mode == "mass":
            kp = gain_scale * kp_per_kg * total_mass
        else:
            kp = gain_scale * 2.0 * spec.peak_torque
        output.append(replace(spec, mode="position", kp=kp, kd=0.03 * kp))
    return tuple(output)
