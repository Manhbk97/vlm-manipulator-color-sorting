#!/usr/bin/env python3
"""
Partition-aware motion planning (Upgrade_version)

Implements the 4-layer planning stack described in partition_planning.md:

    Task  ->  Path  ->  Trajectory  ->  Low-level Control

Only the *Path* layer knows the partition exists. The key idea borrowed from
MoveIt Task Constructor: when the robot is carrying an object (it is "attached"),
the collision volume the planner must keep clear of the wall is the
end-effector PLUS the object -- so the forbidden band around the wall is inflated
by the object's size and the fly-over height is raised so the object's BOTTOM
(not the tool tip) clears the wall.

This module is intentionally free of CLIP / scene logic; it only needs a few
geometric handles from the simulation (robot id, end-effector link, partition
id + config). The facade `move_planned(sim, goal_xyz, attached=...)` wires the
whole stack together and is meant to replace `move_to_position` /
`safe_move_to_position` for horizontal transfers.
"""

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pybullet as p


# Panda end-effector link index used everywhere for IK / pose queries.
END_EFFECTOR_LINK = 11
NUM_ARM_JOINTS = 7

# Approximate radius of the end-effector / fingers when the hand is empty.
R_EE = 0.05


# ----------------------------------------------------------------------------- #
#  Layer 1 data: what the lower layers receive (Task -> Path)
# ----------------------------------------------------------------------------- #
@dataclass
class AttachedObject:
    """An object currently grasped and rigidly moving with the end-effector."""
    name: str                                  # e.g. 'red_cube'
    body_id: int                               # PyBullet body id (for contact checks)
    half_extents: Tuple[float, float, float]   # (hx, hy, hz) from the object AABB at grasp time
    grasp_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # object center - EE point


@dataclass
class MotionRequest:
    """One 'move the end-effector from where it is to goal_xyz' request."""
    goal_xyz: Tuple[float, float, float]
    keep_orientation: bool = True              # keep tool pointing down (pick/place)
    attached: Optional[AttachedObject] = None  # carried object, or None if hand empty


# ----------------------------------------------------------------------------- #
#  Carry geometry: how big is the robot's "footprint" right now?
# ----------------------------------------------------------------------------- #
def carry_radius(attached: Optional[AttachedObject]) -> float:
    """
    Horizontal radius the robot occupies. Empty hand -> just the tool (R_EE).
    Carrying -> tool + how far the object sticks out sideways.
    """
    if attached is None:
        return R_EE
    hx, hy, _ = attached.half_extents
    return R_EE + max(hx, hy)


def carry_bottom_drop(attached: Optional[AttachedObject]) -> float:
    """
    How far below the end-effector point the lowest carried geometry reaches.
    Empty hand -> 0. Carrying -> object half-height + any downward grasp offset.
    Used so the OBJECT's bottom (not the tool tip) clears the wall top.
    """
    if attached is None:
        return 0.0
    _, _, hz = attached.half_extents
    return hz + abs(attached.grasp_offset[2])


# ----------------------------------------------------------------------------- #
#  Layer 2: Path planning -- the only layer that knows about the partition
# ----------------------------------------------------------------------------- #
class PartitionAwarePathPlanner:
    """
    Plans a collision-free polyline of end-effector waypoints around the table
    partition. Implements 'Phuong an A' (fly over the wall) from the design doc.
    """

    def __init__(self, sim):
        self.sim = sim
        self._aabb_cache = None

    def _partition_aabb(self):
        """
        (xmin, xmax, ymin, ymax, top_z) of the partition wall, from its live AABB.
        Cached -- the wall is static. Returns None if there is no partition.
        """
        if self._aabb_cache is not None:
            return self._aabb_cache
        part_id = getattr(self.sim, 'partition_id', None)
        if part_id is None:
            return None
        amin, amax = p.getAABB(part_id)
        self._aabb_cache = (amin[0], amax[0], amin[1], amax[1], amax[2])
        return self._aabb_cache

    def _axis(self):
        return self.sim.partition.get('axis', 'y')

    def _clearance(self):
        return self.sim.partition.get('clearance', 0.05)

    def _margin(self):
        return self.sim.partition.get('margin', 0.03)

    def segment_hits_partition(self, a_xy, b_xy, inflate=0.0) -> bool:
        """
        Does the horizontal segment a_xy -> b_xy cross the (inflated) wall band?

        axis 'y': wall is a vertical plane at x = cx, spanning [ymin, ymax].
                  The path crosses it if a.x and b.x straddle the band in x AND
                  the crossing y falls within the wall's y-span (both inflated).
        axis 'x': symmetric with x and y swapped.
        """
        aabb = self._partition_aabb()
        if aabb is None:
            return False
        xmin, xmax, ymin, ymax, _ = aabb
        m = self._margin() + inflate

        if self._axis() == 'y':
            lo, hi = xmin - m, xmax + m          # wall thickness band in x
            span_lo, span_hi = ymin - m, ymax + m
            ax, bx = a_xy[0], b_xy[0]
            ay, by = a_xy[1], b_xy[1]
        else:
            lo, hi = ymin - m, ymax + m          # wall thickness band in y
            span_lo, span_hi = xmin - m, xmax + m
            ax, bx = a_xy[1], b_xy[1]
            ay, by = a_xy[0], b_xy[0]

        cx = 0.5 * (lo + hi)                      # wall center along its thin axis

        # Both endpoints on the same side of the wall center -> no crossing.
        if (ax - cx) * (bx - cx) > 0:
            # ...unless an endpoint sits *inside* the thick band itself.
            if not (lo <= ax <= hi or lo <= bx <= hi):
                return False

        # Find the along-wall coordinate where the segment crosses x = cx.
        if abs(bx - ax) < 1e-9:
            cross = ay                            # parallel-ish: use endpoint
        else:
            t = (cx - ax) / (bx - ax)
            t = max(0.0, min(1.0, t))
            cross = ay + t * (by - ay)

        return span_lo <= cross <= span_hi

    def plan_path(self, req: MotionRequest, start_xyz):
        """
        Return the FIRST candidate path (fly-over) from start to req.goal_xyz.
        Kept for backward compatibility; move_planned() now iterates over
        plan_path_candidates() and simulation-checks each one.
        """
        cands = self.plan_path_candidates(req, start_xyz)
        return cands[0]

    def plan_path_candidates(self, req: MotionRequest, start_xyz):
        """
        Generate an ORDERED list of candidate collision-free polylines, from
        cheapest to most evasive. move_planned() tries them in order and picks
        the first that passes a full-arm simulation collision check.

        Order:
          0. straight line            -- if it doesn't cross the wall at all.
          1. fly over (base height)   -- Phuong an A.
          2. fly over, higher         -- extra vertical clearance.
          3. skirt past the near edge -- go around one end of the wall (Phuong an B).
          4. skirt past the far edge  -- around the other end.
          5. fly over, wider margin   -- last resort, larger horizontal buffer.

        Args:
            req (MotionRequest): goal + attached object (if any).
            start_xyz (seq[float]): current end-effector position.

        Returns:
            list[list[tuple]]: candidate paths, each first=start last=goal.
        """
        start = tuple(start_xyz)
        goal = tuple(req.goal_xyz)
        a_xy = (start[0], start[1])
        b_xy = (goal[0], goal[1])
        inflate = carry_radius(req.attached) if req.attached else 0.0

        # 0. Direct line if it never crosses the wall.
        if not self.segment_hits_partition(a_xy, b_xy, inflate=inflate):
            return [[start, goal]]

        aabb = self._partition_aabb()
        xmin, xmax, ymin, ymax, top_z = aabb
        drop = carry_bottom_drop(req.attached)
        base_z = max(top_z + self._clearance() + drop, start[2], goal[2])

        candidates = []

        def fly_over(z):
            return [start,
                    (start[0], start[1], z),
                    (goal[0], goal[1], z),
                    goal]

        # 1 & 2. Fly over at base height, then noticeably higher.
        candidates.append(fly_over(base_z))
        candidates.append(fly_over(base_z + 0.15))

        # 3 & 4. Skirt around an END of the wall, staying low. Insert a waypoint
        # just outside the wall's along-axis span, on the same height as start,
        # then proceed to goal. Works when the wall is short enough to go around.
        m = self._margin() + inflate
        mid_z = max(start[2], goal[2])
        if self._axis() == 'y':
            # wall spans y in [ymin, ymax]; go around via y just past an end.
            for edge_y in (ymin - m, ymax + m):
                candidates.append([
                    start,
                    (a_xy[0], edge_y, mid_z),   # slide to the wall's end (start side)
                    (b_xy[0], edge_y, mid_z),   # cross past the end to goal side
                    goal,
                ])
        else:
            for edge_x in (xmin - m, xmax + m):
                candidates.append([
                    start,
                    (edge_x, a_xy[1], mid_z),
                    (edge_x, b_xy[1], mid_z),
                    goal,
                ])

        # 5. Fly over even higher as a final fallback.
        candidates.append(fly_over(base_z + 0.30))

        return candidates

    def validate_path(self, path, attached=None) -> bool:
        """
        Re-check that no horizontal sub-segment of `path` crosses the wall while
        below the fly-over height (accounting for the carried object's size).
        Used by tests. A path is valid if every low sub-segment is clear.
        """
        aabb = self._partition_aabb()
        if aabb is None:
            return True
        top_z = aabb[4]
        inflate = carry_radius(attached) if attached else 0.0
        safe_z = top_z + self._clearance() + carry_bottom_drop(attached)
        for a, b in zip(path[:-1], path[1:]):
            # If either endpoint is below the safe height, the sub-segment must
            # not cross the wall band.
            if min(a[2], b[2]) < safe_z - 1e-6:
                if self.segment_hits_partition((a[0], a[1]), (b[0], b[1]), inflate):
                    return False
        return True


# ----------------------------------------------------------------------------- #
#  Layer 3: Trajectory -- waypoints -> smooth joint setpoints
# ----------------------------------------------------------------------------- #
def ik_for_waypoints(sim, path, keep_orientation=True):
    """IK each Cartesian waypoint into a 7-DOF joint configuration."""
    if keep_orientation:
        orient = p.getQuaternionFromEuler([np.pi, 0, 0])
    else:
        orient = None
    configs = []
    for wp in path:
        q = p.calculateInverseKinematics(
            sim.robot_id,
            endEffectorLinkIndex=END_EFFECTOR_LINK,
            targetPosition=list(wp),
            targetOrientation=orient,
            maxNumIterations=100,
            residualThreshold=1e-5,
        )
        configs.append(list(q[:NUM_ARM_JOINTS]))
    return configs


def time_parameterize(q_list, max_step=0.05):
    """
    Minimal trajectory smoothing: linearly interpolate between consecutive joint
    configs so no single joint jumps more than `max_step` rad per setpoint. This
    keeps motion continuous without a full trapezoidal profile (left as a future
    upgrade per the design doc).

    Returns:
        list[list[float]]: dense joint setpoints.
    """
    if not q_list:
        return []
    setpoints = [q_list[0]]
    for q0, q1 in zip(q_list[:-1], q_list[1:]):
        q0 = np.asarray(q0)
        q1 = np.asarray(q1)
        max_delta = float(np.max(np.abs(q1 - q0)))
        n = max(1, int(np.ceil(max_delta / max_step)))
        for i in range(1, n + 1):
            setpoints.append((q0 + (q1 - q0) * (i / n)).tolist())
    return setpoints


# ----------------------------------------------------------------------------- #
#  Layer 4: Low-level control -- drive the joints, optionally check wall contact
# ----------------------------------------------------------------------------- #
def execute_trajectory(sim, setpoints, attached=None, settle_steps=10,
                       check_contact=True, force=500, max_velocity=1.0):
    """
    Send each joint setpoint to the arm and step physics. If carrying an object,
    optionally warn when the arm OR the carried object touches the partition.

    Returns:
        bool: True if no wall contact was detected (or checking disabled).
    """
    part_id = getattr(sim, 'partition_id', None)
    clean = True
    for q in setpoints:
        for j in range(NUM_ARM_JOINTS):
            p.setJointMotorControl2(
                sim.robot_id, j, p.POSITION_CONTROL,
                targetPosition=q[j], force=force, maxVelocity=max_velocity,
            )
        for _ in range(settle_steps):
            p.stepSimulation()
            if sim.gui_mode:
                time.sleep(1. / 240.)

        if check_contact and part_id is not None:
            if p.getContactPoints(bodyA=sim.robot_id, bodyB=part_id):
                clean = False
                print("   ⚠️  arm touched the partition during transit")
            if attached is not None and p.getContactPoints(
                    bodyA=attached.body_id, bodyB=part_id):
                clean = False
                print(f"   ⚠️  carried {attached.name} touched the partition")
    return clean


# ----------------------------------------------------------------------------- #
#  Pre-flight collision check: simulate a path WITHOUT executing it.
# ----------------------------------------------------------------------------- #
def simulate_path_collision(sim, setpoints, attached=None, safety_dist=0.005):
    """
    Dry-run a joint trajectory and report whether the WHOLE ARM (and the carried
    object) would touch the partition -- without actually moving the robot.

    It snapshots every arm joint, resets the joints to each setpoint in turn,
    queries getClosestPoints against the wall (full-body, not just the EE), then
    restores the original joint state. Nothing is executed, so the robot never
    physically hits the wall while we search for a good path.

    Args:
        sim: simulation (robot_id, partition_id).
        setpoints (list[list[float]]): dense joint configs from time_parameterize.
        attached (AttachedObject|None): carried object to also check.
        safety_dist (float): treat closest-distance below this as a collision.

    Returns:
        bool: True if the path is COLLISION-FREE for the whole arm.
    """
    part_id = getattr(sim, 'partition_id', None)
    if part_id is None or not setpoints:
        return True

    # Snapshot current arm joint positions (and the carried object's pose) so we
    # can restore everything -- this is a dry run, it must leave no trace.
    saved = [p.getJointState(sim.robot_id, j)[0] for j in range(NUM_ARM_JOINTS)]
    saved_obj = None
    if attached is not None:
        saved_obj = p.getBasePositionAndOrientation(attached.body_id)

    collision_free = True
    try:
        for q in setpoints:
            for j in range(NUM_ARM_JOINTS):
                p.resetJointState(sim.robot_id, j, q[j])
            # Full-arm proximity to the wall (no stepping -> kinematic only).
            pts = p.getClosestPoints(bodyA=sim.robot_id, bodyB=part_id,
                                     distance=safety_dist)
            if pts:
                collision_free = False
                break
            if attached is not None:
                # Approximate the carried object's pose as rigidly offset from
                # the EE (it isn't a child body in this sim), then check it too.
                ee = p.getLinkState(sim.robot_id, END_EFFECTOR_LINK)[0]
                obj_pos = [ee[0] + attached.grasp_offset[0],
                           ee[1] + attached.grasp_offset[1],
                           ee[2] + attached.grasp_offset[2]]
                p.resetBasePositionAndOrientation(
                    attached.body_id, obj_pos,
                    p.getBasePositionAndOrientation(attached.body_id)[1])
                opts = p.getClosestPoints(bodyA=attached.body_id, bodyB=part_id,
                                          distance=safety_dist)
                if opts:
                    collision_free = False
                    break
    finally:
        # Restore arm joints and the object pose exactly as before the dry run.
        for j in range(NUM_ARM_JOINTS):
            p.resetJointState(sim.robot_id, j, saved[j])
        if saved_obj is not None:
            p.resetBasePositionAndOrientation(attached.body_id, saved_obj[0],
                                              saved_obj[1])

    return collision_free


# ----------------------------------------------------------------------------- #
#  Facade: Task layer asks for one transfer; this runs Path->Traj->Control.
# ----------------------------------------------------------------------------- #
def move_planned(sim, goal_xyz, attached=None, keep_orientation=True,
                 check_contact=True):
    """
    Move the end-effector to goal_xyz along a partition-free path. Tries several
    candidate paths in order and SIMULATES each (full-arm collision check)
    before committing, so if one path would graze the wall it transparently
    falls back to another (higher fly-over, skirt around an edge, wider margin).

    Drop-in replacement for safe_move_to_position on horizontal transfers.

    Args:
        sim: the simulation (needs robot_id, partition_id, partition, gui_mode).
        goal_xyz: target end-effector position.
        attached (AttachedObject|None): object currently carried.
        keep_orientation (bool): keep the tool pointing down.
        check_contact (bool): also verify no wall contact during execution.

    Returns:
        bool: True if a path was executed (and, if check_contact, stayed clean).
    """
    start = p.getLinkState(sim.robot_id, END_EFFECTOR_LINK)[0]
    req = MotionRequest(goal_xyz=tuple(goal_xyz),
                        keep_orientation=keep_orientation, attached=attached)

    planner = sim._path_planner
    candidates = planner.plan_path_candidates(req, start)

    chosen = None
    chosen_setpoints = None
    for idx, path in enumerate(candidates):
        q_list = ik_for_waypoints(sim, path, keep_orientation=keep_orientation)
        setpoints = time_parameterize(q_list)
        # Dry-run: does the whole arm (and object) clear the wall?
        if simulate_path_collision(sim, setpoints, attached=attached):
            chosen, chosen_setpoints = path, setpoints
            if idx > 0 or len(path) > 2:
                kind = "direct" if len(path) == 2 else f"candidate #{idx}"
                print(f"   🧭 partition-aware path: {kind}, {len(path)} waypoints "
                      f"(carry={'yes' if attached else 'no'})")
            break
        else:
            print(f"   ↪️  candidate #{idx} would touch the wall; trying another path...")

    if chosen is None:
        # No candidate is provably clean; use the highest fly-over as a last
        # resort and let execute_trajectory's runtime check warn if it grazes.
        print("   ⚠️  no collision-free path found; using highest fly-over fallback.")
        path = candidates[-1]
        q_list = ik_for_waypoints(sim, path, keep_orientation=keep_orientation)
        chosen_setpoints = time_parameterize(q_list)

    return execute_trajectory(sim, chosen_setpoints, attached=attached,
                              check_contact=check_contact)


def make_attached_object(sim, object_name):
    """
    Build an AttachedObject for `object_name` from its live AABB at grasp time.
    Call this right after the gripper closes (the ATTACH step).
    """
    info = sim.objects[object_name]
    obj_id = info['id']
    amin, amax = p.getAABB(obj_id)
    half = ((amax[0] - amin[0]) / 2.0,
            (amax[1] - amin[1]) / 2.0,
            (amax[2] - amin[2]) / 2.0)
    # Grasp offset: object center relative to the end-effector point.
    ee = p.getLinkState(sim.robot_id, END_EFFECTOR_LINK)[0]
    center, _ = p.getBasePositionAndOrientation(obj_id)
    offset = (center[0] - ee[0], center[1] - ee[1], center[2] - ee[2])
    return AttachedObject(name=object_name, body_id=obj_id,
                          half_extents=half, grasp_offset=offset)
