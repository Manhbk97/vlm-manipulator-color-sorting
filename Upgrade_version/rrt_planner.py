#!/usr/bin/env python3
"""
Joint-space RRT planner (Upgrade_version, "Phuong an C")

Why this exists
---------------
Flying the end-effector over a tall partition is not enough: the Panda's elbow
(link 4) trails ~0.2 m behind the tool, so when the tool reaches a far-side point
the elbow lands right inside a tall wall. No Cartesian fly-over / skirt path fixes
that, because the arm's redundancy is what must change -- the SAME tool pose can
be reached with the elbow tucked LOW (verified: the far goal is reachable with the
whole arm clear of a 0.4 m wall, with the elbow dropped to z~0.56).

So we plan in CONFIGURATION SPACE (the 7 arm joints) with a full-body collision
check against the wall. RRT samples random joint configs, grows a tree toward the
goal config, and only keeps motions whose interpolated steps are collision-free
for the whole arm. The result is a list of joint configurations (a path in
joint-space) that `execute_trajectory` can drive directly.

This plugs into the 4-layer stack as the last-resort Path solver: when every
Cartesian candidate would graze the wall, move_planned() falls back to RRT.
"""

import numpy as np
import pybullet as p

NUM_ARM_JOINTS = 7
END_EFFECTOR_LINK = 11

# Panda arm joint limits (rad). Conservative, matches the URDF.
JOINT_LOWER = [-2.90, -1.76, -2.90, -3.07, -2.90, -0.02, -2.90]
JOINT_UPPER = [2.90, 1.76, 2.90, -0.07, 2.90, 3.75, 2.90]


def _config_collision_free(robot_id, wall_id, q, safety_dist, extra_bodies=()):
    """Reset the arm to config q and report if the whole arm clears the wall."""
    for j in range(NUM_ARM_JOINTS):
        p.resetJointState(robot_id, j, q[j])
    if p.getClosestPoints(bodyA=robot_id, bodyB=wall_id, distance=safety_dist):
        return False
    for body in extra_bodies:
        if p.getClosestPoints(bodyA=body, bodyB=wall_id, distance=safety_dist):
            return False
    return True


def _edge_collision_free(robot_id, wall_id, q_from, q_to, safety_dist,
                         step=0.05, extra_bodies=()):
    """Densely sample the straight joint-space edge q_from->q_to for collisions."""
    q_from = np.asarray(q_from)
    q_to = np.asarray(q_to)
    dist = float(np.max(np.abs(q_to - q_from)))
    n = max(1, int(np.ceil(dist / step)))
    for i in range(1, n + 1):
        q = q_from + (q_to - q_from) * (i / n)
        if not _config_collision_free(robot_id, wall_id, q, safety_dist, extra_bodies):
            return False
    return True


def ik_solve(robot_id, goal_xyz, orient=None, seed=None):
    """One IK call (optionally seeded) returning a 7-DOF config."""
    kwargs = dict(maxNumIterations=200, residualThreshold=1e-5)
    if seed is not None:
        for j in range(NUM_ARM_JOINTS):
            p.resetJointState(robot_id, j, seed[j])
        kwargs.update(restPoses=list(seed), lowerLimits=JOINT_LOWER,
                      upperLimits=JOINT_UPPER,
                      jointRanges=[u - l for l, u in zip(JOINT_LOWER, JOINT_UPPER)])
    q = p.calculateInverseKinematics(
        robot_id, END_EFFECTOR_LINK, list(goal_xyz),
        targetOrientation=orient, **kwargs)
    return list(q[:NUM_ARM_JOINTS])


def find_clean_goal_config(robot_id, wall_id, goal_xyz, orient, safety_dist,
                           extra_bodies=(), n_seeds=200, rng=None):
    """
    Search IK seeds for a goal configuration that (a) reaches goal_xyz and
    (b) keeps the whole arm clear of the wall. Returns the config with the best
    clearance, or None if none reach the goal.
    """
    rng = rng or np.random.default_rng(0)
    best_q, best_clear = None, -1e9
    for _ in range(n_seeds):
        seed = [rng.uniform(JOINT_LOWER[i], JOINT_UPPER[i])
                for i in range(NUM_ARM_JOINTS)]
        q = ik_solve(robot_id, goal_xyz, orient, seed=seed)
        for j in range(NUM_ARM_JOINTS):
            p.resetJointState(robot_id, j, q[j])
        ee = p.getLinkState(robot_id, END_EFFECTOR_LINK)[0]
        if np.linalg.norm(np.array(ee) - np.array(goal_xyz)) > 0.03:
            continue  # IK didn't actually reach the goal
        pts = p.getClosestPoints(bodyA=robot_id, bodyB=wall_id, distance=1.0)
        clear = min((pt[8] for pt in pts), default=1.0)
        if clear > best_clear:
            best_clear, best_q = clear, q
        if clear > safety_dist:
            return q  # good enough, stop early
    return best_q


def plan_joint_rrt(sim, goal_xyz, orient=None, attached=None,
                   safety_dist=0.01, max_iters=3000, step_size=0.3,
                   goal_bias=0.2, seed=0):
    """
    Plan a collision-free joint-space path from the arm's CURRENT config to a
    configuration that reaches goal_xyz, avoiding the partition with the whole
    arm. Returns a list of joint configs (start..goal) or None if it fails.

    Args:
        sim: needs robot_id, partition_id; optionally gui_mode.
        goal_xyz: Cartesian goal for the end-effector.
        orient: target tool orientation (or None to leave free).
        attached (AttachedObject|None): carried object also collision-checked.
        safety_dist (float): min clearance to the wall (m).
        max_iters, step_size, goal_bias, seed: RRT hyperparameters.

    Returns:
        list[list[float]] | None
    """
    robot_id = sim.robot_id
    wall_id = getattr(sim, 'partition_id', None)
    if wall_id is None:
        return None
    rng = np.random.default_rng(seed)
    extra = (attached.body_id,) if attached is not None else ()

    # Snapshot current config (the RRT start) so we can restore later.
    saved = [p.getJointState(robot_id, j)[0] for j in range(NUM_ARM_JOINTS)]
    saved_obj = (p.getBasePositionAndOrientation(attached.body_id)
                 if attached is not None else None)
    q_start = list(saved)

    try:
        q_goal = find_clean_goal_config(robot_id, wall_id, goal_xyz, orient,
                                        safety_dist, extra, rng=rng)
        if q_goal is None:
            return None
        if not _config_collision_free(robot_id, wall_id, q_start, safety_dist, extra):
            # Start already in collision -> nudge handled by caller; give up here.
            return None

        # --- RRT main loop -------------------------------------------------- #
        tree = [np.asarray(q_start)]
        parents = [-1]
        lower = np.array(JOINT_LOWER)
        upper = np.array(JOINT_UPPER)
        q_goal_arr = np.asarray(q_goal)

        for _ in range(max_iters):
            # Sample (with goal bias).
            if rng.random() < goal_bias:
                q_rand = q_goal_arr
            else:
                q_rand = rng.uniform(lower, upper)

            # Nearest node.
            d = [np.linalg.norm(q_rand - node) for node in tree]
            i_near = int(np.argmin(d))
            q_near = tree[i_near]

            # Step toward sample.
            direction = q_rand - q_near
            norm = np.linalg.norm(direction)
            if norm < 1e-9:
                continue
            q_new = q_near + direction / norm * min(step_size, norm)
            q_new = np.clip(q_new, lower, upper)

            if not _edge_collision_free(robot_id, wall_id, q_near, q_new,
                                        safety_dist, extra_bodies=extra):
                continue

            tree.append(q_new)
            parents.append(i_near)

            # Try to connect to goal.
            if np.linalg.norm(q_new - q_goal_arr) < step_size:
                if _edge_collision_free(robot_id, wall_id, q_new, q_goal_arr,
                                        safety_dist, extra_bodies=extra):
                    tree.append(q_goal_arr)
                    parents.append(len(tree) - 2)
                    # Reconstruct path.
                    path = []
                    idx = len(tree) - 1
                    while idx != -1:
                        path.append(tree[idx].tolist())
                        idx = parents[idx]
                    return list(reversed(path))
        return None
    finally:
        for j in range(NUM_ARM_JOINTS):
            p.resetJointState(robot_id, j, saved[j])
        if saved_obj is not None:
            p.resetBasePositionAndOrientation(attached.body_id, saved_obj[0],
                                              saved_obj[1])


def shortcut_smooth(sim, joint_path, safety_dist=0.01, attached=None,
                    iters=100, seed=1):
    """
    Post-process an RRT path: repeatedly try to replace two random nodes with a
    direct edge if that edge is collision-free, shortening jagged paths.
    """
    if joint_path is None or len(joint_path) <= 2:
        return joint_path
    robot_id = sim.robot_id
    wall_id = sim.partition_id
    extra = (attached.body_id,) if attached is not None else ()
    rng = np.random.default_rng(seed)
    saved = [p.getJointState(robot_id, j)[0] for j in range(NUM_ARM_JOINTS)]
    path = [list(q) for q in joint_path]
    try:
        for _ in range(iters):
            if len(path) <= 2:
                break
            i = rng.integers(0, len(path) - 1)
            j = rng.integers(i + 1, len(path))
            if j - i < 2:
                continue
            if _edge_collision_free(robot_id, wall_id, path[i], path[j],
                                    safety_dist, extra_bodies=extra):
                path = path[:i + 1] + path[j:]
    finally:
        for k in range(NUM_ARM_JOINTS):
            p.resetJointState(robot_id, k, saved[k])
    return path
