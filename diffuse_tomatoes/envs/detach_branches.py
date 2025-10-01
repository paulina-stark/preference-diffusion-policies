import numpy as np
import mujoco

def _bounding_radius(model, geom_id: int) -> float:
    """Cheap upper bound on a geom's extent from its center."""
    gtype = model.geom_type[geom_id]
    size = model.geom_size[geom_id]

    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(size[0])  # radius
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        # size = [hx, hy, hz] (half-extents); sphere radius = ||half-extents||
        return float(np.linalg.norm(size[:3]))
    if gtype in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        r, hh = float(size[0]), float(size[1])  # radius, half-height
        return float(np.hypot(r, hh))  # sqrt(r^2 + hh^2)
    # Fallback (for other types)
    return float(np.linalg.norm(size[:3]))

def precompute_near_culling(model, gripper_geom_ids, branch_geom_ids):
    """Precompute per-geom bounding radii; returns arrays you can reuse every step."""
    ids = set(gripper_geom_ids) | set(branch_geom_ids)
    radii = np.zeros(model.ngeom, dtype=np.float32)
    for gid in ids:
        radii[gid] = _bounding_radius(model, gid)
    return (np.array(gripper_geom_ids, dtype=np.int32),
            np.array(branch_geom_ids, dtype=np.int32),
            radii)

def any_gripper_near_branch(data, gripper_ids, branch_ids, radii, safety: float = 0.015) -> bool:
    """True if any gripper geom is within (r_g + r_b + safety) of any branch geom."""
    if gripper_ids.size == 0 or branch_ids.size == 0:
        return False

    gp = data.geom_xpos[gripper_ids]   # (G,3)
    bp = data.geom_xpos[branch_ids]    # (B,3)

    # pairwise squared distances
    diff = gp[:, None, :] - bp[None, :, :]
    d2 = np.einsum('ijk,ijk->ij', diff, diff, optimize=True)

    rg = radii[gripper_ids][:, None]
    rb = radii[branch_ids][None, :]
    thr2 = (rg + rb + safety) ** 2

    return bool(np.any(d2 <= thr2))

def detach_on_force_fast(model, data, branch_geomid_to_detach_fn, gripper_geom_ids, force_threshold=10.0):
    """Detach branches when gripper is pulling them in +X direction in the gripper's frame.

    Args:
        model: MuJoCo model
        data: MuJoCo data
        branch_geomid_to_detach_fn: Dict mapping branch geom IDs to detach functions
        gripper_geom_ids: List of gripper geometry IDs (should contain gripper_mover_box2)
        force_threshold: Minimum force in +X direction to trigger detachment (N)

    Returns:
        List of tuples (contact_pos, pull_direction_world, force_factor) for visualization
    """
    gripper_set = set(gripper_geom_ids)
    viz_data = []

    # Get gripper_mover_box2 geom ID and its body
    gripper_mover_box2_id = None
    for gid in gripper_geom_ids:
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if geom_name == "gripper_mover_box2":
            gripper_mover_box2_id = gid
            break

    if gripper_mover_box2_id is None:
        return viz_data  # Can't determine gripper frame

    # Get gripper body ID and its rotation matrix
    gripper_body_id = model.geom_bodyid[gripper_mover_box2_id]
    R_gripper = data.xmat[gripper_body_id].reshape(3, 3)  # Gripper body rotation matrix

    # Pull direction in gripper frame is -X
    pull_direction_gripper = np.array([-1.0, 0.0, 0.0])
    # Transform to world frame
    pull_direction_world = R_gripper @ pull_direction_gripper

    # Cache ncon to avoid race conditions where it changes during iteration
    ncon = data.ncon
    for i in range(ncon):
        # Additional safety check in case contact array changed
        if i >= len(data.contact):
            break
        c = data.contact[i]
        g1, g2 = c.geom1, c.geom2

        # Check if this is a gripper-branch contact
        if not ((g1 in branch_geomid_to_detach_fn and g2 in gripper_set) or
                (g2 in branch_geomid_to_detach_fn and g1 in gripper_set)):
            continue

        # Identify which geom is the branch
        branch_gid = g1 if g1 in branch_geomid_to_detach_fn else g2

        # Get contact force in world frame
        R_contact = c.frame.reshape(3, 3)
        cf = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, cf)

        # Force in contact frame
        f_contact = cf[:3]
        # Transform to world frame
        f_world = R_contact @ f_contact

        # Force on the branch (opposite if branch is geom1)
        if g1 in branch_geomid_to_detach_fn:
            f_on_branch = -f_world
        else:
            f_on_branch = f_world

        # Check force component along gripper's +X direction (pulling)
        force_along_pull = np.dot(f_on_branch, pull_direction_world)

        # Calculate force factor for visualization
        force_factor = force_along_pull / force_threshold

        # Store visualization data (contact position, pull direction, force factor)
        contact_pos = c.pos.copy()
        viz_data.append((contact_pos, pull_direction_world.copy(), force_factor))

        # Debug output (uncomment to see forces)
        # branch_body_id = model.geom_bodyid[branch_gid]
        # branch_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, branch_body_id)
        # print(f"{branch_name}: normal_force={cf[0]:.2f}N, pull_force_x={force_along_pull:.2f}N")

        # Detach if pulling hard enough along gripper's +X direction
        if force_along_pull > force_threshold:
            detach_fn = branch_geomid_to_detach_fn[branch_gid]
            detach_fn()
            branch_body_id = model.geom_bodyid[branch_gid]
            branch_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, branch_body_id)
            print(f"Detached {branch_name}! (pull force: {force_along_pull:.2f}N)")

    return viz_data
