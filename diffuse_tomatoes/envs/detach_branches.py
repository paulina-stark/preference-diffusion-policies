import numpy as np
import mujoco

def detach_on_force(model, data, branch_geoms, welds, gripper_geom_ids, threshold=150):
    for i in range(data.ncon):
        contact = data.contact[i]

        for branch_name, branch_geom_id in branch_geoms.items():
            weld_id = welds[branch_name]

            if weld_id == -1 or branch_geom_id == -1:
                continue  # Skip if geom or weld not found

            # Check if contact is between branch geom and any gripper geom
            if (contact.geom1 == branch_geom_id and contact.geom2 in gripper_geom_ids) or \
               (contact.geom2 == branch_geom_id and contact.geom1 in gripper_geom_ids):

                c_force = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, c_force)
                normal_force = c_force[0]

                if normal_force > threshold:
                    data.eq_active[weld_id] = 0