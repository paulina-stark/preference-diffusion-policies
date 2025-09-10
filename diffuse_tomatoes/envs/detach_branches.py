import numpy as np
import mujoco


def detach_on_force(model, data, branch_geoms, welds, gripper_geom_ids, threshold=25):
    necessary_contacts = set(["gripper_mover_box2"])
    relevant_contacts = set()
    for i in range(data.ncon):
        contact = data.contact[i]

        for branch_name, branch_geom_id in branch_geoms.items():
            if branch_name == "branch1_lower":
                continue

            weld_id = welds[branch_name]

            if weld_id == -1 or branch_geom_id == -1:
                continue  # Skip if geom or weld not found
            
            contact_1_name = model.geom(contact.geom1).name
            contact_2_name = model.geom(contact.geom2).name
            if contact_1_name in necessary_contacts:
                relevant_contacts.add(contact_1_name)
            if contact_2_name in necessary_contacts:
                relevant_contacts.add(contact_2_name)

            # Check if contact is between branch geom and any gripper geom
            if (contact.geom1 == branch_geom_id and contact.geom2 in gripper_geom_ids) or (
                contact.geom2 == branch_geom_id and contact.geom1 in gripper_geom_ids
            ):
                c_force = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, c_force)
                normal_force = c_force[0]

                if normal_force > threshold and necessary_contacts == relevant_contacts:
                    data.eq_active[weld_id] = 0

def reattach_all(data, branch_geoms, welds):
    for branch_name, branch_geom_id in branch_geoms.items():
        if branch_name == "branch1_lower":
            continue

        weld_id = welds[branch_name]

        if weld_id == -1 or branch_geom_id == -1:
            continue  # Skip if geom or weld not found

        data.eq_active[weld_id] = 1
