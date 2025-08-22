"""SE3 pose class."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .quat import Quat
from .vec3 import Vec3


class Pose3:
    """Dataclass holding a 3D pose."""

    x: float
    y: float
    z: float
    rot: Quat

    def __init__(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        rx: Optional[float] = None,
        ry: Optional[float] = None,
        rz: Optional[float] = None,
        w: Optional[float] = None,
        pos: Optional[Vec3] = None,
        rot: Optional[Quat] = None,
        pose3: Optional[Pose3] = None,
        degrees: bool = False,
    ) -> None:
        """Initialize the Pose3 object."""
        x, y, z, rot = self._parse_inputs(
            x=x, y=y, z=z, rx=rx, ry=ry, rz=rz, w=w, pos=pos, rot=rot, pose3=pose3, degrees=degrees
        )
        self.x = 0 if x is None else x
        self.y = 0 if y is None else y
        self.z = 0 if z is None else z
        self.rot = Quat() if rot is None else rot

    @property
    def pos(self) -> Vec3:
        """Return the position as a Vec3."""
        return Vec3(x=self.x, y=self.y, z=self.z)

    @pos.setter
    def pos(self, pos: Vec3) -> None:
        """Set the position with a Vec3."""
        self.x = pos.x
        self.y = pos.y
        self.z = pos.z

    @property
    def position(self) -> Vec3:
        """Return the position as a Vec3."""
        return self.pos

    @position.setter
    def position(self, position: Vec3) -> None:
        """Set the position with a Vec3."""
        self.pos = position

    @property
    def rotation(self) -> Quat:
        """Return the rotation as a Quat."""
        return self.rot

    @rotation.setter
    def rotation(self, rotation: Quat) -> None:
        """Set the rotation with a Quat."""
        self.rot = rotation

    @property
    def rx(self) -> float:
        """Return the rx component of the rotation quaternion."""
        return self.rot.x

    @property
    def ry(self) -> float:
        """Return the ry component of the rotation quaternion."""
        return self.rot.y

    @property
    def rz(self) -> float:
        """Return the rz component of the rotation quaternion."""
        return self.rot.z

    @property
    def w(self) -> float:
        """Return the w component of the rotation quaternion."""
        return self.rot.w

    def __str__(self) -> str:
        """Return a string representation of the pose."""
        rot = self.rot.to_euler(degrees=True)
        return f"Pose3{{pos: [{self.x}, {self.y}, {self.z}], rot: [{rot.x}, {rot.y}, {rot.z}]}}"

    def __repr__(self) -> str:
        """Return a string representation of the object."""
        rot = self.rot.to_euler(degrees=True)
        return f"Pose3(x={self.x}, y={self.y}, z={self.z}, rx={rot.x}, ry={rot.y}, rz={rot.z}, degrees=True)"

    def __eq__(self, other: Pose3) -> bool:
        """Check if two poses are equal. Overwrites the '==' operator."""
        if other is None:
            return False
        if type(self) != type(other):
            return False
        eq = True
        eq &= self.x == other.x
        eq &= self.y == other.y
        eq &= self.z == other.z
        eq &= self.rot == other.rot
        return eq

    def __hash__(self) -> int:
        """Compute hash for Pose3. Overwrites the 'hash()' function."""
        return hash((self.x, self.y, self.z, self.rx, self.ry, self.rz, self.w))

    def _assert_datatypes(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        rx: Optional[float] = None,
        ry: Optional[float] = None,
        rz: Optional[float] = None,
        w: Optional[float] = None,
        pos: Optional[Vec3] = None,
        rot: Optional[Quat] = None,
        pose3: Optional[Pose3] = None,
        degrees: bool = False,
    ) -> None:
        """Assert input datatypes are correct."""
        if x is not None:
            assert isinstance(x, float) or isinstance(x, int)
        if y is not None:
            assert isinstance(y, float) or isinstance(y, int)
        if z is not None:
            assert isinstance(z, float) or isinstance(z, int)
        if rx is not None:
            assert isinstance(rx, float) or isinstance(rx, int)
        if ry is not None:
            assert isinstance(ry, float) or isinstance(ry, int)
        if rz is not None:
            assert isinstance(rz, float) or isinstance(rz, int)
        if w is not None:
            assert isinstance(w, float) or isinstance(w, int)
        if pos is not None:
            assert isinstance(pos, Vec3)
        if rot is not None:
            assert isinstance(rot, Quat)
        if pose3 is not None:
            assert isinstance(pose3, Pose3)
        assert degrees is not None
        assert isinstance(degrees, bool)

    def _input_is_exclusive(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        rx: Optional[float] = None,
        ry: Optional[float] = None,
        rz: Optional[float] = None,
        w: Optional[float] = None,
        pos: Optional[Vec3] = None,
        rot: Optional[Quat] = None,
        pose3: Optional[Pose3] = None,
        degrees: bool = False,
    ) -> bool:
        """Check that only one type of input is provided."""
        coord_counter = 0
        angle_counter = 0
        quaternion_counter = 0
        if x is not None or y is not None or z is not None:
            coord_counter += 1
        if rx is not None or ry is not None or rz is not None or w is not None:
            angle_counter += 1
        if w is not None:
            quaternion_counter += 1
        if pos is not None:
            coord_counter += 1
        if rot is not None:
            angle_counter += 1
            quaternion_counter += 1
        if pose3 is not None:
            coord_counter += 1
            angle_counter += 1
        if coord_counter > 1 or angle_counter > 1:
            raise ValueError("Only one input type can be provided at a time.")
        if quaternion_counter > 0 and degrees is True:
            raise ValueError("Angles cannot be specified in degrees when providing a quaternion.")
        return True

    def _parse_inputs(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        rx: Optional[float] = None,
        ry: Optional[float] = None,
        rz: Optional[float] = None,
        w: Optional[float] = None,
        pos: Optional[Vec3] = None,
        rot: Optional[Quat] = None,
        pose3: Optional[Pose3] = None,
        degrees: bool = False,
    ) -> tuple[float, float, float, Quat]:
        """Parse inputs."""
        self._assert_datatypes(x=x, y=y, z=z, rx=rx, ry=ry, rz=rz, w=w, pos=pos, rot=rot, pose3=pose3, degrees=degrees)
        assert self._input_is_exclusive(
            x=x, y=y, z=z, rx=rx, ry=ry, rz=rz, w=w, pos=pos, rot=rot, pose3=pose3, degrees=degrees
        )
        if rx is not None or ry is not None or rz is not None or w is not None:
            rot = Quat(x=rx, y=ry, z=rz, w=w, degrees=degrees)
        if pos is not None:
            x = pos.x
            y = pos.y
            z = pos.z
        if pose3 is not None:
            x = pose3.x
            y = pose3.y
            z = pose3.z
            rot = Quat(quat=pose3.rot)
        return x, y, z, rot

    def update(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        rx: Optional[float] = None,
        ry: Optional[float] = None,
        rz: Optional[float] = None,
        w: Optional[float] = None,
        pos: Optional[Vec3] = None,
        rot: Optional[Quat] = None,
        pose3: Optional[Pose3] = None,
        degrees: bool = False,
    ) -> None:
        """Update object attributes."""
        x, y, z, rot = self._parse_inputs(
            x=x, y=y, z=z, rx=rx, ry=ry, rz=rz, w=w, pos=pos, rot=rot, pose3=pose3, degrees=degrees
        )
        if x is not None:
            self.x = x
        if y is not None:
            self.y = y
        if z is not None:
            self.z = z
        if rot is not None:
            self.rot = rot

    def inverse(self) -> Pose3:
        """Compute the inverse of the Pose3 (a_tform_b is inversed to b_tform_a).

        Returns:
            A Pose3 representing the inverse of the current pose.
        """
        rot_inverted = self.rot.inverse()
        pos_transformed = rot_inverted.transform_vec3(self.pos)
        return Pose3(-pos_transformed.x, -pos_transformed.y, -pos_transformed.z, rot_inverted)

    def __mul__(self, other: Pose3) -> Pose3:
        """Multiply the current pose with a Pose3 (a_tform_b * b_tform_c yields a_tform_c).

        Overrides the '*' operator.

        Args:
            other: The pose to multiply the current pose with.

        Returns:
            A Pose3 representing the multiplication of two poses.
        """
        pos_transformed = self.rot.transform_vec3(other.pos)
        return Pose3(pos=self.pos + pos_transformed, rot=self.rot * other.rot)

    def to_matrix(self) -> Pose3:
        """Returns the corresponding 4x4 matrix (generalized coordinates)."""
        mat = np.eye(4)
        mat[0:3, 0:3] = self.rot.to_matrix()
        mat[0:3, 3] = [self.x, self.y, self.z]
        return mat

    @staticmethod
    def from_matrix(mat: np.ndarray) -> Pose3:
        """Extract a Pose3 from a 4x4 matrix."""
        x, y, z = mat[0:3, 3]
        rot = Quat.from_matrix(mat[0:3, 0:3])
        return Pose3(x, y, z, rot)

    @staticmethod
    def interpolate_poses(pose_a: Pose3, pose_b: Pose3, fraction: float) -> Pose3:
        """Interpolate between two poses, yielding pose_a * (1 - fraction) + pose_b * fraction.

        Args:
            pose_a: First pose.
            pose_b: Other pose.
            fraction: The interpolation factor, should be in range [0, 1].

        Returns:
            The interpolated pose.
        """
        x = pose_a.x * (1.0 - fraction) + pose_b.x * fraction
        y = pose_a.y * (1.0 - fraction) + pose_b.y * fraction
        z = pose_a.z * (1.0 - fraction) + pose_b.z * fraction
        rot = Quat.slerp(pose_a.rot, pose_b.rot, fraction)
        return Pose3(x=x, y=y, z=z, rot=rot)

    @staticmethod
    def mean_pose(poses: list[Pose3]) -> Pose3:
        """Compute the mean of a list of poses."""
        mean_x = float(np.mean([p.x for p in poses]))
        mean_y = float(np.mean([p.y for p in poses]))
        mean_z = float(np.mean([p.z for p in poses]))
        mean_rot = Quat.mean_quat([p.rot for p in poses])
        return Pose3(x=mean_x, y=mean_y, z=mean_z, rot=mean_rot)
