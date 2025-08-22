"""Quaternion class."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from .vec3 import Vec3


class Quat:
    """Dataclass holding a quaternion."""

    # Used to work around floating-point inaccuracies.
    EPSILON_FOR_FLOAT_INACCURACY = 0.00001

    x: float
    y: float
    z: float
    w: float

    def __init__(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        w: float | None = None,
        euler: Vec3 | None = None,
        quat: Quat | None = None,
        degrees: bool = False,
    ) -> None:
        """Initialize the quaternion."""
        if x is not None:
            assert isinstance(x, float) or isinstance(x, int)
        if y is not None:
            assert isinstance(y, float) or isinstance(y, int)
        if z is not None:
            assert isinstance(z, float) or isinstance(z, int)
        if w is not None:
            assert isinstance(w, float) or isinstance(w, int)
        if euler is not None:
            assert isinstance(euler, Vec3)
        if quat is not None:
            assert isinstance(quat, Quat)
        assert isinstance(degrees, bool)
        w, x, y, z = self._parse_inputs(
            x=x,
            y=y,
            z=z,
            w=w,
            euler=euler,
            quat=quat,
            degrees=degrees,
        )
        self.w = w
        self.x = x
        self.y = y
        self.z = z

    def __str__(self) -> str:
        """Return a string representation of the quaternion."""
        return f"Quat{{w: {self.w}, x: {self.x}, y: {self.y}, z: {self.z}}}"

    def __repr__(self) -> str:
        """Return a string representation of the object."""
        return f"Quat(w={self.w}, x={self.x}, y={self.y}, z={self.z})"

    def __eq__(self, other: Quat) -> bool:
        """Check if two quaternions are equal. Overwrites the '==' operator."""

        def approx_equal(a: float, b: float, max_error: float = Quat.EPSILON_FOR_FLOAT_INACCURACY):
            return abs(a - b) < max_error

        if other is None:
            return False
        if not isinstance(other, Quat):
            return False

        # Negative and positive versions of a quaternion represent the same rotation.
        equal = (
            approx_equal(self.w, other.w)
            and approx_equal(self.x, other.x)
            and approx_equal(self.y, other.y)
            and approx_equal(self.z, other.z)
        ) or (
            approx_equal(self.w, -other.w)
            and approx_equal(self.x, -other.x)
            and approx_equal(self.y, -other.y)
            and approx_equal(self.z, -other.z)
        )
        return equal

    def __hash__(self) -> int:
        """Compute hash for quaternions. Overwrites the 'hash()' function."""
        return hash((self.w, self.x, self.y, self.z))

    def _is_valid_quaternion(
        self,
        x: float,
        y: float,
        z: float,
        w: float,
    ) -> bool:
        """Check if the input is a valid quaternion.

        Valid quaternions are unit quaternions, they have norm 1. So, if the quaternion is described as
        a + bi + cj + dk, the norm is sqrt(a^2 + b^2 + c^2 + d^2) and must be equal to 1 for the quaternion to be
        a valid unit quaternion. Of course, the function must account for floating point inaccuracies.
        """
        return abs(x**2 + y**2 + z**2 + w**2 - 1) < Quat.EPSILON_FOR_FLOAT_INACCURACY

    def _input_is_exclusive(
        self,
        rx: float | None = None,
        ry: float | None = None,
        rz: float | None = None,
        w: float | None = None,
        euler: Vec3 | None = None,
        quat: Quat | None = None,
        degrees: bool = False,
    ) -> bool:
        """Check that only one type of input is provided."""
        angle_counter = 0
        quaternion_counter = 0
        if rx is not None or ry is not None or rz is not None or w is not None:
            angle_counter += 1
        if w is not None:
            quaternion_counter += 1
        if euler is not None:
            angle_counter += 1
        if quat is not None:
            angle_counter += 1
            quaternion_counter += 1
        if angle_counter > 1:
            raise ValueError("Only one input type can be provided at a time.")
        if quaternion_counter > 0 and degrees is True:
            raise ValueError("Angles cannot be specified in degrees when providing a quaternion.")
        return True

    def _parse_inputs(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        w: float | None = None,
        euler: Vec3 | None = None,
        quat: Quat | None = None,
        degrees: bool = False,
    ) -> tuple[float, float, float, float]:
        """Parse inputs."""
        assert self._input_is_exclusive(
            rx=x,
            ry=y,
            rz=z,
            w=w,
            euler=euler,
            quat=quat,
            degrees=degrees,
        )
        x = 0.0 if x is None else x
        y = 0.0 if y is None else y
        z = 0.0 if z is None else z
        if euler is not None:
            x = euler.x
            y = euler.y
            z = euler.z
        if w is None:
            x, y, z, w = R.from_euler("xyz", [x, y, z], degrees=degrees).as_quat(canonical=True)
            assert x is not None
            assert y is not None
            assert z is not None
            assert w is not None
        if quat is not None:
            x = quat.x
            y = quat.y
            z = quat.z
            w = quat.w
        assert self._is_valid_quaternion(x=x, y=y, z=z, w=w)
        return w, x, y, z

    def to_euler(self, degrees: bool = False) -> Vec3:
        """Get euler angles from this quaternion."""
        euler = R.from_quat([self.x, self.y, self.z, self.w]).as_euler("xyz", degrees=degrees)
        return Vec3(x=euler[0], y=euler[1], z=euler[2])

    @staticmethod
    def interpolate_quats(quat_a: Quat, quat_b: Quat, factor: float) -> Quat:
        """Interpolate two quaternions."""
        return Quat.slerp(quaternion_a=quat_a, quaternion_b=quat_b, fraction=factor)

    @staticmethod
    def mean_quat(quats: list[Quat]) -> Quat:
        """Compute the mean of a list of quaternions."""
        quat_coordinates = [[q.x, q.y, q.z, q.w] for q in quats]
        rx, ry, rz, w = R.from_quat(quat_coordinates).mean().as_quat(canonical=True)
        return Quat(x=rx, y=ry, z=rz, w=w)

    def inverse(self) -> Quat:
        """Compute the quateernion's inverse."""
        return Quat(self.w, -self.x, -self.y, -self.z)

    def transform_point(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Compute the rotation of a 3D point by the quaternion."""
        rotation = R.from_quat([self.x, self.y, self.z, self.w], scalar_first=False)
        point = [x, y, z]
        rotated_point = rotation.apply(point)
        return (rotated_point[0], rotated_point[1], rotated_point[2])

    def transform_vec3(self, vec3: Vec3) -> Vec3:
        """Compute the rotation of a 3D point by the quaternion."""
        x, y, z = self.transform_point(vec3.x, vec3.y, vec3.z)
        return Vec3(x=x, y=y, z=z)

    def to_matrix(self) -> np.ndarray:
        """Return the 3x3 numpy rotation matrix from the quaternion."""
        return R.from_quat([self.x, self.y, self.z, self.w]).as_matrix()

    @staticmethod
    def from_matrix(rot_matrix: np.ndarray) -> Quat:
        """Create a quaternion from a rotation matrix."""
        return R.from_matrix(rot_matrix).as_quat()

    @staticmethod
    def multiply(quaternion_a: Quat, quaternion_b: Quat) -> Quat:
        """Computes the multiplication of two quaternions."""
        r_a = R.from_quat([quaternion_a.x, quaternion_a.y, quaternion_a.z, quaternion_a.w])
        r_b = R.from_quat([quaternion_b.x, quaternion_b.y, quaternion_b.z, quaternion_b.w])
        rotated = (r_a * r_b).as_quat()
        return Quat(x=rotated[0], y=rotated[1], z=rotated[2], w=rotated[3])

    def __mul__(self, other: Quat | Vec3) -> Quat:
        """Multiply two quaternions or transform a 3D vector using a quaternion. Overwrites the '*' operator."""
        assert isinstance(other, Quat) or isinstance(
            other, Vec3
        ), "Can only multiply quaternions or transform a 3D vector using a quaternion!"
        if isinstance(other, Vec3):
            return self.transform_vec3(other)
        if isinstance(other, Quat):
            return Quat.multiply(self, other)
        raise TypeError("Can't multiply types %s and %s." % (type(self), type(other)))

    def normalize(self) -> None:
        """Normalize the quaternion in-place."""
        quat = np.array([self.w, self.x, self.y, self.z])
        length = np.sqrt(np.dot(quat.transpose(), quat))
        if length < Quat.EPSILON_FOR_FLOAT_INACCURACY:
            raise ValueError("Invalid quaternion with too small of a length!")
        else:
            quat /= length
        self.w = quat[0]
        self.x = quat[1]
        self.y = quat[2]
        self.z = quat[3]

    @staticmethod
    def slerp(quaternion_a: Quat, quaternion_b: Quat, fraction: float) -> Quat:
        """Spherical linear interpolation between two quaternions."""
        q = np.array(
            [
                [quaternion_a.x, quaternion_a.y, quaternion_a.z, quaternion_a.w],
                [quaternion_b.x, quaternion_b.y, quaternion_b.z, quaternion_b.w],
            ]
        )
        slerp = Slerp([0, 1], R.from_quat(q))
        interp_rot = slerp([fraction]).as_quat()[0]
        return Quat(x=interp_rot[0], y=interp_rot[1], z=interp_rot[2], w=interp_rot[3])

    @staticmethod
    def rotation_vector_to_quaternion(rot_vector: Vec3) -> Quat:
        """Convert a rotation vector to a quaternion."""
        quaternion = R.from_rotvec([rot_vector.x, rot_vector.y, rot_vector.z]).as_quat(canonical=True)
        rot = quaternion.flatten()
        return Quat(x=rot[0], y=rot[1], z=rot[2], w=rot[3])

    @staticmethod
    def quaternion_to_rotation_vector(quat: Quat) -> Vec3:
        """Convert a quaternion to a rotation vector."""
        rot_vec = R.from_quat([quat.x, quat.y, quat.z, quat.w]).as_rotvec()
        return Vec3(x=rot_vec[0], y=rot_vec[1], z=rot_vec[2])

    @staticmethod
    def look_and_up_to_quat(look: Vec3, up: Vec3) -> Quat:
        """Convert a look and up vector to a quaternion."""
        if not look.length() > Quat.EPSILON_FOR_FLOAT_INACCURACY:
            raise ValueError("Look vector must not be of zero length")
        if not up.length() > Quat.EPSILON_FOR_FLOAT_INACCURACY:
            raise ValueError("Up vector must not be of zero length")
        if not look.dot(up) < Quat.EPSILON_FOR_FLOAT_INACCURACY:
            raise ValueError("Look and up vectors are not orthogonal")

        a = look.normalized()
        b = up.cross(look).normalized()
        c = up.normalized()

        lst1 = [np.array(l) for l in np.identity(3).astype(int).tolist()]
        lst2 = [np.array([a.x, a.y, a.z]), np.array([b.x, b.y, b.z]), np.array([c.x, c.y, c.z])]

        matchlist = range(len(lst1))
        M = np.zeros((3, 3)).astype(int)
        for i, coord1 in enumerate(lst1):
            x = np.array(np.outer(coord1, lst2[matchlist[i]]))
            M = M + x

        N11 = float(M[0][0] + M[1][1] + M[2][2])
        N22 = float(M[0][0] - M[1][1] - M[2][2])
        N33 = float(-M[0][0] + M[1][1] - M[2][2])
        N44 = float(-M[0][0] - M[1][1] + M[2][2])
        N12 = float(M[1][2] - M[2][1])
        N13 = float(M[2][0] - M[0][2])
        N14 = float(M[0][1] - M[1][0])
        N21 = float(N12)
        N23 = float(M[0][1] + M[1][0])
        N24 = float(M[2][0] + M[0][2])
        N31 = float(N13)
        N32 = float(N23)
        N34 = float(M[1][2] + M[2][1])
        N41 = float(N14)
        N42 = float(N24)
        N43 = float(N34)

        N = np.array([[N11, N12, N13, N14], [N21, N22, N23, N24], [N31, N32, N33, N34], [N41, N42, N43, N44]])

        values, vectors = np.linalg.eig(N)
        w = list(values)
        mw = max(w)
        quat = vectors[:, w.index(mw)]
        quat = np.array(quat).reshape(-1).tolist()
        return Quat(w=quat[0].real, x=quat[1].real, y=quat[2].real, z=quat[3].real)

    def to_array(self, scalar_last: bool = True) -> np.ndarray:
        """Return the quaternion as a numpy array [x, y, z, w] (scalar_last=True, default) or [w, x, y, z] (scalar_last=False).

        Args:
            scalar_last: if True, return the quaternion in the format: [x, y, z, w], else [w, x, y, z].
        """
        if scalar_last:
            return np.array([self.x, self.y, self.z, self.w])
        return np.array([self.w, self.x, self.y, self.z])
