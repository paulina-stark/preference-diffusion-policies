"""3D vector class."""

from __future__ import annotations

import math

import numpy as np


class Vec3:
    """Dataclass holding a 3D vector."""

    x: float
    y: float
    z: float

    def __init__(self, x: float = 0, y: float = 0, z: float = 0) -> None:
        """Initialize Vec3 object."""
        self.x = x
        self.y = y
        self.z = z

    def __str__(self) -> str:
        """Return a string representation of the vector."""
        return f"Vec3{{x: {self.x}, y: {self.y}, z: {self.z}}}"

    def __repr__(self) -> str:
        """Return a string representation of the object."""
        return f"Vec3(x={self.x}, y={self.y}, z={self.z})"

    def __neg__(self) -> Vec3:
        """Return the negative of the vector. Overwrites the '-' operator."""
        return Vec3(-self.x, -self.y, -self.z)

    def __mul__(self, factor: float) -> Vec3:
        """Multiply the vector with a number. Overrides the '*' operator."""
        return Vec3(self.x * factor, self.y * factor, self.z * factor)

    def __rmul__(self, factor: float) -> Vec3:
        """Multiply the vector with a number. Overrides the '*' operator."""
        return self * factor

    def __truediv__(self, divisor: float) -> Vec3:
        """Divide the vector by a number. Overrides the '/' operator."""
        return Vec3(self.x / divisor, self.y / divisor, self.z / divisor)

    def __add__(self, other: Vec3) -> Vec3:
        """Add another Vec3 to the vector. Overrides the '+' operator."""
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        """Subtract another Vec3 from the vector. Overrides the '-' operator."""
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __setitem__(self, index: int, value: float):
        """Set the value of the vector at the given index (0=x, 1=y, 2=z). Overrides the '[]' operator."""
        if index == 0:
            self.x = value
        elif index == 1:
            self.y = value
        elif index == 2:
            self.z = value
        else:
            raise IndexError(f"Vec3: invalid index {index}")

    def __getitem__(self, index: int) -> float:
        """Get the value of the vector at the given index (0=x, 1=y, 2=z). Overrides the '[]' operator."""
        if index == 0:
            return self.x
        elif index == 1:
            return self.y
        elif index == 2:
            return self.z
        else:
            raise IndexError(f"Vec3: invalid index {index}")

    def __eq__(self, other: object) -> bool:
        """Check if two 3D vectors are equal. Overwrites the '==' operator.

        Args:
            other: The other Vec3 to compare with.

        Returns:
            Whether the two vectors are equal.
        """
        if not isinstance(other, Vec3):
            raise ValueError(f"Can not compare Vec3 and {type(other)}!")
        return self.x == other.x and self.y == other.y and self.z == other.z

    def __hash__(self) -> int:
        """Compute hash for Vec3. Overwrites the 'hash()' function.

        Returns:
            The hash of the vector.
        """
        return hash((self.x, self.y, self.z))

    def length(self) -> float:
        """Return the length of the vector."""
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def dot(self, other: Vec3) -> float:
        """Return the dot product of the vector with another Vec3."""
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3) -> Vec3:
        """Return the cross product of the vector with another Vec3."""
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def normalized(self) -> Vec3:
        """Return the normalized vector."""
        return self / self.length()

    def to_array(self) -> np.ndarray:
        """Return the vector as a numpy array [x, y, z]."""
        return np.array([self.x, self.y, self.z])
