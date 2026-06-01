using Godot;
using System;

/// <summary>
/// Coordinate Frame Definitions and World Bounds Constants
/// Unified coordinate system throughout the simulation
/// </summary>
public static class CoordinateFrameDefs
{
    // Scale: 1 unit = 1 meter
    public const float WorldScale = 1.0f;
    public const float Gravity = 9.8f;

    // World bounds (30km × 30km horizontal map, 500m vertical envelope)
    public static readonly Vector2 WorldBoundsX = new Vector2(-15000f, 15000f);
    public static readonly Vector2 WorldBoundsZ = new Vector2(-15000f, 15000f);
    public static readonly Vector2 WorldBoundsY = new Vector2(0f, 500f);

    public const float WorldSizeX = 30000f;
    public const float WorldSizeZ = 30000f;
    public const float WorldSizeY = 500f;

    // Ground level
    public const float GroundLevelY = 0f;
    public const float MaxTerrainHeight = 3f;

    // Drone parameters
    public const float DroneMass = 1.5f;
    public const float DroneMaxThrust = 30f;
    public const float DroneMaxTorque = 8f;
    public const float DroneSpawnAltitude = 3f;
    public static readonly Vector3 DroneSpawnPosition = new Vector3(0, DroneSpawnAltitude, 0);

    /// <summary>
    /// Clamps position to world bounds
    /// </summary>
    public static Vector3 ClampToWorldBounds(Vector3 pos)
    {
        return new Vector3(
            Mathf.Clamp(pos.X, WorldBoundsX.X, WorldBoundsX.Y),
            Mathf.Clamp(pos.Y, WorldBoundsY.X, WorldBoundsY.Y),
            Mathf.Clamp(pos.Z, WorldBoundsZ.X, WorldBoundsZ.Y)
        );
    }

    /// <summary>
    /// Checks if position is within world bounds
    /// </summary>
    public static bool IsWithinWorldBounds(Vector3 pos)
    {
        return pos.X >= WorldBoundsX.X && pos.X <= WorldBoundsX.Y &&
               pos.Y >= WorldBoundsY.X && pos.Y <= WorldBoundsY.Y &&
               pos.Z >= WorldBoundsZ.X && pos.Z <= WorldBoundsZ.Y;
    }

    /// <summary>
    /// Distance to nearest horizontal boundary
    /// </summary>
    public static float DistanceToHorizontalBoundary(Vector3 pos)
    {
        float distX = Mathf.Min(Mathf.Abs(pos.X - WorldBoundsX.X), Mathf.Abs(pos.X - WorldBoundsX.Y));
        float distZ = Mathf.Min(Mathf.Abs(pos.Z - WorldBoundsZ.X), Mathf.Abs(pos.Z - WorldBoundsZ.Y));
        return Mathf.Min(distX, distZ);
    }

    /// <summary>
    /// Distance to nearest vertical boundary
    /// </summary>
    public static float DistanceToVerticalBoundary(Vector3 pos)
    {
        float distGround = pos.Y - WorldBoundsY.X;
        float distCeiling = WorldBoundsY.Y - pos.Y;
        return Mathf.Min(distGround, distCeiling);
    }

    /// <summary>
    /// Distance to nearest any boundary
    /// </summary>
    public static float DistanceToBoundary(Vector3 pos)
    {
        return Mathf.Min(DistanceToHorizontalBoundary(pos), DistanceToVerticalBoundary(pos));
    }

    /// <summary>
    /// Transform world position to body frame
    /// </summary>
    public static Vector3 WorldToBodyPosition(Vector3 worldPos, Vector3 dronePos, Basis droneBasis)
    {
        Vector3 relativePos = worldPos - dronePos;
        return droneBasis.Inverse() * relativePos;
    }

    /// <summary>
    /// Transform body position to world frame
    /// </summary>
    public static Vector3 BodyToWorldPosition(Vector3 bodyPos, Vector3 dronePos, Basis droneBasis)
    {
        return dronePos + (droneBasis * bodyPos);
    }

    /// <summary>
    /// Transform world direction to body frame
    /// </summary>
    public static Vector3 WorldToBodyDirection(Vector3 worldDir, Basis droneBasis)
    {
        return droneBasis.Inverse() * worldDir;
    }

    /// <summary>
    /// Transform body direction to world frame
    /// </summary>
    public static Vector3 BodyToWorldDirection(Vector3 bodyDir, Basis droneBasis)
    {
        return droneBasis * bodyDir;
    }

    /// <summary>
    /// Extract Euler angles from basis (roll, pitch, yaw)
    /// </summary>
    public static Vector3 BasisToEulerZYX(Basis basis)
    {
        return basis.GetEuler(EulerOrder.Zyx);
    }
}
