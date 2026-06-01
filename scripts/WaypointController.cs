using Godot;
using System;
using System.Collections.Generic;

/// <summary>
/// WaypointController — pure computation helper that converts a waypoint
/// path + current drone state into a desired velocity vector, combining:
///
///   v_cmd = PD_position_follower(target_xy)
///         + altitude_PI(target_alt)
///         + k_obstacle * obstacle_repulsion_from_lidar
///         + k_drone    * repulsion_from_nearest_drone
///
/// No Node state is kept here; it's called from SwarmAgent each physics tick
/// when the agent is in waypoint mode.  The high-level Python PPO policy
/// never sees this layer — it only picks frontiers.
/// </summary>
public static class WaypointController
{
    public struct Gains
    {
        public float MaxSpeed;
        public float ArrivalRadius;
        public float PosKp;
        public float PosKd;
        public float AltKp;
        public float AltKi;
        public float AltKd;
        public float KObstacle;
        public float KDrone;
        public float TargetAltitude;

        public static Gains Default() => new Gains
        {
            MaxSpeed = 22.0f,
            ArrivalRadius = 40.0f,
            PosKp = 0.8f,
            PosKd = 0.4f,
            AltKp = 15.0f,
            AltKi = 0.5f,
            AltKd = 8.0f,
            KObstacle = 25.0f,
            KDrone = 15.0f,
            TargetAltitude = 120.0f,
        };
    }

    public class State
    {
        public List<Vector3> Path = new List<Vector3>();
        public int Index = 0;
        public float AltIntegral = 0.0f;
        public float LastAltErr = 0.0f;

        public bool HasPath => Path != null && Index < Path.Count;

        public Vector3 CurrentWaypoint =>
            HasPath ? Path[Index] : Vector3.Zero;

        public void SetPath(List<Vector3> path)
        {
            Path = path ?? new List<Vector3>();
            Index = 0;
            AltIntegral = 0f;
            LastAltErr = 0f;
        }
    }

    /// <summary>
    /// Compute desired velocity for this tick.  Advances the waypoint index
    /// when the drone is within ArrivalRadius of the current waypoint.
    /// </summary>
    public static Vector3 Compute(
        State state,
        Vector3 position,
        Vector3 velocity,
        Vector3 obstacleRepulsion,   // already summed from LiDAR (meters/second scale)
        Vector3 droneRepulsion,      // already summed from neighbors
        float dt,
        in Gains g)
    {
        if (!state.HasPath)
            return Vector3.Zero;

        // Advance waypoint if close enough
        while (state.HasPath)
        {
            Vector3 wp = state.Path[state.Index];
            Vector3 d = new Vector3(wp.X - position.X, 0f, wp.Z - position.Z);
            if (d.Length() <= g.ArrivalRadius && state.Index < state.Path.Count - 1)
            {
                state.Index++;
                continue;
            }
            break;
        }

        Vector3 target = state.Path[state.Index];

        // Horizontal PD follower
        Vector3 horizErr = new Vector3(target.X - position.X, 0f, target.Z - position.Z);
        Vector3 horizVel = new Vector3(velocity.X, 0f, velocity.Z);
        Vector3 horizCmd = g.PosKp * horizErr - g.PosKd * horizVel;

        // Altitude PI(D)
        float altTarget = (g.TargetAltitude > 0.1f) ? g.TargetAltitude : target.Y;
        float altErr = altTarget - position.Y;
        state.AltIntegral = Mathf.Clamp(state.AltIntegral + altErr * dt, -50.0f, 50.0f);
        float altDeriv = (dt > 1e-4f) ? (altErr - state.LastAltErr) / dt : 0f;
        state.LastAltErr = altErr;
        float vyCmd = g.AltKp * altErr * 0.1f      // gentle proportional contribution on velocity
                     + g.AltKi * state.AltIntegral * 0.01f
                     - g.AltKd * velocity.Y * 0.01f
                     - g.AltKd * altDeriv * 0.0f;   // D on error often unstable; keep 0

        Vector3 cmd = new Vector3(horizCmd.X, vyCmd, horizCmd.Z);
        cmd += g.KObstacle * obstacleRepulsion;
        cmd += g.KDrone * droneRepulsion;

        // Saturate
        Vector3 hz = new Vector3(cmd.X, 0f, cmd.Z);
        if (hz.Length() > g.MaxSpeed)
            hz = hz.Normalized() * g.MaxSpeed;
        float vy = Mathf.Clamp(cmd.Y, -0.5f * g.MaxSpeed, 0.5f * g.MaxSpeed);
        return new Vector3(hz.X, vy, hz.Z);
    }
}
