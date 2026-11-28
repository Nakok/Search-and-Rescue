using Godot;
using System;

/// <summary>
/// Paper 2's kinematic quadrotor (PPO_3_LTE/scripts/KinematicQuadrotor.cs: position, velocity and yaw, no attitude dynamics), with its limits set
/// to an X500-class airframe on PX4 v1.14's multicopter defaults instead of paper 2's 20 m/s, 50 m/s^2 and 20 m/s vertical:
///   horizontal: speed 15 m/s (paper 2's survey speed), acceleration MPC_ACC_HOR = 3 m/s^2;
///   vertical:   climb MPC_Z_VEL_MAX_UP = 3 m/s, descent MPC_Z_VEL_MAX_DN = 1.5 m/s, vertical acceleration 3 m/s^2;
///   yaw rate 90 deg/s (paper 2).
/// The commanded velocity is paper 2's critically-damped approach, v = min(|e| * Kp, v_max) along the position error e, with Kp = 0.7 1/s, the
/// position gain of the Python environment's controller (env/analytical_env.py _update_pid) so the trained surrogate and this airframe agree.
/// Godot axes: Y is up; the environment's (x, y, z) is Godot's (X, Z, Y).
/// </summary>
public partial class Quadrotor : CharacterBody3D
{
    public float MaxSpeed = 15f;
    public float AccelH = 3f;
    public float ClimbRate = 3f;
    public float DescentRate = 1.5f;
    public float AccelV = 3f;
    public float Kp = 0.7f;
    public float YawRateDeg = 90f;

    public Vector3 Target;          // environment frame (x, y, z)
    public bool Parked;             // on the pad: frozen, no physics
    public float Yaw;               // radians, environment convention (atan2(vy, vx))
    private Vector3 _vel = Vector3.Zero;   // environment frame

    public Vector3 EnvPosition
    {
        get => new Vector3(Position.X, Position.Z, Position.Y);
        set => Position = new Vector3(value.X, value.Z, value.Y);
    }

    public Vector3 EnvVelocity => _vel;

    public void Teleport(Vector3 envPos)
    {
        EnvPosition = envPos;
        Target = envPos;
        _vel = Vector3.Zero;
    }

    public override void _PhysicsProcess(double delta)
    {
        if (Parked)
        {
            _vel = Vector3.Zero;
            return;
        }
        float dt = (float)delta;
        Vector3 p = EnvPosition;
        Vector3 e = Target - p;

        // horizontal: critically damped approach, speed-capped, acceleration-limited
        Vector2 eh = new Vector2(e.X, e.Y);
        Vector2 vh = new Vector2(_vel.X, _vel.Y);
        float dist = eh.Length();
        Vector2 vhCmd = dist > 1e-3f ? eh / dist * Mathf.Min(dist * Kp, MaxSpeed) : Vector2.Zero;
        Vector2 dv = vhCmd - vh;
        float maxDv = AccelH * dt;
        vh = dv.Length() > maxDv ? vh + dv.Normalized() * maxDv : vhCmd;

        // vertical: same law, PX4's climb and descent limits
        float vzCmd = Mathf.Clamp(e.Z * Kp, -DescentRate, ClimbRate);
        float dvz = vzCmd - _vel.Z;
        float maxDvz = AccelV * dt;
        float vz = Mathf.Abs(dvz) > maxDvz ? _vel.Z + Mathf.Sign(dvz) * maxDvz : vzCmd;

        _vel = new Vector3(vh.X, vh.Y, vz);
        Velocity = new Vector3(_vel.X, _vel.Z, _vel.Y);
        MoveAndSlide();
        Vector3 q = EnvPosition;
        q.X = Mathf.Clamp(q.X, 0f, 5000f);
        q.Y = Mathf.Clamp(q.Y, 0f, 5000f);
        q.Z = Mathf.Max(q.Z, 0f);
        EnvPosition = q;

        if (vh.Length() > 0.5f)
        {
            float want = Mathf.Atan2(vh.Y, vh.X);
            float d = Mathf.Wrap(want - Yaw, -Mathf.Pi, Mathf.Pi);
            float maxYaw = Mathf.DegToRad(YawRateDeg) * dt;
            Yaw = Mathf.Wrap(Yaw + Mathf.Clamp(d, -maxYaw, maxYaw), -Mathf.Pi, Mathf.Pi);
        }
    }
}
