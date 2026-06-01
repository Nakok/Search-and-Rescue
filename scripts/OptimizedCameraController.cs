using Godot;
using System;

/// <summary>
/// Optimized Camera Controller - Lightweight and performant
/// Minimal processing overhead with smooth following
/// </summary>
public partial class OptimizedCameraController : Node3D
{
    public enum CameraMode { Chase = 0, Top = 1, Side = 2, Free = 3 }

    [ExportGroup("Chase Settings")]
    [Export] public Vector3 ChaseOffset = new Vector3(0, 5, -12);
    [Export] public float ChaseFov = 70f;
    [Export] public float SmoothSpeed = 5f;
    [Export] public float LookAhead = 2f;

    [ExportGroup("Top View")]
    [Export] public float TopHeight = 50f;
    [Export] public float TopFov = 60f;

    [ExportGroup("Side View")]
    [Export] public float SideDistance = 25f;
    [Export] public float SideHeight = 10f;

    [ExportGroup("Free Camera")]
    [Export] public float FreeMoveSpeed = 20f;
    [Export] public float FreeLookSensitivity = 0.3f;

    [Export] public CameraMode ActiveMode = CameraMode.Chase;

    private Node3D _target;
    private Camera3D _camera;
    private Vector3 _smoothedPosition;
    private Vector2 _freeLookRotation;
    private bool _freeCameraActive = false;

    public override void _Ready()
    {
        // Find target (quadrotor)
        _target = GetParent<Node3D>();
        if (_target == null || !_target.Name.ToString().Contains("Quadrotor"))
        {
            _target = GetTree().Root.FindChild("Quadrotor", true, false) as Node3D;
        }

        if (_target == null)
        {
            GD.PrintErr("OptimizedCameraController: No target found");
            SetProcess(false);
            return;
        }

        // Create single camera
        _camera = new Camera3D();
        _camera.Name = "MainCamera";
        _camera.Fov = ChaseFov;
        _camera.Near = 0.5f;
        _camera.Far = 500f;
        AddChild(_camera);
        _camera.MakeCurrent();

        _smoothedPosition = _target.GlobalPosition + ChaseOffset;

        GD.Print("✓ Optimized Camera Controller ready");
        GD.Print("  Press 1-4 to switch cameras (Chase/Top/Side/Free)");
    }

    public override void _Process(double delta)
    {
        if (_target == null || _camera == null) return;

        float dt = (float)delta;

        switch (ActiveMode)
        {
            case CameraMode.Chase:
                UpdateChase(dt);
                break;
            case CameraMode.Top:
                UpdateTop(dt);
                break;
            case CameraMode.Side:
                UpdateSide(dt);
                break;
            case CameraMode.Free:
                UpdateFree(dt);
                break;
        }
    }

    public override void _Input(InputEvent @event)
    {
        if (@event is InputEventKey keyEvent && keyEvent.Pressed)
        {
            switch (keyEvent.Keycode)
            {
                case Key.Key1:
                    SwitchMode(CameraMode.Chase);
                    break;
                case Key.Key2:
                    SwitchMode(CameraMode.Top);
                    break;
                case Key.Key3:
                    SwitchMode(CameraMode.Side);
                    break;
                case Key.Key4:
                    SwitchMode(CameraMode.Free);
                    break;
            }
        }
        
        // Free camera mouse look
        if (ActiveMode == CameraMode.Free && @event is InputEventMouseMotion mouseMotion && _freeCameraActive)
        {
            _freeLookRotation.X -= mouseMotion.Relative.Y * FreeLookSensitivity * 0.01f;
            _freeLookRotation.Y -= mouseMotion.Relative.X * FreeLookSensitivity * 0.01f;
            _freeLookRotation.X = Mathf.Clamp(_freeLookRotation.X, -Mathf.Pi * 0.4f, Mathf.Pi * 0.4f);
        }

        // Toggle free camera mouse capture
        if (@event is InputEventMouseButton mouseButton && mouseButton.ButtonIndex == MouseButton.Right)
        {
            _freeCameraActive = mouseButton.Pressed;
            Input.MouseMode = _freeCameraActive ? Input.MouseModeEnum.Captured : Input.MouseModeEnum.Visible;
        }
    }

    private void UpdateChase(float dt)
    {
        Vector3 targetPos = _target.GlobalPosition;
        
        // Get velocity for look-ahead (if kinematic quadrotor)
        Vector3 velocity = Vector3.Zero;
        if (_target is KinematicQuadrotor kq)
        {
            velocity = kq.GetVelocity();
        }
        else if (_target is CharacterBody3D cb)
        {
            velocity = cb.Velocity;
        }

        // Camera position: offset from target, rotated by target yaw
        float yaw = _target.Rotation.Y;
        Vector3 rotatedOffset = new Vector3(
            ChaseOffset.X * Mathf.Cos(yaw) - ChaseOffset.Z * Mathf.Sin(yaw),
            ChaseOffset.Y,
            ChaseOffset.X * Mathf.Sin(yaw) + ChaseOffset.Z * Mathf.Cos(yaw)
        );
        
        Vector3 desiredPos = targetPos + rotatedOffset;
        
        // Smooth position
        _smoothedPosition = _smoothedPosition.Lerp(desiredPos, SmoothSpeed * dt);
        _camera.GlobalPosition = _smoothedPosition;
        
        // Look at target with velocity look-ahead
        Vector3 lookTarget = targetPos + velocity.Normalized() * LookAhead * Mathf.Min(velocity.Length() * 0.1f, 1f);
        _camera.LookAt(lookTarget);
    }

    private void UpdateTop(float dt)
    {
        Vector3 targetPos = _target.GlobalPosition;
        Vector3 desiredPos = new Vector3(targetPos.X, targetPos.Y + TopHeight, targetPos.Z);
        
        _smoothedPosition = _smoothedPosition.Lerp(desiredPos, SmoothSpeed * dt);
        _camera.GlobalPosition = _smoothedPosition;
        _camera.LookAt(targetPos);
        
        // Top-down view
        _camera.Fov = TopFov;
    }

    private void UpdateSide(float dt)
    {
        Vector3 targetPos = _target.GlobalPosition;
        Vector3 desiredPos = targetPos + new Vector3(SideDistance, SideHeight, 0);
        
        _smoothedPosition = _smoothedPosition.Lerp(desiredPos, SmoothSpeed * 0.5f * dt);
        _camera.GlobalPosition = _smoothedPosition;
        _camera.LookAt(targetPos);
        _camera.Fov = ChaseFov;
    }

    private void UpdateFree(float dt)
    {
        // Apply rotation
        _camera.Rotation = new Vector3(_freeLookRotation.X, _freeLookRotation.Y, 0);

        // WASD movement
        Vector3 moveDir = Vector3.Zero;
        if (Input.IsKeyPressed(Key.W)) moveDir -= _camera.GlobalTransform.Basis.Z;
        if (Input.IsKeyPressed(Key.S)) moveDir += _camera.GlobalTransform.Basis.Z;
        if (Input.IsKeyPressed(Key.A)) moveDir -= _camera.GlobalTransform.Basis.X;
        if (Input.IsKeyPressed(Key.D)) moveDir += _camera.GlobalTransform.Basis.X;
        if (Input.IsKeyPressed(Key.E)) moveDir += Vector3.Up;
        if (Input.IsKeyPressed(Key.Q)) moveDir -= Vector3.Up;

        float speed = FreeMoveSpeed;
        if (Input.IsKeyPressed(Key.Shift)) speed *= 2f;

        if (moveDir.Length() > 0)
        {
            _camera.GlobalPosition += moveDir.Normalized() * speed * dt;
        }
    }

    public void SwitchMode(CameraMode mode)
    {
        ActiveMode = mode;
        _camera.Fov = mode == CameraMode.Top ? TopFov : ChaseFov;
        
        // Reset free camera rotation when switching
        if (mode == CameraMode.Free)
        {
            _freeLookRotation = new Vector2(-0.3f, 0);
            _camera.GlobalPosition = _target.GlobalPosition + new Vector3(0, 10, -15);
        }
        else if (mode != CameraMode.Free && _freeCameraActive)
        {
            _freeCameraActive = false;
            Input.MouseMode = Input.MouseModeEnum.Visible;
        }

        GD.Print($"Camera: {mode}");
    }

    public Camera3D GetCamera() => _camera;
}
