using Godot;
using System;

/// <summary>
/// High-performance Kinematic Quadrotor - CharacterBody3D based
/// Uses critically damped interpolation for smooth motion without physics overhead
/// State: Position, Velocity, Yaw only - no attitude dynamics
/// </summary>
public partial class KinematicQuadrotor : CharacterBody3D
{
    // === MOVEMENT PARAMETERS ===
    [ExportGroup("Movement")]
    [Export] public float MaxSpeed = 20f;           // m/s max horizontal speed
    [Export] public float MaxVerticalSpeed = 20f;    // m/s max vertical speed
    // Physics realism (2026-04-22): 200 m/s² was 20g (unphysical teleport). Real quadrotors: 3-5 m/s² cruise,
    // up to ~50 m/s² (5g) peak for racing/agile drones. 50 m/s² allows 0-20 m/s in 0.4s which matches
    // DJI/autonomous survey drones. Symmetric accel/decel keeps policy smooth.
    [Export] public float Acceleration = 50f;        // m/s² (5g peak — realistic agile quadrotor limit)
    [Export] public float Deceleration = 50f;        // m/s² (matches acceleration for symmetric control)
    [Export] public float PositionSmoothing = 8f;   // Critically damped response rate
    [Export] public float YawSpeed = 90f;           // degrees/second (realistic agile drone; was 200°/s=0.55 rev/s unphysical)
    [Export] public float HoverHeight = 10f;        // Default hover altitude

    [ExportGroup("Spawn Settings")]
    [Export] public Vector3 SpawnPosition = new Vector3(0, 3, 0);
    [Export] public Color DroneColor = new Color(0.15f, 0.15f, 0.18f);

    [ExportGroup("Power")]
    [Export] public float BatteryLevel = 1.0f;       // normalized [0..1]
    [Export] public float BatteryDrainRate = 0.00005f; // drain rate (per second)

    [ExportGroup("Stuck Recovery")]
    [Export] public float StuckDetectionTime = 2.0f;        // Seconds before considering stuck
    [Export] public float StuckDistanceThreshold = 0.5f;    // Meters - if moved less than this, consider stuck
    [Export] public float RecoveryBackupDistance = 3.0f;    // Meters to back up when stuck
    [Export] public float RecoveryClimbHeight = 5.0f;       // Meters to climb when stuck

    // === STATE ===
    private Vector3 _targetPosition;
    private Vector3 _desiredVelocity;
    private Vector3 _currentVelocity;
    private float _currentYaw;
    private float _targetYaw;
    private bool _useVelocityControl = false;

    // === STUCK DETECTION & RECOVERY ===
    private enum RecoveryState
    {
        Normal,
        BackingUp,
        Climbing,
        Circling
    }
    
    private RecoveryState _recoveryState = RecoveryState.Normal;
    private Vector3 _lastStuckCheckPosition;
    private float _stuckTimer = 0f;
    private Vector3 _recoveryStartPosition;
    private Vector3 _recoveryTargetPosition;
    private float _recoveryTimer = 0f;
    private int _recoveryAttempts = 0;

    // === VISUAL (Simplified) ===
    private Node3D _visualRoot;
    private MeshInstance3D _bodyMesh;
    private MeshInstance3D[] _propellers = new MeshInstance3D[4];
    private float _propellerRotation = 0f;

    // Events for external systems
    [Signal] public delegate void PositionReachedEventHandler(Vector3 position);

    // Public getter for battery (LeaderElection expects this method on the drone)
    public float GetBatteryLevel()
    {
        return BatteryLevel;
    }

    public override void _Ready()
    {
        // Add collision shape - use capsule for smooth obstacle interaction
        var collisionShape = GetNodeOrNull<CollisionShape3D>("CollisionShape3D");
        if (collisionShape == null)
        {
            collisionShape = new CollisionShape3D();
            collisionShape.Name = "CollisionShape3D";
            var capsule = new CapsuleShape3D();
            capsule.Radius = 0.25f;
            capsule.Height = 0.5f;
            collisionShape.Shape = capsule;
            collisionShape.RotationDegrees = new Vector3(90, 0, 0); // Horizontal capsule
            AddChild(collisionShape);
        }

        // Initialize state
        MaxSpeed = Mathf.Min(MaxSpeed, 20f);
        MaxVerticalSpeed = Mathf.Min(MaxVerticalSpeed, 20f);
        _targetPosition = GlobalPosition;
        _currentVelocity = Vector3.Zero;
        _currentYaw = RotationDegrees.Y;
        _targetYaw = _currentYaw;
        _lastStuckCheckPosition = GlobalPosition;

        // Create simplified visuals
        CreateSimplifiedModel();

        // Configure collision
        MotionMode = MotionModeEnum.Floating;
        FloorSnapLength = 0f;
        
        AddToGroup("quadrotor");

        GD.Print("\n=== Kinematic Quadrotor Initialized ===");
        GD.Print($"  Max Speed: {MaxSpeed} m/s");
        GD.Print($"  Position: {GlobalPosition}");
    }

    public override void _PhysicsProcess(double delta)
    {
        float dt = (float)delta;
        
        // Detect if stuck and initiate recovery
        DetectAndRecoverFromStuck(dt);
        
        // Update velocity based on control mode (may be overridden by recovery)
        UpdateVelocity(dt);
        
        // Apply movement via CharacterBody3D
        Velocity = _currentVelocity;
        MoveAndSlide();
        
        // Update yaw (auto-align to velocity or target)
        UpdateYaw(dt);
        
        // Animate propellers (simple rotation)
        AnimatePropellers(dt);

        // Simple battery drain (time-based)
        BatteryLevel = Mathf.Max(0f, BatteryLevel - BatteryDrainRate * dt);
    }

    private void UpdateVelocity(float dt)
    {
        Vector3 targetVel;
        
        if (_useVelocityControl)
        {
            // Direct velocity control
            targetVel = _desiredVelocity;
        }
        else
        {
            // Position control - compute desired velocity from position error
            Vector3 posError = _targetPosition - GlobalPosition;
            float distance = posError.Length();
            
            if (distance < 0.1f)
            {
                targetVel = Vector3.Zero;
            }
            else
            {
                // Critically damped approach - smoothly decelerate as we approach target
                float speed = Mathf.Min(distance * PositionSmoothing, MaxSpeed);
                
                // Separate horizontal and vertical speed limits
                Vector3 horizontal = new Vector3(posError.X, 0, posError.Z);
                float horizontalDist = horizontal.Length();
                float verticalDist = Mathf.Abs(posError.Y);
                
                Vector3 horizontalVel = Vector3.Zero;
                float verticalVel = 0f;
                
                if (horizontalDist > 0.1f)
                {
                    float hSpeed = Mathf.Min(horizontalDist * PositionSmoothing, MaxSpeed);
                    horizontalVel = horizontal.Normalized() * hSpeed;
                }
                
                if (verticalDist > 0.1f)
                {
                    float vSpeed = Mathf.Min(verticalDist * PositionSmoothing, MaxVerticalSpeed);
                    verticalVel = Mathf.Sign(posError.Y) * vSpeed;
                }
                
                targetVel = new Vector3(horizontalVel.X, verticalVel, horizontalVel.Z);
            }
        }
        
        // Apply acceleration limiting (smooth velocity changes)
        Vector3 velDiff = targetVel - _currentVelocity;
        float maxDelta = (velDiff.Dot(_currentVelocity) > 0 ? Acceleration : Deceleration) * dt;
        
        if (velDiff.Length() > maxDelta)
        {
            _currentVelocity += velDiff.Normalized() * maxDelta;
        }
        else
        {
            _currentVelocity = targetVel;
        }
    }

    private void UpdateYaw(float dt)
    {
        // Auto-align yaw to velocity direction if moving, otherwise to target
        if (_currentVelocity.Length() > 1f)
        {
            Vector3 horizontal = new Vector3(_currentVelocity.X, 0, _currentVelocity.Z);
            if (horizontal.Length() > 0.5f)
            {
                _targetYaw = Mathf.RadToDeg(Mathf.Atan2(horizontal.X, horizontal.Z));
            }
        }
        else if (!_useVelocityControl)
        {
            // Face target position when stationary
            Vector3 toTarget = _targetPosition - GlobalPosition;
            Vector3 horizontal = new Vector3(toTarget.X, 0, toTarget.Z);
            if (horizontal.Length() > 1f)
            {
                _targetYaw = Mathf.RadToDeg(Mathf.Atan2(horizontal.X, horizontal.Z));
            }
        }
        
        // Smooth yaw interpolation
        float yawDiff = Mathf.Wrap(_targetYaw - _currentYaw, -180f, 180f);
        float maxYawDelta = YawSpeed * dt;
        
        if (Mathf.Abs(yawDiff) > maxYawDelta)
        {
            _currentYaw += Mathf.Sign(yawDiff) * maxYawDelta;
        }
        else
        {
            _currentYaw = _targetYaw;
        }
        
        _currentYaw = Mathf.Wrap(_currentYaw, -180f, 180f);
        RotationDegrees = new Vector3(0, _currentYaw, 0);
    }

    // === STUCK DETECTION & RECOVERY ===
    
    private void DetectAndRecoverFromStuck(float dt)
    {
        Vector3 currentPos = GlobalPosition;
        
        // Check if we're in recovery mode
        if (_recoveryState != RecoveryState.Normal)
        {
            ExecuteRecovery(dt);
            return;
        }
        
        // Check if we've moved significantly
        float distanceMoved = currentPos.DistanceTo(_lastStuckCheckPosition);
        
        // If we're trying to reach a target but not moving much
        if (!_useVelocityControl && _targetPosition.DistanceTo(currentPos) > 1.0f)
        {
            if (distanceMoved < StuckDistanceThreshold)
            {
                _stuckTimer += dt;
                
                if (_stuckTimer >= StuckDetectionTime)
                {
                    // We're stuck! Initiate recovery
                    InitiateRecovery();
                }
            }
            else
            {
                // We're moving, reset stuck timer
                _stuckTimer = 0f;
                _lastStuckCheckPosition = currentPos;
            }
        }
        else
        {
            // Not navigating or close to target, reset
            _stuckTimer = 0f;
            _lastStuckCheckPosition = currentPos;
        }
    }
    
    private void InitiateRecovery()
    {
        GD.PrintErr($"⚠️ DRONE STUCK! Position: {GlobalPosition}, Target: {_targetPosition}");
        GD.Print($"   Initiating recovery attempt #{_recoveryAttempts + 1}");
        
        _recoveryStartPosition = GlobalPosition;
        _recoveryTimer = 0f;
        _recoveryAttempts++;
        
        // Cycle through recovery strategies
        int strategyIndex = (_recoveryAttempts - 1) % 3;
        
        switch (strategyIndex)
        {
            case 0:
                // Strategy 1: Back up
                _recoveryState = RecoveryState.BackingUp;
                Vector3 backDirection = (GlobalPosition - _targetPosition).Normalized();
                if (backDirection.Length() < 0.1f)
                    backDirection = -GlobalTransform.Basis.Z; // Back up relative to current facing
                _recoveryTargetPosition = GlobalPosition + backDirection * RecoveryBackupDistance;
                _recoveryTargetPosition.Y = GlobalPosition.Y; // Keep same altitude initially
                GD.Print($"   Strategy: BACKING UP to {_recoveryTargetPosition}");
                break;
                
            case 1:
                // Strategy 2: Climb up
                _recoveryState = RecoveryState.Climbing;
                _recoveryTargetPosition = GlobalPosition + Vector3.Up * RecoveryClimbHeight;
                GD.Print($"   Strategy: CLIMBING to {_recoveryTargetPosition}");
                break;
                
            case 2:
                // Strategy 3: Circle around obstacle
                _recoveryState = RecoveryState.Circling;
                Vector3 toTarget = (_targetPosition - GlobalPosition).Normalized();
                Vector3 perpendicular = new Vector3(-toTarget.Z, 0, toTarget.X); // Rotate 90° in XZ plane
                _recoveryTargetPosition = GlobalPosition + perpendicular * 4f + Vector3.Up * 2f;
                GD.Print($"   Strategy: CIRCLING to {_recoveryTargetPosition}");
                break;
        }
        
        _stuckTimer = 0f;
        _lastStuckCheckPosition = GlobalPosition;
    }
    
    private void ExecuteRecovery(float dt)
    {
        _recoveryTimer += dt;
        Vector3 currentPos = GlobalPosition;
        
        // Override target position temporarily for recovery maneuver
        Vector3 originalTarget = _targetPosition;
        _targetPosition = _recoveryTargetPosition;
        _useVelocityControl = false;
        
        float distanceToRecoveryTarget = currentPos.DistanceTo(_recoveryTargetPosition);
        
        // Check if recovery maneuver complete or timed out
        if (distanceToRecoveryTarget < 1.0f || _recoveryTimer > 5.0f)
        {
            GD.Print($"✓ Recovery maneuver complete. Distance to recovery target: {distanceToRecoveryTarget:F2}m");
            
            // Return to normal operation
            _recoveryState = RecoveryState.Normal;
            _targetPosition = originalTarget;
            _stuckTimer = 0f;
            _lastStuckCheckPosition = currentPos;
            _recoveryTimer = 0f;
            
            // If we've tried all strategies and still stuck, try to find a completely new path
            if (_recoveryAttempts >= 3)
            {
                GD.PrintErr("   Multiple recovery attempts failed, resetting attempts counter");
                _recoveryAttempts = 0;
            }
        }
    }

    // === PUBLIC API ===

    /// <summary>
    /// Set target position for the drone to fly to
    /// </summary>
    public void SetTargetPosition(Vector3 worldPosition)
    {
        _useVelocityControl = false;
        _targetPosition = CoordinateFrameDefs.ClampToWorldBounds(worldPosition);
    }

    /// <summary>
    /// Set desired velocity directly
    /// </summary>
    public void SetDesiredVelocity(Vector3 velocity)
    {
        _useVelocityControl = true;
        _desiredVelocity = velocity.LimitLength(MaxSpeed);
    }

    /// <summary>
    /// Set desired velocity components
    /// </summary>
    public void SetDesiredVelocity(float vx, float vy, float vz)
    {
        SetDesiredVelocity(new Vector3(vx, vy, vz));
    }

    /// <summary>
    /// Stop movement immediately (with deceleration)
    /// </summary>
    public void Stop()
    {
        _useVelocityControl = true;
        _desiredVelocity = Vector3.Zero;
    }

    /// <summary>
    /// Hover at current position
    /// </summary>
    public void Hover()
    {
        _useVelocityControl = false;
        _targetPosition = GlobalPosition;
    }

    /// <summary>
    /// Check if drone has reached its target position
    /// </summary>
    public bool HasReachedTarget(float tolerance = 1.5f)
    {
        if (_useVelocityControl) return false;
        return GlobalPosition.DistanceTo(_targetPosition) < tolerance;
    }

    /// <summary>
    /// Get current velocity
    /// </summary>
    public Vector3 GetVelocity() => _currentVelocity;

    /// <summary>
    /// Get current target position
    /// </summary>
    public Vector3 GetTargetPosition() => _targetPosition;

    /// <summary>
    /// Get distance to current target
    /// </summary>
    public float GetDistanceToTarget() => GlobalPosition.DistanceTo(_targetPosition);

    /// <summary>
    /// Set yaw angle directly (degrees)
    /// </summary>
    public void SetYaw(float yawDegrees)
    {
        _targetYaw = yawDegrees;
    }

    // === SIMPLIFIED VISUALS ===

    private void CreateSimplifiedModel()
    {
        // Remove old visuals
        var oldBody = GetNodeOrNull<MeshInstance3D>("Body");
        oldBody?.QueueFree();
        var oldVisual = GetNodeOrNull<Node3D>("VisualRoot");
        oldVisual?.QueueFree();

        _visualRoot = new Node3D();
        _visualRoot.Name = "VisualRoot";
        AddChild(_visualRoot);

        // Simple body material - use exported drone color
        var bodyMat = new StandardMaterial3D();
        bodyMat.AlbedoColor = DroneColor;
        bodyMat.Metallic = 0.4f;
        bodyMat.Roughness = 0.5f;

        // Main body - simple box
        _bodyMesh = new MeshInstance3D();
        var bodyShape = new BoxMesh();
        bodyShape.Size = new Vector3(0.3f, 0.08f, 0.3f);
        _bodyMesh.Mesh = bodyShape;
        _bodyMesh.MaterialOverride = bodyMat;
        _visualRoot.AddChild(_bodyMesh);

        // Propeller material
        var propMat = new StandardMaterial3D();
        propMat.AlbedoColor = new Color(0.2f, 0.2f, 0.2f, 0.6f);
        propMat.Transparency = BaseMaterial3D.TransparencyEnum.Alpha;

        // Simple arms and propellers
        float armLength = 0.22f;
        var armAngles = new float[] { 45, 135, 225, 315 };

        for (int i = 0; i < 4; i++)
        {
            float angleRad = Mathf.DegToRad(armAngles[i]);
            float x = Mathf.Cos(angleRad) * armLength;
            float z = Mathf.Sin(angleRad) * armLength;

            // Propeller disc (simple representation)
            _propellers[i] = new MeshInstance3D();
            var propMesh = new CylinderMesh();
            propMesh.TopRadius = 0.1f;
            propMesh.BottomRadius = 0.1f;
            propMesh.Height = 0.01f;
            _propellers[i].Mesh = propMesh;
            _propellers[i].MaterialOverride = propMat;
            _propellers[i].Position = new Vector3(x, 0.05f, z);
            _visualRoot.AddChild(_propellers[i]);
        }
    }

    private void AnimatePropellers(float dt)
    {
        // Fast simple rotation - speed based on velocity
        float speed = 200f + _currentVelocity.Length() * 50f;
        _propellerRotation += speed * dt;
        
        for (int i = 0; i < 4; i++)
        {
            if (_propellers[i] != null)
            {
                float dir = (i % 2 == 0) ? 1f : -1f;
                _propellers[i].RotationDegrees = new Vector3(0, _propellerRotation * dir, 0);
            }
        }
    }
}
