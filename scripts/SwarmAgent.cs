using Godot;
using System;
using System.Collections.Generic;

/// <summary>
/// SwarmAgent - RL Agent for PPO-based cooperative search-and-rescue
/// 
/// This agent:
/// 1. Collects local observations (lidar, position, velocity, neighbors)
/// 2. Receives velocity modulation commands from the PPO trainer
/// 3. Applies velocity bias to the low-level flight controller
/// 
/// Designed for CTDE (Centralized Training, Distributed Execution)
/// </summary>
public partial class SwarmAgent : Node
{
    // === CONFIGURATION ===
    [ExportGroup("Agent Settings")]
    [Export] public int AgentId = 0;
    [Export] public float MaxVelocityBias = 20.0f;  // Match Python config.max_velocity_bias for consistent action space
    [Export] public float NeighborDetectionRange = 2000.0f;  // 2km range for 30km world
    
    [ExportGroup("Observation Normalization")]
    [Export] public float MaxSpeed = 20.0f;  // Must match KinematicQuadrotor.MaxSpeed
    [Export] public float WorldSizeX = 200.0f;
    [Export] public float WorldSizeZ = 200.0f;
    [Export] public float WorldSizeY = 50.0f;
    
    [ExportGroup("Collision Detection")]
    [Export] public float CollisionThreshold = 5.0f;    // Scaled for 30km world
    [Export] public float DroneCollisionRange = 20.0f;   // 20m collision detection
    [Export] public float ObstacleWarningRange = 30.0f;  // Warning at 30m
    [Export] public float DroneProximityWarningRange = 500.0f;  // 500m proximity warning for 30km world
    
    [ExportGroup("Baseline Motion")]
    [Export] public float BaseExplorationSpeed = 6.0f;  // Baseline exploration speed (m/s) - low to let bias dominate direction
    [Export] public float TargetAltitude = 120.0f;  // 120m ALT for wide coverage footprint
    [Export] public float AltitudeGain = 5.0f;  // Faster altitude correction
    [Export] public float ObstacleAvoidanceGain = 0.4f;
    [Export] public float DroneRepulsionGain = 0.5f;  // Moderate separation to avoid over-avoidance
    [Export] public float BaselineBiasGain = 18.0f;     // Dominant directional bias for consistent outward exploration
    [Export] public float QuadrantAttractionGain = 5.0f; // Strong pull toward assigned quadrant
    
    [ExportGroup("Debug")]
    [Export] public bool DebugLogging = false;
    
    // === REFERENCES ===
    private KinematicQuadrotor _drone;
    private LidarSensor _lidarSensor;
    private SwarmController _swarmController;
    private RandomNumberGenerator _rng = new RandomNumberGenerator();
    
    // === STATE ===
    private Vector3 _velocityBias = Vector3.Zero;  // PPO bias applied for the current physics tick
    private Vector3 _pendingVelocityBias = Vector3.Zero; // Pending bias to consume on the next physics tick
    private bool _hasPendingBias = false;

    // === Waypoint mode (hierarchical SAR stack) ===
    // When set, the agent flies along Python-planned waypoints instead of
    // consuming PPO velocity biases.  Belongs to the new PPO.sar frontier
    // stack; the legacy dense-reward coverage stack ignores this state.
    private bool _waypointMode = false;
    private WaypointController.State _waypointState = new WaypointController.State();
    private WaypointController.Gains _waypointGains = WaypointController.Gains.Default();
    private Vector3 _baseVelocity = Vector3.Zero;  // Original flight controller velocity
    private float[] _lastLidarScan;
    // Reusable Godot arrays to avoid per-frame allocations in GetObservationDict()
    private Godot.Collections.Array _positionArray = new Godot.Collections.Array();
    private Godot.Collections.Array _velocityArray = new Godot.Collections.Array();
    private Godot.Collections.Array _lidarArray = new Godot.Collections.Array();
    private Godot.Collections.Array _neighborsArray = new Godot.Collections.Array();
    // Reusable observation dictionary (returned by GetObservationDict)
    private Godot.Collections.Dictionary _obsDict = new Godot.Collections.Dictionary();
    // Reusable per-neighbor dicts and arrays (pool)
    private List<Godot.Collections.Dictionary> _neighborDictPool = new List<Godot.Collections.Dictionary>();
    private List<Godot.Collections.Array> _neighborRelPosPool = new List<Godot.Collections.Array>();
    private List<Godot.Collections.Array> _neighborRelVelPool = new List<Godot.Collections.Array>();
    private bool _collisionObstacle = false;
    private bool _collisionDrone = false;
    private bool _boundaryViolation = false;
    private float _minLidarDistance = 8.0f;
    
    // Observation buffer - CTDE Enhanced Observation Space
    private const int LIDAR_DIM = 36;
    private const int POSITION_DIM = 3;
    private const int VELOCITY_DIM = 3;
    private const int ACCELERATION_DIM = 3;  // NEW: acceleration for motion prediction
    private const int HEADING_DIM = 2;
    private const int ORIENTATION_DIM = 4;  // NEW: full orientation (sin/cos pitch, sin/cos roll)
    private const int MAX_NEIGHBORS = 2;  // 3 agents means each has 2 neighbors
    private const int NEIGHBOR_DIM_PER = 6;  // rel_pos (3) + rel_vel (3)
    private const int NEIGHBOR_DIM = MAX_NEIGHBORS * NEIGHBOR_DIM_PER;  // 12 total
    private const int BOUNDARY_DIM = 6;  // Left, right, front, back, floor, ceiling
    private const int PROXIMITY_DIM = 2;  // min lidar + min drone
    private const int AGENT_ID_DIM = 3;  // One-hot agent ID encoding
    private const int ACTION_HISTORY_DIM = 6;  // Last 2 actions (2 * 3)
    
    // Total: 36 + 3 + 3 + 3 + 2 + 4 + 12 + 6 + 2 + 3 + 6 = 80
    public const int OBSERVATION_DIM = LIDAR_DIM + POSITION_DIM + VELOCITY_DIM + 
                                        ACCELERATION_DIM + HEADING_DIM + ORIENTATION_DIM +
                                        NEIGHBOR_DIM + BOUNDARY_DIM + PROXIMITY_DIM +
                                        AGENT_ID_DIM + ACTION_HISTORY_DIM;
    
    // Neighbors cache
    private List<KinematicQuadrotor> _nearbyDrones = new List<KinematicQuadrotor>();
    
    // Obstacle avoidance state
    private Vector3 _obstacleRepulsionVector = Vector3.Zero;
    private Vector3 _droneRepulsionVector = Vector3.Zero;
    private float _minDroneDistance = float.MaxValue;
    private int _numDrones = 1;
    private Vector3 _baselineBiasDir = Vector3.Zero;
    
    // CTDE: Acceleration tracking (for motion prediction)
    private Vector3 _lastVelocity = Vector3.Zero;
    private Vector3 _acceleration = Vector3.Zero;
    
    // CTDE: Action history for temporal awareness
    private Vector3[] _actionHistory = new Vector3[2];
    private int _actionHistoryIdx = 0;

    // === ADAPTIVE DYNAMICS STATE ===
    // Dynamic repulsion field
    private float _lastNewCellTime = 0f;
    private float _timeSinceExploration = 0f;
    private float _currentRepulsionGain = 0.6f;

    // Exploration momentum
    private Vector3 _explorationMomentum = Vector3.Zero;
    private float _lastCoverageRatio = 0f;

    // Territory cycling
    private int _assignedQuadrant = 0;
    private Vector3 _quadrantCenter = Vector3.Zero;

    // Curiosity-driven random walk
    private float _curiosityTimer = 0f;
    private Vector3 _curiosityDirection = Vector3.Zero;
    private float _lastCoverageCheckTime = 0f;
    private float _coverageAtLastCheck = 0f;

    // Multi-scale exploration
    private bool _microSearchMode = false;
    private float _microSearchTimer = 0f;
    
    public override void _Ready()
    {
        // Keep agent normalization/boundary logic consistent with global world definition.
        WorldSizeX = CoordinateFrameDefs.WorldSizeX;
        WorldSizeZ = CoordinateFrameDefs.WorldSizeZ;
        WorldSizeY = CoordinateFrameDefs.WorldSizeY;
        MaxSpeed = Mathf.Min(MaxSpeed, 20.0f);
        MaxVelocityBias = Mathf.Min(MaxVelocityBias, 20.0f);
        BaseExplorationSpeed = Mathf.Min(BaseExplorationSpeed, 20.0f);

        // Get drone reference
        _drone = GetParent<KinematicQuadrotor>();
        if (_drone == null)
        {
            GD.PrintErr($"SwarmAgent: Parent must be KinematicQuadrotor!");
            SetPhysicsProcess(false);
            return;
        }

        // Initialize RNG
        _rng.Randomize();

        // Find SwarmController (for victim positions and territory sync)
        var swarmControllers = GetTree().GetNodesInGroup("swarm_controller");
        if (swarmControllers.Count > 0)
        {
            _swarmController = swarmControllers[0] as SwarmController;
        }
        
        // Find or create LidarSensor
        _lidarSensor = _drone.GetNodeOrNull<LidarSensor>("LidarSensor");
        if (_lidarSensor == null)
        {
            _lidarSensor = new LidarSensor();
            _lidarSensor.Name = "LidarSensor";
            _lidarSensor.HorizontalRays = 12;
            _lidarSensor.VerticalLayers = 3;
            _lidarSensor.MaxRange = 10.0f;
            _lidarSensor.HorizontalFOV = 360f;
            _lidarSensor.NormalizeOutput = true;
            _drone.AddChild(_lidarSensor);
        }
        
        // TrainingBridge removed; agent runs locally without external trainer
        
        _lastLidarScan = new float[LIDAR_DIM];
        for (int i = 0; i < LIDAR_DIM; i++)
        {
            _lastLidarScan[i] = 1.0f;
        }

        // Initialize reusable arrays (avoid allocating per-frame)
        _positionArray.Clear(); _positionArray.Add(0.0f); _positionArray.Add(0.0f); _positionArray.Add(0.0f);
        _velocityArray.Clear(); _velocityArray.Add(0.0f); _velocityArray.Add(0.0f); _velocityArray.Add(0.0f);
        _lidarArray.Clear();
        _neighborsArray.Clear();
        
        // Compute agent-specific baseline bias direction based on agent index
        _numDrones = GetTree().GetNodesInGroup("quadrotor").Count;
        float denom = Mathf.Max(1, _numDrones);
        float fraction = Mathf.Clamp((float)AgentId / denom, 0f, 0.999f);
        float angleDeg = 360f * fraction;
        float angleRad = Mathf.DegToRad(angleDeg);
        _baselineBiasDir = new Vector3(Mathf.Sin(angleRad), 0f, Mathf.Cos(angleRad)).Normalized();

        GD.Print($"✓ SwarmAgent {AgentId} initialized on {_drone.Name} (biasDeg={angleDeg:F1})");

        // Ensure we can be perturbed per episode; default 0 deg perturbation
        // (actual per-episode perturbations are applied by SwarmController.ResetSwarm via AddEpisodeBias)

    }
    
    public override void _PhysicsProcess(double delta)
    {
        if (_drone == null) return;
        
        float dt = (float)delta;

        // Update adaptive dynamics timers
        _timeSinceExploration += dt;
        _curiosityTimer += dt;
        _microSearchTimer += dt;

        // Compute acceleration from velocity change
        Vector3 currentVel = _drone.GetVelocity();
        if (delta > 0.001)
        {
            _acceleration = (currentVel - _lastVelocity) / (float)delta;
        }
        _lastVelocity = currentVel;
        
        // Persist the latest PPO action across ALL ActionRepeat physics ticks.
        // Previously this was one-shot (zeroed after 1 tick), meaning 80% of
        // physics time had zero PPO input → drones moved at ~3.8 m/s instead
        // of 20 m/s.  Now the bias is held until the next RL step arrives.
        if (_hasPendingBias)
        {
            _velocityBias = _pendingVelocityBias;
            _actionHistory[_actionHistoryIdx] = _pendingVelocityBias;
            _actionHistoryIdx = (_actionHistoryIdx + 1) % 2;
            _pendingVelocityBias = Vector3.Zero;
            _hasPendingBias = false;
        }
        // _velocityBias retains its value from the last received PPO action

        // Update adaptive repulsion gain based on exploration state
        UpdateAdaptiveRepulsion(dt);

        // Update curiosity-driven exploration
        UpdateCuriosity(dt);
        
        // Update collision state
        UpdateCollisionState();
        
        // Apply velocity modulation for this tick only
        ApplyVelocityModulation();
        
        // Update neighbors cache periodically
        UpdateNeighbors();
    }

    private void UpdateAdaptiveRepulsion(float dt)
    {
        // Dynamic repulsion field: weaken when stagnating
        float stagnationThreshold = 5.0f;
        if (_timeSinceExploration > stagnationThreshold)
        {
            _currentRepulsionGain = Mathf.Lerp(_currentRepulsionGain, 0.2f, 0.05f);
        }
        else
        {
            _currentRepulsionGain = Mathf.Lerp(_currentRepulsionGain, 0.6f, 0.1f);
        }
    }

    private void UpdateCuriosity(float dt)
    {
        // Curiosity-driven random walks when coverage progress slows
        float curiosityInterval = 8.0f;
        if (_curiosityTimer >= curiosityInterval)
        {
            _curiosityTimer = 0f;
            
            // Check coverage progress
            float coverageDelta = _lastCoverageRatio - _coverageAtLastCheck;
            if (coverageDelta < 0.01f) // Less than 1% progress
            {
                // Inject orthogonal exploration vector
                float angle = _rng.Randf() * Mathf.Tau;
                _curiosityDirection = new Vector3(Mathf.Cos(angle), 0f, Mathf.Sin(angle)) * 2.0f;
                if (DebugLogging)
                    GD.Print($"Agent {AgentId}: Curiosity activated! coverageDelta={coverageDelta:F4}");
            }
            else
            {
                _curiosityDirection = Vector3.Zero;
            }
            _coverageAtLastCheck = _lastCoverageRatio;
        }

        // Decay curiosity direction
        _curiosityDirection *= 0.95f;
    }

    /// <summary>
    /// Notify agent of discovered new cells (called externally or internally)
    /// </summary>
    public void NotifyNewCells(int count)
    {
        if (count > 0)
        {
            _lastNewCellTime = Time.GetTicksMsec() / 1000.0f;
            _timeSinceExploration = 0f;

            // Exploration momentum: boost velocity in current direction
            Vector3 vel = _drone.GetVelocity();
            if (vel.Length() > 0.1f)
            {
                _explorationMomentum = vel.Normalized() * 1.5f; // 150% boost
            }
        }
    }

    /// <summary>
    /// Set assigned exploration quadrant (called by SwarmController)
    /// </summary>
    public void SetAssignedQuadrant(int quadrant)
    {
        _assignedQuadrant = quadrant;
        
        // Compute quadrant center for territory cycling
        float halfX = WorldSizeX * 0.5f;
        float halfZ = WorldSizeZ * 0.5f;
        switch (quadrant)
        {
            case 0: _quadrantCenter = new Vector3(-halfX * 0.5f, 0, -halfZ * 0.5f); break;
            case 1: _quadrantCenter = new Vector3(halfX * 0.5f, 0, -halfZ * 0.5f); break;
            case 2: _quadrantCenter = new Vector3(-halfX * 0.5f, 0, halfZ * 0.5f); break;
            case 3: _quadrantCenter = new Vector3(halfX * 0.5f, 0, halfZ * 0.5f); break;
        }

        if (_quadrantCenter.Length() > 0.1f)
        {
            _baselineBiasDir = new Vector3(_quadrantCenter.X, 0f, _quadrantCenter.Z).Normalized();
        }
    }

    /// <summary>
    /// Update coverage ratio for adaptive behaviors
    /// </summary>
    public void UpdateCoverageRatio(float ratio)
    {
        _lastCoverageRatio = ratio;
    }
    
    /// <summary>
    /// Collect observation vector for PPO CTDE training.
    /// Enhanced observation space with acceleration, all neighbors, proper normalization.
    /// </summary>
    public float[] CollectObservation()
    {
        float[] obs = new float[OBSERVATION_DIM];
        int idx = 0;
        
        Vector3 pos = _drone.GlobalPosition;
        Vector3 vel = _drone.GetVelocity();
        Vector3 rot = _drone.RotationDegrees;
        
        // === LIDAR (36 values) ===
        if (_lidarSensor != null)
        {
            var scan = _lidarSensor.GetScan();
            _minLidarDistance = float.MaxValue;
            
            for (int i = 0; i < LIDAR_DIM; i++)
            {
                if (i < scan.Length)
                {
                    obs[idx++] = scan[i];
                    float dist = scan[i] * _lidarSensor.MaxRange;
                    if (dist < _minLidarDistance)
                    {
                        _minLidarDistance = dist;
                    }
                }
                else
                {
                    obs[idx++] = 1.0f;
                }
            }
            _lastLidarScan = scan;
        }
        else
        {
            for (int i = 0; i < LIDAR_DIM; i++)
            {
                obs[idx++] = 1.0f;
            }
        }
        
        // === POSITION (3 values, normalized to [-1, 1]) ===
        float halfX = WorldSizeX * 0.5f;
        float halfZ = WorldSizeZ * 0.5f;
        obs[idx++] = Mathf.Clamp(pos.X / halfX, -1f, 1f);  // Centered at 0
        obs[idx++] = Mathf.Clamp((pos.Y - WorldSizeY * 0.5f) / (WorldSizeY * 0.5f), -1f, 1f);
        obs[idx++] = Mathf.Clamp(pos.Z / halfZ, -1f, 1f);
        
        // === VELOCITY (3 values, normalized) ===
        obs[idx++] = Mathf.Clamp(vel.X / MaxSpeed, -1f, 1f);
        obs[idx++] = Mathf.Clamp(vel.Y / MaxSpeed, -1f, 1f);
        obs[idx++] = Mathf.Clamp(vel.Z / MaxSpeed, -1f, 1f);
        
        // === ACCELERATION (3 values, normalized) - NEW for motion prediction ===
        float maxAccel = MaxSpeed * 2.0f;  // Assume max accel is 2x max speed per second
        obs[idx++] = Mathf.Clamp(_acceleration.X / maxAccel, -1f, 1f);
        obs[idx++] = Mathf.Clamp(_acceleration.Y / maxAccel, -1f, 1f);
        obs[idx++] = Mathf.Clamp(_acceleration.Z / maxAccel, -1f, 1f);
        
        // === HEADING (2 values: sin, cos of yaw) ===
        float yaw = Mathf.DegToRad(rot.Y);
        obs[idx++] = Mathf.Sin(yaw);
        obs[idx++] = Mathf.Cos(yaw);
        
        // === ORIENTATION (4 values: sin/cos of pitch and roll) - NEW ===
        float pitch = Mathf.DegToRad(rot.X);
        float roll = Mathf.DegToRad(rot.Z);
        obs[idx++] = Mathf.Sin(pitch);
        obs[idx++] = Mathf.Cos(pitch);
        obs[idx++] = Mathf.Sin(roll);
        obs[idx++] = Mathf.Cos(roll);
        
        // === NEIGHBORS (18 values: up to 3 neighbors × 6 values each) ===
        int neighborCount = 0;
        foreach (var neighbor in _nearbyDrones)
        {
            if (neighborCount >= MAX_NEIGHBORS) break;
            if (neighbor == null || !IsInstanceValid(neighbor) || neighbor == _drone) continue;
            
            Vector3 relPos = neighbor.GlobalPosition - pos;
            Vector3 relVel = neighbor.GetVelocity() - vel;
            
            // Normalize relative position by world scale (not just detection range)
            obs[idx++] = Mathf.Clamp(relPos.X / halfX, -1f, 1f);
            obs[idx++] = Mathf.Clamp(relPos.Y / (WorldSizeY * 0.5f), -1f, 1f);
            obs[idx++] = Mathf.Clamp(relPos.Z / halfZ, -1f, 1f);
            
            // Normalize relative velocity
            obs[idx++] = Mathf.Clamp(relVel.X / MaxSpeed, -1f, 1f);
            obs[idx++] = Mathf.Clamp(relVel.Y / MaxSpeed, -1f, 1f);
            obs[idx++] = Mathf.Clamp(relVel.Z / MaxSpeed, -1f, 1f);
            
            neighborCount++;
        }
        
        // Pad remaining neighbor slots with zeros (indicates no neighbor in that slot)
        while (neighborCount < MAX_NEIGHBORS)
        {
            for (int i = 0; i < NEIGHBOR_DIM_PER; i++)
            {
                obs[idx++] = 0f;
            }
            neighborCount++;
        }
        
        // === BOUNDARY DISTANCES (6 values: signed distances allowing edge detection) ===
        // Positive = inside boundary margin, Negative = outside
        float boundaryMargin = 20.0f;  // Warning margin
        
        // Left/Right boundaries (X axis)
        float distToLeft = pos.X + halfX;  // Distance to left edge
        float distToRight = halfX - pos.X;  // Distance to right edge
        obs[idx++] = Mathf.Clamp(distToLeft / boundaryMargin, -1f, 1f);
        obs[idx++] = Mathf.Clamp(distToRight / boundaryMargin, -1f, 1f);
        
        // Front/Back boundaries (Z axis)
        float distToBack = pos.Z + halfZ;
        float distToFront = halfZ - pos.Z;
        obs[idx++] = Mathf.Clamp(distToBack / boundaryMargin, -1f, 1f);
        obs[idx++] = Mathf.Clamp(distToFront / boundaryMargin, -1f, 1f);
        
        // Floor/Ceiling (Y axis)
        float distToFloor = pos.Y - 1.0f;  // Minimum altitude
        float distToCeiling = WorldSizeY - pos.Y;
        obs[idx++] = Mathf.Clamp(distToFloor / 10.0f, -1f, 1f);  // 10m warning zone
        obs[idx++] = Mathf.Clamp(distToCeiling / 10.0f, -1f, 1f);
        
        // === PROXIMITY DISTANCES (2 values) ===
        float normalizedLidar = Mathf.Clamp(_minLidarDistance / (_lidarSensor?.MaxRange ?? 8.0f), 0f, 1f);
        obs[idx++] = normalizedLidar;
        
        float normalizedDroneProx = Mathf.Clamp(_minDroneDistance / DroneProximityWarningRange, 0f, 1f);
        obs[idx++] = normalizedDroneProx;
        
        // === AGENT ID (3 values: one-hot encoding) - NEW for agent differentiation ===
        for (int i = 0; i < AGENT_ID_DIM; i++)
        {
            obs[idx++] = (i == AgentId) ? 1.0f : 0.0f;
        }
        
        // === ACTION HISTORY (6 values: last 2 actions) - NEW for temporal awareness ===
        for (int h = 0; h < 2; h++)
        {
            Vector3 histAction = _actionHistory[(_actionHistoryIdx + h) % 2];
            obs[idx++] = Mathf.Clamp(histAction.X / MaxVelocityBias, -1f, 1f);
            obs[idx++] = Mathf.Clamp(histAction.Y / MaxVelocityBias, -1f, 1f);
            obs[idx++] = Mathf.Clamp(histAction.Z / MaxVelocityBias, -1f, 1f);
        }
        
        return obs;
    }
    
    /// <summary>
    /// Get observation as a dictionary (for JSON serialization)
    /// </summary>
    public Godot.Collections.Dictionary GetObservationDict()
    {
        _obsDict.Clear();
        
        _obsDict["agent_id"] = AgentId;
        // reuse position array
        _positionArray.Clear();
        _positionArray.Add(_drone.GlobalPosition.X);
        _positionArray.Add(_drone.GlobalPosition.Y);
        _positionArray.Add(_drone.GlobalPosition.Z);
        _obsDict["position"] = _positionArray;
        // reuse velocity array
        _velocityArray.Clear();
        _velocityArray.Add(_drone.GetVelocity().X);
        _velocityArray.Add(_drone.GetVelocity().Y);
        _velocityArray.Add(_drone.GetVelocity().Z);
        _obsDict["velocity"] = _velocityArray;
        _obsDict["heading"] = Mathf.DegToRad(_drone.RotationDegrees.Y);
        _obsDict["agent_name"] = _drone.Name.ToString();
        
        // Lidar as array (reuse buffer)
        _lidarArray.Clear();
        if (_lidarSensor != null)
        {
            foreach (float v in _lidarSensor.GetScan())
            {
                _lidarArray.Add(v);
            }
        }
        _obsDict["lidar"] = _lidarArray;
        
        // Neighbors (reuse container and pooled dicts/arrays)
        _neighborsArray.Clear();
        int nIdx = 0;
        foreach (var neighbor in _nearbyDrones)
        {
            if (neighbor == null || !IsInstanceValid(neighbor) || neighbor == _drone) continue;
            
            // Grow pool if needed
            while (nIdx >= _neighborDictPool.Count)
            {
                _neighborDictPool.Add(new Godot.Collections.Dictionary());
                _neighborRelPosPool.Add(new Godot.Collections.Array());
                _neighborRelVelPool.Add(new Godot.Collections.Array());
            }
            
            var neighborDict = _neighborDictPool[nIdx];
            var relPosArr = _neighborRelPosPool[nIdx];
            var relVelArr = _neighborRelVelPool[nIdx];
            neighborDict.Clear();
            
            Vector3 relPos = neighbor.GlobalPosition - _drone.GlobalPosition;
            Vector3 relVel = neighbor.GetVelocity() - _drone.GetVelocity();
            
            neighborDict["id"] = neighbor.Name.ToString();
            relPosArr.Clear(); relPosArr.Add(relPos.X); relPosArr.Add(relPos.Y); relPosArr.Add(relPos.Z);
            neighborDict["rel_pos"] = relPosArr;
            relVelArr.Clear(); relVelArr.Add(relVel.X); relVelArr.Add(relVel.Y); relVelArr.Add(relVel.Z);
            neighborDict["rel_vel"] = relVelArr;
            
            _neighborsArray.Add(neighborDict);
            nIdx++;
        }
        _obsDict["neighbors"] = _neighborsArray;
        
        _obsDict["min_lidar_distance"] = _minLidarDistance;
        _obsDict["min_drone_distance"] = _minDroneDistance;
        _obsDict["collision_obstacle"] = _collisionObstacle;
        _obsDict["collision_drone"] = _collisionDrone;
        _obsDict["boundary_violation"] = _boundaryViolation;
        
        return _obsDict;
    }
    
    /// <summary>
    /// Apply velocity bias from PPO action
    /// </summary>
    public void SetVelocityBias(Vector3 bias)
    {
        _pendingVelocityBias = bias.LimitLength(MaxVelocityBias);
        _hasPendingBias = true;
        
        if (DebugLogging)
        {
            GD.Print($"Agent {AgentId} pending velocity bias: {_pendingVelocityBias}");
        }
    }

    /// <summary>
    /// Directly set the baseline bias direction from an angle (degrees from +Z axis, CW around Y).
    /// Used by SwarmController to align bias with the episode spawn direction.
    /// </summary>
    public void SetBiasDirection(float angleDeg)
    {
        float angleRad = Mathf.DegToRad(angleDeg);
        Vector3 dir = new Vector3(Mathf.Sin(angleRad), 0f, Mathf.Cos(angleRad)).Normalized();
        if (dir.Length() > 0.01f)
            _baselineBiasDir = dir;
    }

    /// <summary>
    /// Apply a small per-episode angular perturbation (degrees) to the baseline bias.
    /// This helps break symmetry across episodes.
    /// </summary>
    public void AddEpisodeBias(float angleDeg)
    {
        float angleRad = Mathf.DegToRad(angleDeg);
        // Rotate the baseline bias vector by angleDeg around Y axis
        float sx = _baselineBiasDir.X;
        float sz = _baselineBiasDir.Z;
        float cosA = Mathf.Cos(angleRad);
        float sinA = Mathf.Sin(angleRad);
        Vector3 rotated = new Vector3(sx * cosA - sz * sinA, 0f, sx * sinA + sz * cosA);
        if (rotated.Length() > 0.01f)
            _baselineBiasDir = rotated.Normalized();

        if (DebugLogging)
            GD.Print($"Agent {AgentId} episode bias adjusted by {angleDeg} deg -> new bias: {_baselineBiasDir}");
    }    
    /// <summary>
    /// Set velocity bias from array (from trainer)
    /// </summary>
    public void SetVelocityBias(float[] bias)
    {
        if (bias.Length >= 3)
        {
            SetVelocityBias(new Vector3(bias[0], bias[1], bias[2]));
        }
    }

    // ===================== HIERARCHICAL SAR (waypoint) MODE =====================
    // The new PPO.sar stack sends whole waypoint paths instead of per-tick
    // velocity biases.  When a path is set, this agent switches to waypoint
    // mode and feeds desired velocities from WaypointController.
    //
    // The legacy dense-reward stack never calls these methods, so existing
    // trained models and configs are unaffected.
    public void SetWaypointPath(Vector3[] waypoints, float altitude = -1f)
    {
        _waypointMode = true;
        if (altitude > 0.1f) _waypointGains.TargetAltitude = altitude;
        else                 _waypointGains.TargetAltitude = TargetAltitude;

        var list = new List<Vector3>();
        if (waypoints != null)
        {
            foreach (var w in waypoints)
            {
                // Convert received (x, z) planning plane into (x, alt, z)
                float alt = (w.Y > 0.1f) ? w.Y : _waypointGains.TargetAltitude;
                list.Add(new Vector3(w.X, alt, w.Z));
            }
        }
        _waypointState.SetPath(list);
    }

    public void ClearWaypointPath()
    {
        _waypointMode = false;
        _waypointState.SetPath(new List<Vector3>());
    }

    public void SetWaypointGains(WaypointController.Gains g)
    {
        _waypointGains = g;
    }
    // ==========================================================================
    
    /// <summary>
    /// Apply velocity modulation: baseline control + PPO bias with improved blending.
    /// The PPO policy provides high-level velocity adjustments that can override baseline.
    /// When PPO outputs high-magnitude actions, it takes more control authority.
    /// </summary>
    private void ApplyVelocityModulation()
    {
        // Waypoint mode (hierarchical SAR): bypass PPO-bias blending entirely
        // and fly along the Python-planned path using WaypointController.
        if (_waypointMode)
        {
            // Ensure repulsion vectors are up to date (they drive potential field)
            ComputeObstacleRepulsion();
            ComputeDroneRepulsion();

            float dt = (float)GetProcessDeltaTime();
            Vector3 pos = _drone.GlobalPosition;
            Vector3 vel = _drone.GetVelocity();
            Vector3 waypointVel = WaypointController.Compute(
                _waypointState, pos, vel,
                _obstacleRepulsionVector, _droneRepulsionVector,
                dt, _waypointGains);
            _drone.SetDesiredVelocity(waypointVel);
            return;
        }

        // === STEP 1: Compute baseline velocity from low-level controller ===
        // This handles altitude maintenance, obstacle avoidance, and drone separation
        Vector3 baselineVel = ComputeBaselineVelocity();
        
        // === STEP 2: Blend PPO velocity bias with baseline ===
        // PPO should own the motion; baseline provides safety and minimum speed
        float ppoMagnitude = _velocityBias.Length();
        float ppoConfidence = Mathf.Clamp(ppoMagnitude / MaxVelocityBias, 0f, 1f);

        // Baseline provides a stronger floor to ensure minimum movement
        float baselineWeight = Mathf.Lerp(0.8f, 0.5f, ppoConfidence);  // 80% baseline at low PPO, never drops below 50%
        float ppoWeight = 1.0f;  // PPO always applied at full weight

        Vector3 finalVel = _velocityBias * ppoWeight + baselineVel * baselineWeight;
        
        // === STEP 3: Enforce minimum exploration speed ===
        // Drones must always be moving to discover new cells.
        // Without this, PPO near-zero initial actions → near-static drones.
        float minExploreSpeed = BaseExplorationSpeed * 0.5f;  // 50% of base speed as floor
        float currentSpeed = finalVel.Length();
        if (currentSpeed < minExploreSpeed && currentSpeed > 0.01f)
        {
            finalVel = finalVel.Normalized() * minExploreSpeed;
        }
        else if (currentSpeed <= 0.01f)
        {
            // Completely stalled — use baseline direction at minimum speed
            Vector3 fallback = baselineVel.Length() > 0.1f ? baselineVel.Normalized() : (-_drone.GlobalTransform.Basis.Z);
            finalVel = fallback * minExploreSpeed;
        }

        // === STEP 4: Apply safety limits ===
        finalVel = finalVel.LimitLength(_drone.MaxSpeed);
        
        // === STEP 4: Send to low-level flight controller ===
        _drone.SetDesiredVelocity(finalVel);
    }
    
    /// <summary>
    /// Compute baseline velocity from low-level flight controller
    /// Handles: altitude maintenance, obstacle avoidance, drone separation
    /// PPO will modulate this baseline, not replace it
    /// Enhanced with adaptive dynamics: dynamic repulsion, victim attraction, momentum, curiosity
    /// </summary>
    private Vector3 ComputeBaselineVelocity()
    {
        Vector3 baseVel = Vector3.Zero;
        Vector3 pos = _drone.GlobalPosition;
        
        // === 1. Base exploration velocity (forward motion) ===
        Vector3 forward = -_drone.GlobalTransform.Basis.Z;
        float explorationSpeed = BaseExplorationSpeed;
        
        // === 2. Compute obstacle repulsion from LiDAR ===
        ComputeObstacleRepulsion();
        
        // Blend: reduce forward speed near obstacles, add repulsion
        if (_minLidarDistance < ObstacleWarningRange)
        {
            float proximityFactor = Mathf.Clamp(_minLidarDistance / ObstacleWarningRange, 0f, 1f);
            explorationSpeed *= proximityFactor;
            
            // Add repulsion proportional to proximity
            float repulsionStrength = (1.0f - proximityFactor) * ObstacleAvoidanceGain * _drone.MaxSpeed;
            baseVel += _obstacleRepulsionVector.Normalized() * repulsionStrength;
        }
        
        baseVel += forward * explorationSpeed;

        // === 3.a Agent-specific baseline bias to encourage dispersion ===
        baseVel += _baselineBiasDir * BaselineBiasGain;

        // === 4. Compute drone separation repulsion (ADAPTIVE GAIN) ===
        ComputeDroneRepulsion();
        
        // Check for victim-attraction override
        bool nearVictim = IsNearVictim(500.0f); // Victim attraction range (500m for 30km world)
        float effectiveRepulsionGain = nearVictim ? 0.0f : _currentRepulsionGain; // Suspend repulsion near victims
        
        if (_minDroneDistance < DroneProximityWarningRange)
        {
            float proximityFactor = Mathf.Clamp(_minDroneDistance / DroneProximityWarningRange, 0f, 1f);
            float repulsionStrength = (1.0f - proximityFactor) * effectiveRepulsionGain * _drone.MaxSpeed;
            baseVel += _droneRepulsionVector.Normalized() * repulsionStrength;
        }

        // === 5. Exploration momentum boost ===
        if (_explorationMomentum.Length() > 0.1f)
        {
            baseVel += _explorationMomentum;
            _explorationMomentum *= 0.95f; // Decay momentum
        }

        // === 6. Territory cycling: gentle attraction to assigned quadrant ===
        Vector3 toQuadrant = _quadrantCenter - pos;
        float distToQuadrant = new Vector2(toQuadrant.X, toQuadrant.Z).Length();
        float quadrantRadius = Mathf.Max(WorldSizeX, WorldSizeZ) * 0.25f; // 7500m for 30km world
        if (distToQuadrant > quadrantRadius)
        {
            // Proportional pull that increases with distance beyond threshold
            float overshoot = (distToQuadrant - quadrantRadius) / quadrantRadius;
            float pullStrength = QuadrantAttractionGain * Mathf.Min(overshoot, 2.0f);
            Vector3 quadrantPull = toQuadrant.Normalized() * pullStrength;
            baseVel += new Vector3(quadrantPull.X, 0, quadrantPull.Z);
        }

        // === 7. Curiosity-driven random walk ===
        if (_curiosityDirection.Length() > 0.1f)
        {
            baseVel += _curiosityDirection;
        }

        // === 8. Multi-scale exploration: micro vs macro ===
        bool nearVictimMicro = IsNearVictim(200.0f); // Micro search range (200m for 30km world)
        if (nearVictimMicro && !_microSearchMode)
        {
            _microSearchMode = true;
            _microSearchTimer = 0f;
        }
        else if (!nearVictimMicro && _microSearchMode && _microSearchTimer > 5.0f)
        {
            _microSearchMode = false;
        }

        if (_microSearchMode)
        {
            // Micro: slow, precise search
            baseVel *= 0.6f;
        }
        else
        {
            // Macro: faster area coverage
            baseVel *= 1.3f;
        }
        
        // === 9. Altitude maintenance (critical for stable flight) ===
        float altError = TargetAltitude - _drone.GlobalPosition.Y;
        baseVel.Y = Mathf.Clamp(altError * AltitudeGain, -_drone.MaxVerticalSpeed, _drone.MaxVerticalSpeed);
        
        // === 10. Boundary avoidance ===
        baseVel += ComputeBoundaryAvoidance();
        
        return baseVel;
    }

    private bool IsNearVictim(float range)
    {
        if (_swarmController == null) return false;
        var victims = _swarmController.GetVictimPositions();
        if (victims == null || victims.Count == 0) return false;

        Vector3 pos = _drone.GlobalPosition;
        for (int i = 0; i < victims.Count; i++)
        {
            if (pos.DistanceTo(victims[i]) <= range)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Compute repulsion vector from obstacles using LiDAR data
    /// </summary>
    private void ComputeObstacleRepulsion()
    {
        _obstacleRepulsionVector = Vector3.Zero;
        
        if (_lidarSensor == null) return;
        
        var scan = _lidarSensor.GetScan();
        float maxRange = _lidarSensor.MaxRange;
        Basis globalBasis = _drone.GlobalTransform.Basis;
        
        // Get ray directions from lidar and compute repulsion
        int horizontalRays = _lidarSensor.HorizontalRays;
        int verticalLayers = _lidarSensor.VerticalLayers;
        float horizontalFOV = _lidarSensor.HorizontalFOV;
        float verticalAngleRange = _lidarSensor.VerticalAngleRange;
        
        int idx = 0;
        for (int v = 0; v < verticalLayers; v++)
        {
            float verticalAngle = 0f;
            if (verticalLayers > 1)
            {
                float t = v / (float)(verticalLayers - 1);
                verticalAngle = Mathf.Lerp(-verticalAngleRange, verticalAngleRange, t);
            }
            
            for (int h = 0; h < horizontalRays; h++)
            {
                if (idx >= scan.Length) break;
                
                float normalizedDist = scan[idx];
                float distance = normalizedDist * maxRange;
                
                if (distance < ObstacleWarningRange)
                {
                    // Compute ray direction
                    float horizontalAngle = (h / (float)horizontalRays) * horizontalFOV;
                    float hRad = Mathf.DegToRad(horizontalAngle);
                    float vRad = Mathf.DegToRad(verticalAngle);
                    
                    float cosV = Mathf.Cos(vRad);
                    Vector3 localDir = new Vector3(
                        Mathf.Sin(hRad) * cosV,
                        Mathf.Sin(vRad),
                        Mathf.Cos(hRad) * cosV
                    ).Normalized();
                    
                    Vector3 globalDir = globalBasis * localDir;
                    
                    // Repulsion inversely proportional to distance
                    float repulsionMagnitude = 1.0f - (distance / ObstacleWarningRange);
                    _obstacleRepulsionVector -= globalDir * repulsionMagnitude;
                }
                idx++;
            }
        }
        
        // Normalize and store
        if (_obstacleRepulsionVector.Length() > 0.01f)
        {
            _obstacleRepulsionVector = _obstacleRepulsionVector.Normalized();
        }
    }
    
    /// <summary>
    /// Compute repulsion vector from nearby drones
    /// </summary>
    private void ComputeDroneRepulsion()
    {
        _droneRepulsionVector = Vector3.Zero;
        _minDroneDistance = float.MaxValue;
        
        Vector3 myPos = _drone.GlobalPosition;
        
        foreach (var neighbor in _nearbyDrones)
        {
            if (neighbor == null || !IsInstanceValid(neighbor) || neighbor == _drone) continue;
            
            Vector3 toMe = myPos - neighbor.GlobalPosition;
            float dist = toMe.Length();
            
            if (dist < _minDroneDistance)
            {
                _minDroneDistance = dist;
            }
            
            if (dist < DroneProximityWarningRange && dist > 0.01f)
            {
                // Repulsion inversely proportional to distance
                float repulsionMagnitude = 1.0f - (dist / DroneProximityWarningRange);
                _droneRepulsionVector += toMe.Normalized() * repulsionMagnitude;
            }
        }
        
        // Normalize
        if (_droneRepulsionVector.Length() > 0.01f)
        {
            _droneRepulsionVector = _droneRepulsionVector.Normalized();
        }
        
        // Default value if no neighbors
        if (_minDroneDistance == float.MaxValue)
        {
            _minDroneDistance = DroneProximityWarningRange;
        }
    }
    
    /// <summary>
    /// Compute boundary avoidance velocity
    /// </summary>
    private Vector3 ComputeBoundaryAvoidance()
    {
        Vector3 avoidance = Vector3.Zero;
        Vector3 pos = _drone.GlobalPosition;
        
        float margin = 500.0f;  // 500m boundary margin for 30km world
        float halfX = WorldSizeX * 0.5f;
        float halfZ = WorldSizeZ * 0.5f;
        
        // Left boundary
        float distLeft = pos.X + halfX;
        if (distLeft < margin)
        {
            avoidance.X += (margin - distLeft) / margin * 2.0f;
        }
        
        // Right boundary
        float distRight = halfX - pos.X;
        if (distRight < margin)
        {
            avoidance.X -= (margin - distRight) / margin * 2.0f;
        }
        
        // Back boundary
        float distBack = pos.Z + halfZ;
        if (distBack < margin)
        {
            avoidance.Z += (margin - distBack) / margin * 2.0f;
        }
        
        // Front boundary
        float distFront = halfZ - pos.Z;
        if (distFront < margin)
        {
            avoidance.Z -= (margin - distFront) / margin * 2.0f;
        }
        
        // Floor
        if (pos.Y < 2.0f)
        {
            avoidance.Y += (2.0f - pos.Y) * 2.0f;
        }
        
        // Ceiling
        if (pos.Y > WorldSizeY - 5.0f)
        {
            avoidance.Y -= (pos.Y - (WorldSizeY - 5.0f)) * 2.0f;
        }
        
        return avoidance;
    }
    
    private void UpdateCollisionState()
    {
        // Check obstacle collision via lidar
        _collisionObstacle = _minLidarDistance < CollisionThreshold;
        
        // Check drone-drone collision
        _collisionDrone = false;
        foreach (var neighbor in _nearbyDrones)
        {
            if (neighbor == null || !IsInstanceValid(neighbor) || neighbor == _drone) continue;
            
            float dist = _drone.GlobalPosition.DistanceTo(neighbor.GlobalPosition);
            if (dist < DroneCollisionRange)
            {
                _collisionDrone = true;
                break;
            }
        }
        
        // Check boundary violation
        Vector3 pos = _drone.GlobalPosition;
        float bvMargin = 100.0f;  // 100m for boundary violation detection
        _boundaryViolation = 
            pos.X < -WorldSizeX/2 + bvMargin ||
            pos.X > WorldSizeX/2 - bvMargin ||
            pos.Z < -WorldSizeZ/2 + bvMargin ||
            pos.Z > WorldSizeZ/2 - bvMargin ||
            pos.Y < 1.0f ||
            pos.Y > WorldSizeY - bvMargin;
    }
    
    private void UpdateNeighbors()
    {
        _nearbyDrones.Clear();
        
        var drones = GetTree().GetNodesInGroup("quadrotor");
        foreach (Node node in drones)
        {
            if (node is KinematicQuadrotor drone && drone != _drone)
            {
                float dist = _drone.GlobalPosition.DistanceTo(drone.GlobalPosition);
                if (dist < NeighborDetectionRange)
                {
                    _nearbyDrones.Add(drone);
                }
            }
        }
        
        // Sort by distance
        _nearbyDrones.Sort((a, b) => 
            _drone.GlobalPosition.DistanceTo(a.GlobalPosition)
            .CompareTo(_drone.GlobalPosition.DistanceTo(b.GlobalPosition))
        );
    }
    
    // === CLEANUP ===
    public override void _ExitTree()
    {
        try
        {
            _rng?.Dispose(); _rng = null;
            _positionArray?.Dispose(); _positionArray = null;
            _velocityArray?.Dispose(); _velocityArray = null;
            _lidarArray?.Dispose(); _lidarArray = null;
            _neighborsArray?.Dispose(); _neighborsArray = null;
            _obsDict?.Dispose(); _obsDict = null;
            foreach (var d in _neighborDictPool) { try { d?.Dispose(); } catch { } }
            foreach (var a in _neighborRelPosPool) { try { a?.Dispose(); } catch { } }
            foreach (var a in _neighborRelVelPool) { try { a?.Dispose(); } catch { } }
            _neighborDictPool.Clear();
            _neighborRelPosPool.Clear();
            _neighborRelVelPool.Clear();
        }
        catch (Exception) { }
        base._ExitTree();
    }

    // === PUBLIC GETTERS ===
    public bool IsCollidingObstacle() => _collisionObstacle;
    public bool IsCollidingDrone() => _collisionDrone;
    public bool IsBoundaryViolation() => _boundaryViolation;
    public float GetMinLidarDistance()
    {
        if (float.IsNaN(_minLidarDistance) || float.IsInfinity(_minLidarDistance) || _minLidarDistance < 0f)
        {
            return _lidarSensor?.MaxRange ?? 10.0f;
        }
        return _minLidarDistance;
    }

    public float GetMinDroneDistance()
    {
        if (float.IsNaN(_minDroneDistance) || float.IsInfinity(_minDroneDistance) || _minDroneDistance < 0f)
        {
            return DroneProximityWarningRange;
        }
        return _minDroneDistance;
    }
    public Vector3 GetVelocityBias() => _velocityBias;
    public KinematicQuadrotor GetDrone() => _drone;
}
