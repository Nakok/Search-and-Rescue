using Godot;
using System;
using System.Collections.Generic;

/// <summary>
/// LidarSensor - Lightweight multi-ray distance sensor for obstacle detection
/// Uses PhysicsRayQueryParameters3D for efficient distance measurements
/// Designed for RL observation space (PPO training)
/// </summary>
public partial class LidarSensor : Node3D
{
    // === SENSOR CONFIGURATION ===
    [ExportGroup("Sensor Configuration")]
    [Export] public int HorizontalRays = 12;           // Number of rays in horizontal plane
    [Export] public float HorizontalFOV = 360f;        // Field of view in degrees (360 = full circle)
    [Export] public int VerticalLayers = 3;            // Number of vertical scanning layers
    [Export] public float VerticalAngleRange = 30f;    // Vertical angle range (+/- degrees from horizontal)
    [Export] public float MaxRange = 500f;              // Maximum detection range in meters (scaled for 30km world)
    [Export] public uint CollisionMask = 1;            // Physics collision mask to detect
    
    [ExportGroup("Performance")]
    [Export] public bool EnableVisualization = false;  // Show debug rays (expensive)
    [Export] public float UpdateInterval = 0.0f;       // Seconds between scans (0 = every frame)
    
    [ExportGroup("Advanced")]
    [Export] public bool NormalizeOutput = true;       // Normalize distances to [0,1]
    [Export] public bool ExcludeParent = true;         // Exclude parent body from raycasts

    // === INTERNAL STATE ===
    private float[] _lastScan;
    private int _totalRays;
    private float _updateTimer = 0f;
    private PhysicsDirectSpaceState3D _spaceState;
    private PhysicsRayQueryParameters3D _rayQueryParams = null; // reusable query to avoid allocations
    private Godot.Collections.Array<Rid> _excludeRids = new Godot.Collections.Array<Rid>();
    private bool _initialized = false;
    
    // Precomputed ray directions for performance
    private Vector3[] _rayDirections;

    public override void _Ready()
    {
        _totalRays = HorizontalRays * VerticalLayers;
        _lastScan = new float[_totalRays];
        
        // Initialize all readings to max range
        for (int i = 0; i < _totalRays; i++)
        {
            _lastScan[i] = NormalizeOutput ? 1f : MaxRange;
        }
        
        // Build exclusion list
        SetupExclusions();
        
        // Precompute ray directions
        PrecomputeRayDirections();
        
        // create a single reusable query parameters instance to avoid per-ray allocations
        _rayQueryParams = new PhysicsRayQueryParameters3D();

        // Apply LiDAR update interval from SimSettings (reduces raycast frequency for performance)
        SimSettings.Load();
        if (SimSettings.LidarUpdateInterval > 0f)
        {
            UpdateInterval = SimSettings.LidarUpdateInterval;
        }

        _initialized = true;
        
        GD.Print($"\n=== LidarSensor Initialized ===");
        GD.Print($"  Total rays: {_totalRays} ({HorizontalRays}h × {VerticalLayers}v)");
        GD.Print($"  Max range: {MaxRange}m");
        GD.Print($"  Update interval: {UpdateInterval:F2}s");
        GD.Print($"  FOV: {HorizontalFOV}° horizontal, ±{VerticalAngleRange}° vertical");
    }

    private void SetupExclusions()
    {
        _excludeRids.Clear();
        
        if (ExcludeParent)
        {
            // Exclude parent CharacterBody3D or RigidBody3D
            Node parent = GetParent();
            if (parent is CollisionObject3D collisionParent)
            {
                _excludeRids.Add(collisionParent.GetRid());
            }
        }
    }

    private void PrecomputeRayDirections()
    {
        _rayDirections = new Vector3[_totalRays];
        int idx = 0;
        
        for (int v = 0; v < VerticalLayers; v++)
        {
            // Calculate vertical angle for this layer
            float verticalAngle = 0f;
            if (VerticalLayers > 1)
            {
                float t = v / (float)(VerticalLayers - 1); // 0 to 1
                verticalAngle = Mathf.Lerp(-VerticalAngleRange, VerticalAngleRange, t);
            }
            
            for (int h = 0; h < HorizontalRays; h++)
            {
                // Calculate horizontal angle
                float horizontalAngle = (h / (float)HorizontalRays) * HorizontalFOV;
                
                // Convert to radians
                float hRad = Mathf.DegToRad(horizontalAngle);
                float vRad = Mathf.DegToRad(verticalAngle);
                
                // Create direction vector
                // Horizontal rotation around Y axis, then vertical pitch
                float cosV = Mathf.Cos(vRad);
                Vector3 direction = new Vector3(
                    Mathf.Sin(hRad) * cosV,
                    Mathf.Sin(vRad),
                    Mathf.Cos(hRad) * cosV
                );
                
                _rayDirections[idx++] = direction.Normalized();
            }
        }
    }

    public override void _PhysicsProcess(double delta)
    {
        if (!_initialized) return;
        
        // Rate limiting
        if (UpdateInterval > 0f)
        {
            _updateTimer += (float)delta;
            if (_updateTimer < UpdateInterval)
            {
                return;
            }
            _updateTimer = 0f;
        }
        
        // Get space state
        var world = GetWorld3D();
        if (world == null) return;
        
        _spaceState = world.DirectSpaceState;
        if (_spaceState == null) return;
        
        // Perform scan
        PerformScan();
    }

    private void PerformScan()
    {
        Vector3 origin = GlobalPosition;
        Basis globalBasis = GlobalBasis;
        
        for (int i = 0; i < _totalRays; i++)
        {
            // Transform ray direction to global space
            Vector3 localDir = _rayDirections[i];
            Vector3 globalDir = globalBasis * localDir;
            Vector3 target = origin + globalDir * MaxRange;
            
            // Setup reusable query parameters (update fields, avoid allocations)
            _rayQueryParams.From = origin;
            _rayQueryParams.To = target;
            _rayQueryParams.CollisionMask = CollisionMask;
            _rayQueryParams.Exclude = _excludeRids;

            // Perform raycast
            var result = _spaceState.IntersectRay(_rayQueryParams);
            
            float distance;
            if (result.Count > 0)
            {
                Vector3 hitPos = (Vector3)result["position"];
                distance = origin.DistanceTo(hitPos);
                
                // Visualization
                if (EnableVisualization)
                {
                    DebugDrawRay(origin, hitPos, Colors.Red);
                }
            }
            else
            {
                distance = MaxRange;
                
                // Visualization
                if (EnableVisualization)
                {
                    DebugDrawRay(origin, target, Colors.Green);
                }
            }
            
            // Dispose the result dictionary to avoid leaked Godot RefCounted objects
            result.Dispose();
            
            // Store normalized or raw distance
            _lastScan[i] = NormalizeOutput ? (distance / MaxRange) : distance;
        }
    }

    /// <summary>
    /// Get the most recent scan data
    /// Returns: float array of normalized distances (0=collision, 1=max range)
    /// </summary>
    public float[] GetScan()
    {
        return _lastScan;
    }

    /// <summary>
    /// Get scan data as a copy (safe for external modification)
    /// </summary>
    public float[] GetScanCopy()
    {
        float[] copy = new float[_lastScan.Length];
        Array.Copy(_lastScan, copy, _lastScan.Length);
        return copy;
    }

    public override void _ExitTree()
    {
        // Dispose reusable Godot objects to avoid engine warnings on shutdown
        try
        {
            if (_rayQueryParams != null)
            {
                _rayQueryParams.Dispose();
                _rayQueryParams = null;
            }
            if (_excludeRids != null)
            {
                _excludeRids.Clear();
                _excludeRids = null;
            }
        }
        catch (Exception) { }

        base._ExitTree();
    }

    /// <summary>
    /// Get the minimum detected distance across all rays
    /// </summary>
    public float GetMinDistance()
    {
        float min = float.MaxValue;
        for (int i = 0; i < _lastScan.Length; i++)
        {
            float distance = NormalizeOutput ? (_lastScan[i] * MaxRange) : _lastScan[i];
            if (distance < min)
            {
                min = distance;
            }
        }
        return min;
    }

    /// <summary>
    /// Get the direction of the nearest obstacle
    /// Returns: normalized direction vector, or Vector3.Zero if no obstacles
    /// </summary>
    public Vector3 GetNearestObstacleDirection()
    {
        float minDist = float.MaxValue;
        int minIdx = -1;
        
        for (int i = 0; i < _lastScan.Length; i++)
        {
            float distance = NormalizeOutput ? (_lastScan[i] * MaxRange) : _lastScan[i];
            if (distance < minDist)
            {
                minDist = distance;
                minIdx = i;
            }
        }
        
        if (minIdx >= 0 && minDist < MaxRange)
        {
            return GlobalBasis * _rayDirections[minIdx];
        }
        
        return Vector3.Zero;
    }

    /// <summary>
    /// Check if any obstacle is detected within the specified range
    /// </summary>
    public bool IsObstacleInRange(float range)
    {
        for (int i = 0; i < _lastScan.Length; i++)
        {
            float distance = NormalizeOutput ? (_lastScan[i] * MaxRange) : _lastScan[i];
            if (distance < range)
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Get count of rays that detected obstacles within range
    /// </summary>
    public int GetObstacleRayCount(float range)
    {
        int count = 0;
        for (int i = 0; i < _lastScan.Length; i++)
        {
            float distance = NormalizeOutput ? (_lastScan[i] * MaxRange) : _lastScan[i];
            if (distance < range)
            {
                count++;
            }
        }
        return count;
    }

    /// <summary>
    /// Add a RID to the exclusion list (e.g., other drones)
    /// </summary>
    public void AddExclusion(Rid rid)
    {
        if (!_excludeRids.Contains(rid))
        {
            _excludeRids.Add(rid);
        }
    }

    /// <summary>
    /// Remove a RID from the exclusion list
    /// </summary>
    public void RemoveExclusion(Rid rid)
    {
        _excludeRids.Remove(rid);
    }

    /// <summary>
    /// Clear all dynamic exclusions (keeps parent if ExcludeParent is true)
    /// </summary>
    public void ClearDynamicExclusions()
    {
        SetupExclusions();
    }

    private void DebugDrawRay(Vector3 from, Vector3 to, Color color)
    {
        // Simple immediate-mode debug line (Godot 4 style)
        // Note: For production, use ImmediateMesh or DebugDraw3D addon
        // This is a placeholder - actual implementation would need ImmediateMesh
        // or a debug drawing service
    }

    /// <summary>
    /// Get total number of rays in this sensor
    /// </summary>
    public int GetRayCount()
    {
        return _totalRays;
    }

    /// <summary>
    /// Get sensor configuration as string (useful for debugging)
    /// </summary>
    public string GetConfigString()
    {
        return $"Lidar({HorizontalRays}×{VerticalLayers} rays, {MaxRange}m, {HorizontalFOV}° FOV)";
    }
}
