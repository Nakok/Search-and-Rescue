using Godot;
using System;
using System.Collections.Generic;
using System.Linq;

/// <summary>
/// SwarmController - Manages the drone swarm for PPO training
/// 
/// This replaces FormationFlightManager for training mode.
/// Responsibilities:
/// 1. Initialize drones with SwarmAgents
/// 2. Coordinate with TrainingBridge
/// 3. Manage episode resets
/// 4. Spawn and track victims
/// </summary>
public partial class SwarmController : Node
{
    // === CONFIGURATION ===
    [ExportGroup("Swarm Settings")]
    [Export] public int NumDrones = 3;
    [Export] public float SpawnAltitude = 10.0f;
    [Export] public float SpawnSpread = 50.0f;
    [Export] public float MinDroneSeparation = 35.0f;
    [Export] public bool UseQuadrantSpawns = true;
    [Export] public float QuadrantSpawnRadius = 60.0f;
    [Export] public float QuadrantSpawnJitter = 6.0f;
    [Export] public bool UseExternalAssignments = true;
    [Export] public float ExternalAssignmentHoldSec = 30.0f;
    [Export] public float TerritoryCycleIntervalSec = 45.0f;
    
    [ExportGroup("Victim Settings")]
    [Export] public int NumVictims = 5;
    [Export] public float VictimDetectionRange = 5.0f;
    [Export] public bool SpawnVictimMarkers = true;

    // Easy-mode (curriculum) settings
    [Export] public int InitialEasyVictims = 1;
    [Export] public float EasySpawnRadius = 15.0f;
    [Export] public int EasyModeEpisodes = 100;
    [Export] public float EasyVictimDetectionRange = 15.0f;

    // Track current episode (set by TrainingBridge before reset)
    public int CurrentEpisode { get; set; } = 0;

    // Territory cycling state
    private float _territoryCycleTimer = 0f;
    private int _currentCyclePhase = 0;
    private List<int> _territoryQuadrants = new List<int>(); // Agent ID -> quadrant (0-3)
    private bool _externalAssignmentsActive = false;
    private float _externalAssignmentTimer = 0f;
    private float _episodeSpawnAngleOffset = 0f; // Random angular offset for this episode's spawns

    // Preferred spawn angle hint from Python (frontier-guided). -1 = fully random.
    // Set by TrainingBridge after receiving spawn_angle_hint in RESET message.
    public float PreferredSpawnAngle = -1.0f;

    // Active-region spawn clamps (metres, centred at world origin). -1 = use full world.
    // Populated by TrainingBridge from the RESET message when the curriculum
    // restricts spawns to the current stage's active region (10/20/30 km).
    public float SpawnRegionHalfX = -1.0f;
    public float SpawnRegionHalfZ = -1.0f;

    // Total drones in scene BEFORE PPO_NUM_DRONES filtering (for global spawn calculation)
    private int _totalSceneDrones = 3;
    
    [ExportGroup("World Bounds")]
    [Export] public float WorldBoundsX = 15000.0f;
    [Export] public float WorldBoundsZ = 15000.0f;
    [Export] public float SpawnMargin = 15.0f;
    
    [ExportGroup("Debug")]
    [Export] public bool ShowDebugInfo = true;
    [Export] public float DebugUpdateInterval = 1.0f;
    [Export] public float ControlFrequencyHz = 100.0f;
    
    // === STATE ===
    private List<KinematicQuadrotor> _drones = new List<KinematicQuadrotor>();
    private List<SwarmAgent> _agents = new List<SwarmAgent>();
    private List<Vector3> _victimPositions = new List<Vector3>();

    // Agent ID offset when running multiple Godot processes (PPO_AGENT_OFFSET)
    private int _agentOffset = 0;
    private List<bool> _victimsFound = new List<bool>();
    private List<Node3D> _victimMarkers = new List<Node3D>();

    // Authoritative task metrics received from Python via TrainingBridge.
    private bool _hasPythonMetrics = false;
    private int _pythonVictimsFound = 0;
    private int _pythonVictimsTotal = 0;
    private float _pythonCoverageEpisode = 0f;
    private float _pythonCoverageGlobal = 0f;
    private bool _pythonSuccess = false;
    private int _pythonEpisodeId = 0;
    private int _pythonStep = 0;
    
    // TrainingBridge removed for local training with SB3
    private RandomNumberGenerator _rng = new RandomNumberGenerator();
    private float _debugTimer = 0f;
    
    private bool _initialized = false;
    
    public override void _Ready()
    {
        _rng.Randomize();
        // Use physics tick rate configured by SimSettings/TrainingBridge.
        // Do not override here, to keep Python-Godot lockstep timing consistent.
        ControlFrequencyHz = Engine.PhysicsTicksPerSecond;
        
        GD.Print("\n╔════════════════════════════════════════════════════════╗");
        GD.Print("║         SWARM CONTROLLER INITIALIZED           ║");
        GD.Print("╚════════════════════════════════════════════════════════╝");

        // Environment overrides for running multiple Godot instances (one agent per process)
        string envNum = System.Environment.GetEnvironmentVariable("PPO_NUM_DRONES");
        if (!string.IsNullOrEmpty(envNum) && int.TryParse(envNum, out int parsedNum))
        {
            NumDrones = parsedNum;
            GD.Print($"[SwarmController] PPO_NUM_DRONES override: {NumDrones}");
        }

        string envOffset = System.Environment.GetEnvironmentVariable("PPO_AGENT_OFFSET");
        if (!string.IsNullOrEmpty(envOffset) && int.TryParse(envOffset, out int parsedOffset))
        {
            _agentOffset = parsedOffset;
            GD.Print($"[SwarmController] PPO_AGENT_OFFSET override: {_agentOffset}");
        }

        AddToGroup("swarm_controller");
        
        CallDeferred(nameof(Initialize));
    }
    
    private void Initialize()
    {
        // Load simulation settings (idempotent)
        SimSettings.Load();

        // Override victim detection parameters from settings.json
        VictimDetectionRange = SimSettings.VictimDetectionRange;
        EasyModeEpisodes = SimSettings.EasyModeEpisodes;
        EasyVictimDetectionRange = SimSettings.EasyVictimDetectionRange;
        EasySpawnRadius = SimSettings.EasySpawnRadius;
        ShowDebugInfo = SimSettings.EnableGodotDebugLog;

        GD.Print($"[SwarmController] Victim detection: range={VictimDetectionRange}m  easyRange={EasyVictimDetectionRange}m  easySpawnR={EasySpawnRadius}m  easyEps={EasyModeEpisodes}");

        // Find drones
        FindDrones();
        
        // Attach SwarmAgents to drones
        AttachAgents();
        
        // TrainingBridge intentionally removed; training runs locally in Python
        
        // Spawn victims
        SpawnVictims();

        // Initialize territory quadrants
        InitializeTerritories();
        
        _initialized = true;
        
        GD.Print($"\n✓ Swarm Controller ready with {_drones.Count} drones and {_victimPositions.Count} victims");
    }

    private void InitializeTerritories()
    {
        _territoryQuadrants.Clear();

        // In single-drone-per-process mode, assign territory based on global offset
        if (NumDrones == 1 && _totalSceneDrones > 1)
        {
            // Use agentOffset to assign a unique quadrant per agent
            _territoryQuadrants.Add(_agentOffset % 4);
            GD.Print($"  Territory for agent {_agentOffset}: quadrant {_agentOffset % 4}");
        }
        else if (_drones.Count == 3)
        {
            _territoryQuadrants.Add(0);
            _territoryQuadrants.Add(1);
            _territoryQuadrants.Add(3);
        }
        else
        {
            for (int i = 0; i < _drones.Count; i++)
            {
                _territoryQuadrants.Add(i % 4); // Assign quadrants cyclically (0-3)
            }
        }
    }
    
    private void FindDrones()
    {
        _drones.Clear();
        
        var droneNodes = GetTree().GetNodesInGroup("quadrotor");
        foreach (Node node in droneNodes)
        {
            if (node is KinematicQuadrotor drone)
            {
                _drones.Add(drone);
                GD.Print($"  Found drone: {drone.Name}");
            }
        }

        // Keep deterministic ordering for offset-based per-process runs.
        _drones = _drones.OrderBy(d => d.Name.ToString()).ToList();

        // Record total scene drones BEFORE filtering for global offset-based spawning
        _totalSceneDrones = _drones.Count;
        GD.Print($"  Total scene drones (pre-filter): {_totalSceneDrones}");

        // In one-agent-per-process mode (godot.sh sets PPO_NUM_DRONES=1),
        // bind this process to exactly one drone by PPO_AGENT_OFFSET.
        if (NumDrones == 1 && _drones.Count > 1)
        {
            int selected = Mathf.Clamp(_agentOffset, 0, _drones.Count - 1);
            var selectedDrone = _drones[selected];
            _drones = new List<KinematicQuadrotor> { selectedDrone };
            GD.Print($"  Single-agent mode: selected drone {selectedDrone.Name} for offset {_agentOffset} (of {_totalSceneDrones} total)");
        }
        
        if (_drones.Count == 0)
        {
            GD.PrintErr("SwarmController: No drones found!");
        }
    }
    
    private void AttachAgents()
    {
        _agents.Clear();

        // Only attach up to the configured number of drones (supports PPO_NUM_DRONES override)
        int attachCount = Math.Min(_drones.Count, NumDrones);

        for (int i = 0; i < attachCount; i++)
        {
            var drone = _drones[i];

            // Local agent id within this Godot instance -> global id = local + _agentOffset
            int globalAgentId = i + _agentOffset;

            // Check if SwarmAgent already exists
            var existingAgent = drone.GetNodeOrNull<SwarmAgent>("SwarmAgent");
            if (existingAgent != null)
            {
                existingAgent.AgentId = globalAgentId;
                _agents.Add(existingAgent);
                continue;
            }

            // Create new SwarmAgent
            var agent = new SwarmAgent();
            agent.Name = "SwarmAgent";
            agent.AgentId = globalAgentId;
            drone.AddChild(agent);
            _agents.Add(agent);

            GD.Print($"  Created SwarmAgent for {drone.Name} (global id={globalAgentId})");
        }
    }
    
    // TrainingBridge setup removed
    
    private void SpawnVictims()
    {
        // Clear existing
        foreach (var marker in _victimMarkers)
        {
            if (IsInstanceValid(marker))
            {
                marker.QueueFree();
            }
        }
        _victimMarkers.Clear();
        _victimPositions.Clear();
        _victimsFound.Clear();
        
        // Spawn new victims
        for (int i = 0; i < NumVictims; i++)
        {
            Vector3 pos;

            // If in easy-mode early episodes, spawn some victims near drone starting positions
            if (CurrentEpisode > 0 && CurrentEpisode <= EasyModeEpisodes && i < InitialEasyVictims && _drones.Count > 0)
            {
                // Choose a drone to base this victim near (cycle through drones)
                int droneIdx = i % _drones.Count;
                Vector3 basePos = _drones[droneIdx].GlobalPosition;

                float rx = _rng.RandfRange(-EasySpawnRadius, EasySpawnRadius);
                float rz = _rng.RandfRange(-EasySpawnRadius, EasySpawnRadius);
                pos = new Vector3(basePos.X + rx, 0.5f, basePos.Z + rz);
            }
            else
            {
                float x = _rng.RandfRange(-WorldBoundsX + SpawnMargin, WorldBoundsX - SpawnMargin);
                float z = _rng.RandfRange(-WorldBoundsZ + SpawnMargin, WorldBoundsZ - SpawnMargin);
                float y = 0.5f;  // Ground level
                pos = new Vector3(x, y, z);
            }

            _victimPositions.Add(pos);
            _victimsFound.Add(false);
            
            if (SpawnVictimMarkers)
            {
                CreateVictimMarker(pos, i);
                // Make marker more visible in easy mode
                if (CurrentEpisode > 0 && CurrentEpisode <= EasyModeEpisodes)
                {
                    var mesh = _victimMarkers[_victimMarkers.Count - 1]?.GetNodeOrNull<MeshInstance3D>("Mesh");
                    var light = _victimMarkers[_victimMarkers.Count - 1]?.GetNodeOrNull<OmniLight3D>("OmniLight3D");
                    if (light != null)
                    {
                        light.OmniRange = Mathf.Max(light.OmniRange, 6.0f);
                        light.LightEnergy = 2.0f;
                    }
                }
            }
        }
        
        GD.Print($"  Spawned {NumVictims} victims");
    }
    
    private void CreateVictimMarker(Vector3 position, int index)
    {
        var marker = new Node3D();
        marker.Name = $"Victim_{index}";
        marker.Position = position;
        
        // Create visual (red sphere)
        var mesh = new MeshInstance3D();
        var sphere = new SphereMesh();
        sphere.Radius = 0.5f;
        sphere.Height = 1.0f;
        mesh.Mesh = sphere;
        
        var material = new StandardMaterial3D();
        material.AlbedoColor = new Color(1, 0.2f, 0.2f);
        material.EmissionEnabled = true;
        material.Emission = new Color(1, 0.2f, 0.2f);
        material.EmissionEnergyMultiplier = 2.0f;
        mesh.MaterialOverride = material;
        
        marker.AddChild(mesh);
        
        // Add pulsing light
        var light = new OmniLight3D();
        light.LightColor = new Color(1, 0, 0);
        light.LightEnergy = 1.0f;
        light.OmniRange = 3.0f;
        marker.AddChild(light);
        
        GetParent().AddChild(marker);
        _victimMarkers.Add(marker);
    }
    
    public override void _PhysicsProcess(double delta)
    {
        if (!_initialized) return;
        
        float dt = (float)delta;
        
        // Check victim detection
        CheckVictimDetection();

        // Territory cycling (swap quadrants periodically)
        _territoryCycleTimer += dt;
        _externalAssignmentTimer = Mathf.Max(0f, _externalAssignmentTimer - dt);
        if (_externalAssignmentTimer <= 0f)
        {
            _externalAssignmentsActive = false;
        }

        if (!_externalAssignmentsActive && _territoryCycleTimer >= TerritoryCycleIntervalSec)
        {
            CycleTerritories();
            _territoryCycleTimer = 0f;
        }

        // Notify agents of their assigned quadrant
        for (int i = 0; i < _agents.Count; i++)
        {
            if (i < _territoryQuadrants.Count && IsInstanceValid(_agents[i]))
            {
                _agents[i].SetAssignedQuadrant(_territoryQuadrants[i]);
            }
        }
        
        // Debug logging
        if (ShowDebugInfo)
        {
            _debugTimer += dt;
            if (_debugTimer >= DebugUpdateInterval)
            {
                _debugTimer = 0f;
                LogDebugInfo();
            }
        }
    }

    private void CycleTerritories()
    {
        if (_externalAssignmentsActive)
        {
            return;
        }
        // Rotate quadrant assignments
        _currentCyclePhase = (_currentCyclePhase + 1) % 4;
        for (int i = 0; i < _territoryQuadrants.Count; i++)
        {
            _territoryQuadrants[i] = (i + _currentCyclePhase) % 4;
        }
        GD.Print($"🔄 Territory cycle: phase {_currentCyclePhase}");
    }
    
    private void CheckVictimDetection()
    {
        float detectionRange = VictimDetectionRange;
        if (CurrentEpisode > 0 && CurrentEpisode <= EasyModeEpisodes)
        {
            detectionRange = EasyVictimDetectionRange;
        }

        for (int vi = 0; vi < _victimPositions.Count; vi++)
        {
            if (_victimsFound[vi]) continue;
            
            foreach (var drone in _drones)
            {
                if (drone == null || !IsInstanceValid(drone)) continue;
                
                float dist = drone.GlobalPosition.DistanceTo(_victimPositions[vi]);
                if (dist < detectionRange)
                {
                    _victimsFound[vi] = true;
                    
                    // Update marker
                    if (vi < _victimMarkers.Count && IsInstanceValid(_victimMarkers[vi]))
                    {
                        var mesh = _victimMarkers[vi].GetNodeOrNull<MeshInstance3D>("Mesh");
                        if (mesh != null && mesh.MaterialOverride is StandardMaterial3D mat)
                        {
                            mat.AlbedoColor = new Color(0.2f, 1.0f, 0.2f);
                            mat.Emission = new Color(0.2f, 1.0f, 0.2f);
                        }
                    }
                    
                    GD.Print($"🎯 Victim {vi} found by {drone.Name}!");
                    break;
                }
            }
        }
    }
    
    private void LogDebugInfo()
    {
        int foundCount = 0;
        foreach (bool found in _victimsFound)
        {
            if (found) foundCount++;
        }

        // Prefer Python-truth metrics when available (authoritative RL source).
        int shownFound = _hasPythonMetrics ? _pythonVictimsFound : foundCount;
        int shownTotal = _hasPythonMetrics ? _pythonVictimsTotal : _victimPositions.Count;
        string metricSource = _hasPythonMetrics ? "python" : "godot-local";

        GD.Print("\n== SWARM STATUS ==");
        GD.Print($"victims {shownFound}/{shownTotal} | source={metricSource} | ep={_pythonEpisodeId} step={_pythonStep} | success={_pythonSuccess} | cov(ep/glob)={_pythonCoverageEpisode:F4}/{_pythonCoverageGlobal:F4} | drones {_drones.Count} | Hz {(int)Engine.PhysicsTicksPerSecond}");

        for (int i = 0; i < _drones.Count; i++)
        {
            var drone = _drones[i];
            if (drone == null || !IsInstanceValid(drone)) continue;

            Vector3 pos = drone.GlobalPosition;
            Vector3 vel = drone.GetVelocity();
            var agent = i < _agents.Count ? _agents[i] : null;
            float minLidar = 10.0f;
            float minDrone = MinDroneSeparation;
            if (agent != null && IsInstanceValid(agent))
            {
                minLidar = agent.GetMinLidarDistance();
                minDrone = agent.GetMinDroneDistance();
            }

            if (float.IsNaN(minLidar) || float.IsInfinity(minLidar) || minLidar < 0f)
            {
                minLidar = 10.0f;
            }
            if (float.IsNaN(minDrone) || float.IsInfinity(minDrone) || minDrone < 0f)
            {
                minDrone = MinDroneSeparation;
            }
            Vector3 bias = agent != null ? agent.GetVelocityBias() : Vector3.Zero;

            float biasMag = bias.Length();
            GD.Print($"[#{i}] pos({pos.X,6:F1},{pos.Y,5:F1},{pos.Z,6:F1}) " +
                     $"vel({vel.X,5:F1},{vel.Y,5:F1},{vel.Z,5:F1}) " +
                     $"bias({bias.X,5:F2},{bias.Y,5:F2},{bias.Z,5:F2}) mag:{biasMag,5:F2} " +
                     $"minLiDAR:{minLidar,5:F2}m minDrone:{minDrone,5:F2}m");
        }
    }

    public void UpdatePythonMetrics(
        int victimsFound,
        int victimsTotal,
        float coverageEpisode,
        float coverageGlobal,
        bool success,
        int episodeId,
        int step)
    {
        _hasPythonMetrics = true;
        _pythonVictimsFound = Math.Max(0, victimsFound);
        _pythonVictimsTotal = Math.Max(0, victimsTotal);
        _pythonCoverageEpisode = Math.Max(0f, coverageEpisode);
        _pythonCoverageGlobal = Math.Max(0f, coverageGlobal);
        _pythonSuccess = success;
        _pythonEpisodeId = episodeId;
        _pythonStep = step;
    }

    private Vector3 GetQuadrantBase(int quadrant, float radius)
    {
        int q = ((quadrant % 4) + 4) % 4;
        float x = (q == 0 || q == 2) ? -radius : radius;
        float z = (q == 0 || q == 1) ? -radius : radius;
        return new Vector3(x, SpawnAltitude, z);
    }

    private Vector3 ComputeQuadrantSpawn(int agentIndex, float halfX, float halfZ)
    {
        int quadrant = agentIndex % 4;
        if (_territoryQuadrants.Count > agentIndex)
        {
            quadrant = _territoryQuadrants[agentIndex];
        }

        float maxRadius = Mathf.Min(halfX, halfZ) - SpawnMargin;
        float radius = Mathf.Clamp(QuadrantSpawnRadius, 10.0f, Mathf.Max(10.0f, maxRadius));
        Vector3 basePos = GetQuadrantBase(quadrant, radius);

        float rx = _rng.RandfRange(-QuadrantSpawnJitter, QuadrantSpawnJitter);
        float rz = _rng.RandfRange(-QuadrantSpawnJitter, QuadrantSpawnJitter);

        float x = Mathf.Clamp(basePos.X + rx, -halfX + SpawnMargin, halfX - SpawnMargin);
        float z = Mathf.Clamp(basePos.Z + rz, -halfZ + SpawnMargin, halfZ - SpawnMargin);
        return new Vector3(x, SpawnAltitude, z);
    }

    private List<Vector3> ComputeTriadSpawns(float halfX, float halfZ)
    {
        var spawns = new List<Vector3>();
        float radius = Mathf.Min(halfX, halfZ) - SpawnMargin;
        radius = Mathf.Max(10.0f, radius);

        // Use frontier-guided angle if available, otherwise fully random.
        // ±30° jitter keeps exploration variety while biasing toward unexplored sectors.
        float baseAngle = (PreferredSpawnAngle >= 0f)
            ? PreferredSpawnAngle + _rng.RandfRange(-Mathf.Pi / 6.0f, Mathf.Pi / 6.0f)
            : _rng.Randf() * Mathf.Pi * 2.0f;
        PreferredSpawnAngle = -1.0f;  // consume hint; next episode gets fresh hint from Python
        _episodeSpawnAngleOffset = baseAngle;

        for (int i = 0; i < 3; i++)
        {
            float angle = baseAngle + i * (2.0f * Mathf.Pi / 3.0f); // 120° spacing
            float cx = radius * Mathf.Cos(angle);
            float cz = radius * Mathf.Sin(angle);
            cx = Mathf.Clamp(cx, -halfX + SpawnMargin, halfX - SpawnMargin);
            cz = Mathf.Clamp(cz, -halfZ + SpawnMargin, halfZ - SpawnMargin);
            spawns.Add(new Vector3(cx, SpawnAltitude, cz));
        }

        return spawns;
    }

    /// <summary>
    /// Compute spawn positions for a 6-drone hexagon formation.
    /// Drones are placed at 60° intervals on a large circle at the world periphery.
    /// A frontier-guided base angle biases the hexagon toward unexplored sectors.
    /// </summary>
    private List<Vector3> ComputeHexagonSpawns(float halfX, float halfZ)
    {
        var spawns = new List<Vector3>();
        float radius = Mathf.Min(halfX, halfZ) - SpawnMargin;
        radius = Mathf.Max(10.0f, radius);

        float baseAngle = (PreferredSpawnAngle >= 0f)
            ? PreferredSpawnAngle + _rng.RandfRange(-Mathf.Pi / 6.0f, Mathf.Pi / 6.0f)
            : _rng.Randf() * Mathf.Pi * 2.0f;
        PreferredSpawnAngle = -1.0f;
        _episodeSpawnAngleOffset = baseAngle;

        for (int i = 0; i < 6; i++)
        {
            float angle = baseAngle + i * (Mathf.Pi / 3.0f); // 60° spacing
            float cx = radius * Mathf.Cos(angle);
            float cz = radius * Mathf.Sin(angle);
            cx = Mathf.Clamp(cx, -halfX + SpawnMargin, halfX - SpawnMargin);
            cz = Mathf.Clamp(cz, -halfZ + SpawnMargin, halfZ - SpawnMargin);
            spawns.Add(new Vector3(cx, SpawnAltitude, cz));
        }

        return spawns;
    }
    
    /// <summary>
    /// Reset swarm for new episode
    /// </summary>
    public void ResetSwarm(int seed = -1)
    {
        if (seed >= 0)
        {
            _rng.Seed = (ulong)seed;
        }

        // Randomized spawn within SpawnSpread (XZ plane) while enforcing minimum separation
        List<Vector3> spawnPositions = new List<Vector3>();
        int maxAttempts = 200;
        float halfX = WorldBoundsX * 0.5f;
        float halfZ = WorldBoundsZ * 0.5f;

        // ═══════════════════════════════════════════════════════════════
        // ACTIVE-REGION OVERRIDE (curriculum stage 10/20/30 km).
        // Python sends spawn_region_half_x/z in the RESET message to constrain
        // spawns to the current stage's central box. When set (>0), all
        // subsequent spawn computations use these half-extents instead of
        // the full world. This makes stage-local coverage feasible while
        // the underlying Godot world stays at 30 km for physics consistency.
        // ═══════════════════════════════════════════════════════════════
        if (SpawnRegionHalfX > 0.0f)
            halfX = Mathf.Min(halfX, SpawnRegionHalfX);
        if (SpawnRegionHalfZ > 0.0f)
            halfZ = Mathf.Min(halfZ, SpawnRegionHalfZ);

        // ═══════════════════════════════════════════════════════════════
        // GLOBAL OFFSET-BASED SPAWNING for single-drone-per-process mode
        // Each Godot process runs 1 drone but must spawn at a DISTINCT
        // world position. We use _agentOffset + _totalSceneDrones to
        // compute an evenly-distributed spawn position across the world.
        // ═══════════════════════════════════════════════════════════════
        if (NumDrones == 1 && _drones.Count == 1 && _totalSceneDrones > 1)
        {
            // Distribute agents evenly on a circle at a RANDOM radius and angle each episode.
            // This is the key to world-wide coverage: each episode explores a different
            // angular corridor, so over many episodes the entire 30km×30km world is covered.
            float minRadius = Mathf.Min(halfX, halfZ) * 0.1f;  // 10% = 1500m min
            float maxRadius = Mathf.Min(halfX, halfZ) * 0.85f; // 85% = 12750m max
            float spawnRadius = _rng.RandfRange(minRadius, maxRadius);

            float angleStep = 2.0f * Mathf.Pi / _totalSceneDrones;
            // Random episode base angle (0-360°) so each episode explores a different direction
            float episodeAngleOffset = _rng.Randf() * 2.0f * Mathf.Pi;
            _episodeSpawnAngleOffset = episodeAngleOffset; // Store for bias update below
            float angle = _agentOffset * angleStep + episodeAngleOffset;

            float cx = spawnRadius * Mathf.Cos(angle);
            float cz = spawnRadius * Mathf.Sin(angle);

            // Add jitter (±2000m) for intra-episode variety
            float jitter = 2000.0f;
            cx += _rng.RandfRange(-jitter, jitter);
            cz += _rng.RandfRange(-jitter, jitter);

            cx = Mathf.Clamp(cx, -halfX + SpawnMargin, halfX - SpawnMargin);
            cz = Mathf.Clamp(cz, -halfZ + SpawnMargin, halfZ - SpawnMargin);

            spawnPositions.Add(new Vector3(cx, SpawnAltitude, cz));
            GD.Print($"🛰️  Global spawn: agent {_agentOffset}/{_totalSceneDrones} → ({cx:F0}, {SpawnAltitude}, {cz:F0}) [radius={spawnRadius:F0}m, angle={Mathf.RadToDeg(angle):F0}°]");
        }
        else if (_drones.Count == 3)
        {
            spawnPositions = ComputeTriadSpawns(halfX, halfZ);
        }

        for (int i = 0; i < _drones.Count; i++)
        {
            if (i < spawnPositions.Count)
            {
                continue;
            }

            Vector3 pos = Vector3.Zero;
            bool placed = false;

            if (UseQuadrantSpawns && _territoryQuadrants.Count >= _drones.Count)
            {
                for (int attempt = 0; attempt < maxAttempts; attempt++)
                {
                    Vector3 candidate = ComputeQuadrantSpawn(i, halfX, halfZ);
                    bool ok = true;
                    foreach (var p in spawnPositions)
                    {
                        if (p.DistanceTo(candidate) < MinDroneSeparation)
                        {
                            ok = false;
                            break;
                        }
                    }

                    if (ok)
                    {
                        pos = candidate;
                        placed = true;
                        break;
                    }
                }
            }

            for (int attempt = 0; attempt < maxAttempts && !placed; attempt++)
            {
                float rx = _rng.RandfRange(-SpawnSpread, SpawnSpread);
                float rz = _rng.RandfRange(-SpawnSpread, SpawnSpread);

                // Clamp to world bounds
                rx = Mathf.Clamp(rx, -halfX + SpawnMargin, halfX - SpawnMargin);
                rz = Mathf.Clamp(rz, -halfZ + SpawnMargin, halfZ - SpawnMargin);

                Vector3 candidate = new Vector3(rx, SpawnAltitude, rz);

                bool ok = true;
                foreach (var p in spawnPositions)
                {
                    if (p.DistanceTo(candidate) < MinDroneSeparation)
                    {
                        ok = false;
                        break;
                    }
                }

                if (ok)
                {
                    pos = candidate;
                    placed = true;
                    break;
                }
            }

            if (!placed)
            {
                // Fallback: place in a line to guarantee distinct positions
                float xOffset = (i - _drones.Count / 2.0f) * SpawnSpread;
                pos = new Vector3(xOffset, SpawnAltitude, 0);
            }

            spawnPositions.Add(pos);
        }

        // Assign spawn positions and reset motion
        for (int i = 0; i < _drones.Count; i++)
        {
            if (_drones[i] == null || !IsInstanceValid(_drones[i])) continue;

            _drones[i].GlobalPosition = spawnPositions[i];
            _drones[i].SetDesiredVelocity(Vector3.Zero);
            _drones[i].RotationDegrees = Vector3.Zero;
        }

        if (ShowDebugInfo)
        {
            for (int i = 0; i < spawnPositions.Count; i++)
            {
                GD.Print($"🛰️  Spawn[{i}] = {spawnPositions[i]}");
            }
        }

        // Respawn victims
        SpawnVictims();

        // Set agent baseline bias direction to align with spawn direction for outward exploration.
        // Each episode, agents are spawned at a random angle; setting bias in that direction
        // ensures they move outward from spawn, covering new world territory each episode.
        float angleStep2Pi = 2.0f * Mathf.Pi / Mathf.Max(1, _totalSceneDrones);
        for (int i = 0; i < _agents.Count; i++)
        {
            if (_agents[i] == null || !IsInstanceValid(_agents[i])) continue;
            // Agent i's spawn angle (outward direction from world center)
            float agentSpawnAngle = _agents[i].AgentId * angleStep2Pi + _episodeSpawnAngleOffset;
            float agentSpawnAngleDeg = Mathf.RadToDeg(agentSpawnAngle);
            _agents[i].CallDeferred("SetBiasDirection", agentSpawnAngleDeg);
        }
    }

    public void SetAssignedQuadrants(List<int> quadrants)
    {
        if (quadrants == null || quadrants.Count == 0) return;

        _territoryQuadrants.Clear();
        for (int i = 0; i < _drones.Count; i++)
        {
            int q = quadrants[i % quadrants.Count];
            _territoryQuadrants.Add(((q % 4) + 4) % 4);
        }

        _externalAssignmentsActive = UseExternalAssignments;
        _externalAssignmentTimer = UseExternalAssignments ? ExternalAssignmentHoldSec : 0f;

        GD.Print($"🧭 External territory assignment applied: [{string.Join(",", _territoryQuadrants)}]");
    }
    
    /// <summary>
    /// Reset drones to starting positions (called by TrainingBridge)
    /// </summary>
    public void ResetDrones()
    {
        ResetSwarm();
    }
    
    // === PUBLIC GETTERS ===
    
    public List<KinematicQuadrotor> GetDrones() => _drones;
    public List<SwarmAgent> GetAgents() => _agents;
    public List<Vector3> GetVictimPositions() => _victimPositions;
    public List<bool> GetVictimsFound() => _victimsFound;
    public int GetFoundVictimCount()
    {
        int count = 0;
        foreach (bool found in _victimsFound)
        {
            if (found) count++;
        }
        return count;
    }
    
    public bool AllVictimsFound()
    {
        foreach (bool found in _victimsFound)
        {
            if (!found) return false;
        }
        return _victimsFound.Count > 0;
    }

    public override void _ExitTree()
    {
        try { _rng?.Dispose(); _rng = null; } catch (System.Exception) { }
        base._ExitTree();
    }
}
