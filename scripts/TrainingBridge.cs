using Godot;
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;

/// <summary>
/// Step-Gated Training Bridge for Godot <-> Python PPO Training
///
/// PROTOCOL (Step-Gated / Semi-Synchronous):
/// 1. Godot runs physics at PhysicsHz with Engine.TimeScale = ClockSpeed
///    → ClockSpeed=5 means physics processes 5× faster than wall time
/// 2. Every ActionRepeat ticks, Godot SENDS observations and PAUSES
///    (no more ticks are counted until Python replies with actions)
/// 3. Python receives observations, computes reward/actions, replies
/// 4. On receiving ACTIONS, Godot resumes tick counting
///
/// Step-gating guarantees:
/// - Correct obs↔action temporal alignment (no stale observations)
/// - At most 1 observation in-flight at any time (no UDP buffer pileup)
/// - ClockSpeed=5 → physics ticks 5× faster → genuine ~5× training speedup
///   (minus fixed Python compute overhead)
///
/// Between RL steps, Engine.TimeScale lets physics ticks process faster,
/// directly reducing the wall-time cost of ActionRepeat non-communication ticks.
///
/// RESET handled via simple request/ack:
/// Python sends RESET → Godot resets world → stabilizes → sends initial observations
/// </summary>
public partial class TrainingBridge : Node
{
    // === CONFIGURATION ===
    [ExportGroup("Network Settings")]
    [Export] public string TrainerHost = "10.0.0.2";
    [Export] public string LocalBindAddress = "10.0.0.1";
    [Export] public int TrainerPort = 9876;
    [Export] public float ReceiveTimeoutSec = 10.0f;
    [Export] public float HandshakeTimeoutSec = 60.0f;
    [Export] public int SendTimeoutMs = 3000;

    [ExportGroup("Training Settings")]
    [Export] public bool EnableDebugLogging = false;

    // === STATE ===
    private SwarmController _swarmController;
    private UdpClient _udpClient;
    private IPEndPoint _trainerEndpoint;
    private bool _boundToLocalAddress = false;
    private bool _connected = false;
    private bool _trainingActive = false;
    private uint _stepCounter = 0;
    private int _episodeCounter = 0;
    private float _episodeTime = 0f;

    // Reset control
    private bool _resetRequested = false;
    private bool _isResetting = false;
    private bool _waitingForDroneStabilization = false;
    private float _resetElapsedSim = 0f;
    private const float DRONE_STABILIZATION_TIME = 0.5f;

    // Step-gating: after sending observations, pause until Python replies with actions.
    // Prevents observation pileup and ensures correct obs↔action temporal alignment.
    private bool _waitingForActions = false;
    // While waiting for actions, Engine.TimeScale is reduced to near-zero to:
    // 1. Prevent drone drift (physics barely advances)
    // 2. Save CPU (no wasted physics ticks)
    // Message polling moves to _Process (frame callback, unaffected by TimeScale).
    private const float WAIT_TIMESCALE = 0.01f;
    // Async action repeat: send observations every _actionRepeat ticks
    private int _actionRepeat = 1;
    private int _physicsTicksSinceComm = 0;

    // Timing instrumentation
    private float _simTimeAccumulator = 0f;
    private float _wallTimeStart = 0f;
    private float _lastTimingLogSec = 0f;

    // Message buffers
    private byte[] _receiveBuffer = new byte[65536];

    public override void _Ready()
    {
        GD.Print("\n╔════════════════════════════════════════════════════════════╗");
        GD.Print("║   STEP-GATED TRAINING BRIDGE - SEMI-SYNCHRONOUS MODE    ║");
        GD.Print("╚════════════════════════════════════════════════════════════╝");

        _swarmController = FindSwarmController();
        if (_swarmController == null)
        {
            GD.PrintErr("[Bridge] ERROR: SwarmController not found!");
            SetPhysicsProcess(false);
            return;
        }

        // Environment overrides
        string envTrainerHost = System.Environment.GetEnvironmentVariable("PPO_TRAINER_HOST");
        if (!string.IsNullOrEmpty(envTrainerHost))
        {
            TrainerHost = envTrainerHost;
            GD.Print($"[Bridge] PPO_TRAINER_HOST override: {TrainerHost}");
        }

        string envLocalBind = System.Environment.GetEnvironmentVariable("PPO_LOCAL_BIND_ADDR");
        if (!string.IsNullOrEmpty(envLocalBind))
        {
            LocalBindAddress = envLocalBind;
            GD.Print($"[Bridge] PPO_LOCAL_BIND_ADDR override: {LocalBindAddress}");
        }

        string envPort = System.Environment.GetEnvironmentVariable("PPO_TRAINER_PORT");
        if (!string.IsNullOrEmpty(envPort) && int.TryParse(envPort, out int parsedPort))
        {
            TrainerPort = parsedPort;
            GD.Print($"[Bridge] PPO_TRAINER_PORT override: {TrainerPort}");
        }

        // LTE topology detection
        bool networkTopologyPresent = File.Exists("/var/run/netns/godot") && File.Exists("/var/run/netns/trainer");
        if (networkTopologyPresent)
        {
            if (string.IsNullOrEmpty(envTrainerHost) && TrainerHost != "10.0.0.2")
            {
                GD.PushWarning($"[Bridge] LTE topology detected — forcing TrainerHost=10.0.0.2");
                TrainerHost = "10.0.0.2";
            }
            if (string.IsNullOrEmpty(envLocalBind) && LocalBindAddress != "10.0.0.1")
            {
                GD.PushWarning("[Bridge] LTE topology detected — defaulting LocalBindAddress=10.0.0.1");
                LocalBindAddress = "10.0.0.1";
            }
        }
        else
        {
            if ((TrainerHost == "127.0.0.1" || TrainerHost == "localhost") && File.Exists("/var/run/netns/trainer"))
            {
                TrainerHost = "10.0.0.2";
            }
            if ((LocalBindAddress == "127.0.0.1" || LocalBindAddress == "localhost") && File.Exists("/var/run/netns/godot"))
            {
                LocalBindAddress = "10.0.0.1";
            }
        }

        // Load and apply simulation settings
        SimSettings.Load();
        SimSettings.ApplyEngineSettings();  // sets PhysicsTicksPerSecond = PhysicsHz × ClockSpeed

        _actionRepeat = SimSettings.ActionRepeat;
        _physicsTicksSinceComm = _actionRepeat - 1; // communicate on first tick

        // NOTE: Do NOT re-set Engine.PhysicsTicksPerSecond here — ApplyEngineSettings()
        // already applied the accelerated rate (PhysicsHz × ClockSpeed). Overriding with
        // EffectivePhysicsTicks (= PhysicsHz only) would undo the speedup.

        GD.Print($"[Bridge] Physics={Engine.PhysicsTicksPerSecond} Hz  ActionRepeat={_actionRepeat}  ControlHz={SimSettings.EffectiveControlHz:F1}  RlDt={SimSettings.RlStepDeltaSeconds:F4}s  ClockSpeed={SimSettings.ClockSpeed}x  TimeScale={Engine.TimeScale}");

        // Initialize UDP client with NON-BLOCKING receive
        try
        {
            _udpClient = new UdpClient(AddressFamily.InterNetwork);

            _boundToLocalAddress = false;
            if (!string.IsNullOrEmpty(LocalBindAddress))
            {
                const int bindAttempts = 6;
                const int bindDelayMs = 500;
                for (int attempt = 1; attempt <= bindAttempts; attempt++)
                {
                    try
                    {
                        var localEp = new IPEndPoint(IPAddress.Parse(LocalBindAddress), 0);
                        _udpClient.Client.Bind(localEp);
                        _boundToLocalAddress = true;
                        GD.Print($"[Bridge] Bound to {LocalBindAddress} (attempt {attempt})");
                        break;
                    }
                    catch (Exception ex)
                    {
                        if (attempt == bindAttempts)
                            GD.PrintErr($"[Bridge] Bind failed for {LocalBindAddress}: {ex.Message}");
                        else
                            System.Threading.Thread.Sleep(bindDelayMs);
                    }
                }
            }

            // NON-BLOCKING: Set very short timeout for polling in _PhysicsProcess
            _udpClient.Client.ReceiveTimeout = 1; // 1ms — effectively non-blocking
            _udpClient.Client.SendTimeout = SendTimeoutMs;
            _udpClient.Client.Blocking = false;

            try
            {
                _udpClient.Client.ReceiveBufferSize = SimSettings.UdpBufferSize;
                _udpClient.Client.SendBufferSize = SimSettings.UdpBufferSize;
            }
            catch (Exception) { }

            _trainerEndpoint = new IPEndPoint(IPAddress.Parse(TrainerHost), TrainerPort);
            GD.Print($"[Bridge] Connecting to trainer at {TrainerHost}:{TrainerPort}...");

            CallDeferred(nameof(PerformHandshake));
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Bridge] UDP init failed: {ex.Message}");
            SetPhysicsProcess(false);
        }
    }

    private SwarmController FindSwarmController()
    {
        foreach (Node n in GetTree().Root.GetChildren())
        {
            if (n is SwarmController sc) return sc;
            var found = n.FindChild("SwarmController", recursive: true, owned: false);
            if (found is SwarmController scChild) return scChild;
        }
        var grouped = GetTree().GetNodesInGroup("swarm_controller");
        if (grouped.Count > 0 && grouped[0] is SwarmController scg)
            return scg;
        return null;
    }

    private void PerformHandshake()
    {
        GD.Print("[Bridge] Sending handshake to Python trainer...");

        var agents = _swarmController.GetAgents();
        var handshake = new Dictionary<string, object>
        {
            ["type"] = "HANDSHAKE",
            ["num_agents"] = agents.Count,
            ["obs_dim"] = SwarmAgent.OBSERVATION_DIM,
            ["action_dim"] = 3,
            ["dt"] = SimSettings.RlStepDeltaSeconds,
            ["action_repeat"] = _actionRepeat,
            ["clock_speed"] = SimSettings.ClockSpeed,
            ["physics_hz"] = SimSettings.PhysicsHz,
            ["async_mode"] = true,
            ["version"] = "3.0"
        };

        try
        {
            // Retry bind if needed
            if (!string.IsNullOrEmpty(LocalBindAddress) && !_boundToLocalAddress)
            {
                const int extraAttempts = 4;
                const int extraDelayMs = 500;
                for (int a = 1; a <= extraAttempts; a++)
                {
                    try
                    {
                        var localEp = new IPEndPoint(IPAddress.Parse(LocalBindAddress), 0);
                        _udpClient.Client.Bind(localEp);
                        _boundToLocalAddress = true;
                        break;
                    }
                    catch (Exception)
                    {
                        if (a < extraAttempts) System.Threading.Thread.Sleep(extraDelayMs);
                    }
                }
            }

            // Handshake uses BLOCKING mode temporarily
            _udpClient.Client.Blocking = true;
            const float HANDSHAKE_RETRY_SEC = 3.0f;
            int retryTimeoutMs = (int)(HANDSHAKE_RETRY_SEC * 1000);
            float deadline = Time.GetTicksMsec() / 1000.0f + HandshakeTimeoutSec;
            int attempt = 0;
            bool handshakeAcked = false;

            GD.Print($"[Bridge] Waiting for trainer (timeout: {HandshakeTimeoutSec}s)...");

            while (Time.GetTicksMsec() / 1000.0f < deadline)
            {
                attempt++;
                GD.Print($"[Bridge] Handshake attempt #{attempt} -> {TrainerHost}:{TrainerPort}");
                try { SendMessage(handshake); } catch (Exception sendEx) { GD.PrintErr($"[Bridge] Handshake send error: {sendEx.Message}"); }

                _udpClient.Client.ReceiveTimeout = retryTimeoutMs;
                var response = ReceiveMessageBlocking();

                if (response.HasValue && response.Value.TryGetProperty("type", out var typeElem)
                    && typeElem.GetString() == "HANDSHAKE_ACK")
                {
                    _connected = true;
                    _trainingActive = true;
                    // Wait for Python to send RESET before entering the physics
                    // loop.  Without this, the bridge would send a pre-reset
                    // observation after ActionRepeat ticks that sits in the UDP
                    // buffer and desynchronises the obs↔action protocol.
                    _waitingForActions = true;
                    Engine.TimeScale = WAIT_TIMESCALE;  // Freeze physics until RESET

                    // Switch to NON-BLOCKING mode for async operation
                    _udpClient.Client.Blocking = false;
                    _udpClient.Client.ReceiveTimeout = 1;

                    _wallTimeStart = Time.GetTicksMsec() / 1000.0f;
                    _simTimeAccumulator = 0f;

                    GD.Print("╔════════════════════════════════════════════════════════════╗");
                    GD.Print("║   CONNECTED - STEP-GATED SEMI-SYNC MODE ACTIVE          ║");
                    GD.Print($"║   ClockSpeed={SimSettings.ClockSpeed}x  TimeScale={Engine.TimeScale}              ║");
                    GD.Print("╚════════════════════════════════════════════════════════════╝");
                    GD.Print("CONNECTED TO PYTHON TRAINER - TRAINING ACTIVE");
                    handshakeAcked = true;
                    break;
                }
            }

            if (!handshakeAcked)
            {
                GD.PrintErr($"[Bridge] Handshake timed out after {HandshakeTimeoutSec}s ({attempt} attempts).");
                SetPhysicsProcess(false);
            }
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Bridge] Handshake failed: {ex.Message}");
            SetPhysicsProcess(false);
        }
    }

    /// <summary>
    /// Frame callback — runs every rendered frame (independent of Engine.TimeScale).
    /// Used to poll for incoming messages when physics is frozen during step-gate wait.
    /// </summary>
    public override void _Process(double delta)
    {
        if (!_trainingActive) return;
        if (_waitingForActions)
        {
            PollIncomingMessages();
        }
    }

    /// <summary>
    /// Step-gated physics loop.
    ///
    /// 1. Poll for incoming messages (non-blocking) — receive actions, resets, etc.
    /// 2. If waiting for Python to reply with actions, skip tick counting.
    ///    During this wait, Engine.TimeScale is reduced to near-zero so physics
    ///    barely advances — prevents drone position drift and saves CPU.
    /// 3. At ActionRepeat intervals: send observations and PAUSE until actions arrive.
    ///
    /// This guarantees correct obs↔action temporal alignment for RL while
    /// still allowing Engine.TimeScale to speed up the physics ticks between
    /// communication points.
    /// </summary>
    public override void _PhysicsProcess(double delta)
    {
        if (!_trainingActive) return;

        float dt = (float)delta;
        // Only accumulate sim-time when NOT frozen (waiting for actions).
        // During the wait, TimeScale ≈ 0 so delta is tiny — but skip entirely
        // to avoid counting frozen drift time in episode/sim accumulators.
        if (!_waitingForActions)
        {
            _episodeTime += dt;
            _simTimeAccumulator += dt;
        }

        // === STEP 1: NON-BLOCKING POLL for incoming messages ===
        PollIncomingMessages();

        // Handle reset progress
        if (_isResetting)
        {
            HandleResetProgress(dt);
            return;
        }

        if (_resetRequested)
        {
            BeginReset();
            _resetRequested = false;
            return;
        }

        // === STEP 2: Wait for Python's actions before counting towards next step ===
        if (_waitingForActions)
            return;

        // === STEP 3: ACTION REPEAT — send observations every N ticks ===
        _physicsTicksSinceComm++;
        if (_physicsTicksSinceComm >= _actionRepeat)
        {
            _physicsTicksSinceComm = 0;

            try
            {
                var observations = CollectObservations();
                SendObservations(observations);
                _stepCounter++;
                _waitingForActions = true;
                // Freeze physics while waiting for Python: prevents drone drift
                // and wasted CPU. _Process still polls for messages at frame rate.
                Engine.TimeScale = WAIT_TIMESCALE;
            }
            catch (Exception ex)
            {
                LogTimestamp($"Error sending observations: {ex.Message}");
            }
        }

        // === STEP 4: Periodic timing verification ===
        float wallNow = Time.GetTicksMsec() / 1000.0f;
        float wallElapsed = wallNow - _wallTimeStart;
        if (wallElapsed - _lastTimingLogSec >= 10.0f && wallElapsed > 1.0f)
        {
            _lastTimingLogSec = wallElapsed;
            float actualSpeedup = _simTimeAccumulator / Math.Max(0.001f, wallElapsed);
            GD.Print($"[Bridge] TIMING: wall={wallElapsed:F1}s  sim={_simTimeAccumulator:F1}s  speedup={actualSpeedup:F2}x (target={SimSettings.ClockSpeed}x)  steps={_stepCounter}  ep={_episodeCounter}");
        }
    }

    /// <summary>
    /// Non-blocking poll: drain all pending UDP messages.
    /// Applies actions immediately when received.
    /// </summary>
    private void PollIncomingMessages()
    {
        // Process up to 10 messages per tick to avoid starvation
        for (int i = 0; i < 10; i++)
        {
            try
            {
                if (_udpClient.Available <= 0)
                    return;

                IPEndPoint remoteEp = null;
                byte[] data = _udpClient.Receive(ref remoteEp);
                string json = Encoding.UTF8.GetString(data);

                using (JsonDocument doc = JsonDocument.Parse(json))
                {
                    var msg = doc.RootElement.Clone();
                    ProcessTrainerResponse(msg);
                }
            }
            catch (SocketException)
            {
                return; // No data available
            }
            catch (Exception ex)
            {
                if (EnableDebugLogging)
                    LogTimestamp($"Poll error: {ex.Message}");
                return;
            }
        }
    }

    private void BeginReset()
    {
        _isResetting = true;
        _resetElapsedSim = 0f;
        _waitingForActions = false;
        // Restore full physics speed for reset stabilization.
        Engine.TimeScale = Math.Max(0.1f, SimSettings.ClockSpeed);

        LogTimestamp($"========== EPISODE {_episodeCounter} RESET BEGIN ==========");

        try { _swarmController.CurrentEpisode = _episodeCounter; }
        catch (Exception) { }
        _swarmController.ResetDrones();

        _episodeTime = 0f;
        _stepCounter = 0;
        // Reset to 0 so the full ActionRepeat ticks run before the next
        // observation send.  The old value (_actionRepeat - 1) caused a
        // double-send: HandleResetProgress sends reset obs, then the very
        // next tick also triggered an obs send — desynchronising the
        // Python obs↔action protocol.
        _physicsTicksSinceComm = 0;

        foreach (var agent in _swarmController.GetAgents())
        {
            agent.SetVelocityBias(Vector3.Zero);
        }

        _waitingForDroneStabilization = true;
        LogTimestamp($"World reinitialized. Waiting {DRONE_STABILIZATION_TIME}s sim-time for stabilization...");
    }

    private void HandleResetProgress(float delta)
    {
        if (!_waitingForDroneStabilization) return;

        // Accumulate sim-time (not wall-time!) so that high TimeScale
        // completes stabilization proportionally faster.
        _resetElapsedSim += delta;

        if (_resetElapsedSim >= DRONE_STABILIZATION_TIME)
        {
            _waitingForDroneStabilization = false;
            _isResetting = false;

            LogTimestamp($"Drones stabilized after {_resetElapsedSim:F2}s sim-time");

            try
            {
                var observations = CollectObservations();
                for (int sendAttempt = 0; sendAttempt < 3; sendAttempt++)
                {
                    try { SendObservations(observations); break; }
                    catch (Exception retryEx)
                    {
                        LogTimestamp($"Reset obs send attempt {sendAttempt + 1} failed: {retryEx.Message}");
                        if (sendAttempt < 2) System.Threading.Thread.Sleep(100);
                    }
                }
                LogTimestamp($"========== EPISODE {_episodeCounter} RESET COMPLETE ==========");
                // After sending reset observations, freeze physics and wait
                // for Python's first action — exactly like the regular obs→action
                // cycle.  This prevents double-observation sends and keeps the
                // obs↔action protocol in lock-step from episode start.
                _waitingForActions = true;
                Engine.TimeScale = WAIT_TIMESCALE;
            }
            catch (Exception ex)
            {
                LogTimestamp($"Failed to send initial observation: {ex.Message}");
                _trainingActive = false;
            }
        }
    }

    private void LogTimestamp(string message)
    {
        string timestamp = DateTime.Now.ToString("HH:mm:ss.fff");
        GD.Print($"[{timestamp}] [Bridge] {message}");
    }

    private List<Dictionary<string, object>> CollectObservations()
    {
        var agents = _swarmController.GetAgents();
        var drones = _swarmController.GetDrones();
        var observations = new List<Dictionary<string, object>>();

        for (int i = 0; i < agents.Count; i++)
        {
            var agent = agents[i];
            var drone = drones[i];
            float[] obsVector = agent.CollectObservation();
            var obsDict = agent.GetObservationDict();

            var agentObs = new Dictionary<string, object>
            {
                ["agent_id"] = agent.AgentId,
                ["observation"] = obsVector,
                ["position"] = new float[] { drone.GlobalPosition.X, drone.GlobalPosition.Y, drone.GlobalPosition.Z },
                ["velocity"] = new float[] { drone.GetVelocity().X, drone.GetVelocity().Y, drone.GetVelocity().Z },
                ["collision_obstacle"] = obsDict.ContainsKey("collision_obstacle") && (bool)obsDict["collision_obstacle"],
                ["collision_drone"] = obsDict.ContainsKey("collision_drone") && (bool)obsDict["collision_drone"],
                ["boundary_violation"] = obsDict.ContainsKey("boundary_violation") && (bool)obsDict["boundary_violation"],
                ["min_lidar_distance"] = obsDict.ContainsKey("min_lidar_distance") ? (float)obsDict["min_lidar_distance"] : 8.0f,
                ["min_drone_distance"] = obsDict.ContainsKey("min_drone_distance") ? (float)obsDict["min_drone_distance"] : 10.0f
            };

            observations.Add(agentObs);
        }

        return observations;
    }

    private void SendObservations(List<Dictionary<string, object>> observations)
    {
        var message = new Dictionary<string, object>
        {
            ["type"] = "OBSERVATIONS",
            ["step"] = _stepCounter,
            ["episode"] = _episodeCounter,
            ["episode_time"] = _episodeTime,
            ["sim_time"] = _simTimeAccumulator,
            ["agents"] = observations
        };

        if (EnableDebugLogging && (_stepCounter % 100 == 0))
        {
            try
            {
                var ids = new System.Collections.Generic.List<int>();
                foreach (var obs in observations)
                {
                    if (obs != null && obs.TryGetValue("agent_id", out var val))
                    {
                        if (val is int ii) ids.Add(ii);
                        else if (val is long l) ids.Add((int)l);
                        else try { ids.Add(Convert.ToInt32(val)); } catch { ids.Add(-1); }
                    }
                    else ids.Add(-1);
                }
                GD.Print($"[Bridge] OBS agent_ids: [{string.Join(",", ids)}]");
            }
            catch (Exception) { }
        }

        SendMessage(message);

        if (EnableDebugLogging && _stepCounter % 100 == 0)
        {
            LogTimestamp($">> OBS sent (step={_stepCounter}, ep={_episodeCounter})");
        }
    }

    private void ProcessTrainerResponse(JsonElement response)
    {
        if (!response.TryGetProperty("type", out var typeElem)) return;

        string msgType = typeElem.GetString();

        switch (msgType)
        {
            case "ACTIONS":
                ApplyActions(response);
                break;

            case "RESET":
                if (response.TryGetProperty("episode", out var epElem))
                    _episodeCounter = epElem.GetInt32();
                // Frontier-guided spawn: Python sends the globally-least-explored sector
                // angle so drones spawn pointed toward unexplored territory.
                if (response.TryGetProperty("spawn_angle_hint", out var angleElem))
                    _swarmController.PreferredSpawnAngle = angleElem.GetSingle();
                // Active-region spawn clamps (curriculum stage 10/20/30 km).
                // When present, SwarmController restricts spawn positions to
                // |x|<=half_x, |z|<=half_z (metres) centred at world origin.
                if (response.TryGetProperty("spawn_region_half_x", out var halfXElem))
                    _swarmController.SpawnRegionHalfX = halfXElem.GetSingle();
                else
                    _swarmController.SpawnRegionHalfX = -1.0f;  // sentinel: use full world
                if (response.TryGetProperty("spawn_region_half_z", out var halfZElem))
                    _swarmController.SpawnRegionHalfZ = halfZElem.GetSingle();
                else
                    _swarmController.SpawnRegionHalfZ = -1.0f;
                LogTimestamp($"<< RESET received for episode {_episodeCounter}");
                _resetRequested = true;
                break;

            case "TERMINATE":
                LogTimestamp("Trainer requested termination");
                _trainingActive = false;
                GetTree().Quit();
                break;

            case "PING":
                try
                {
                    var pong = new Dictionary<string, object>
                    {
                        ["type"] = "PONG",
                        ["ts"] = Time.GetTicksMsec() / 1000.0,
                        ["step"] = _stepCounter,
                        ["episode"] = _episodeCounter
                    };
                    SendMessage(pong);
                }
                catch (Exception) { }
                break;

            case "HANDSHAKE_ACK":
                break; // Late ACK, ignore

            default:
                if (EnableDebugLogging)
                    LogTimestamp($"Unknown message type: {msgType}");
                break;
        }
    }

    private void ApplyActions(JsonElement response)
    {
        // Resume tick counting — Python has replied.
        _waitingForActions = false;
        // Restore full physics speed now that we have actions to execute.
        Engine.TimeScale = Math.Max(0.1f, SimSettings.ClockSpeed);

        // === Hierarchical SAR (waypoint) mode ===
        // When the trainer sends {"mode": "waypoints", "paths": [...]} instead
        // of {"actions": [...]}, we feed each drone a Python-planned waypoint
        // path and switch SwarmAgent into waypoint mode.  Legacy
        // dense-reward training continues to use "actions".
        if (response.TryGetProperty("mode", out var modeElem) &&
            modeElem.ValueKind == JsonValueKind.String &&
            modeElem.GetString() == "waypoints")
        {
            if (!response.TryGetProperty("paths", out var pathsElem) ||
                pathsElem.ValueKind != JsonValueKind.Array)
            {
                GD.PrintErr("[Bridge] waypoints mode missing 'paths' array");
                return;
            }
            var agents = _swarmController.GetAgents();
            int idx = 0;
            float defaultAlt = -1f;
            if (response.TryGetProperty("altitude", out var altElem) &&
                altElem.ValueKind == JsonValueKind.Number)
                defaultAlt = (float)altElem.GetDouble();

            foreach (var pathElem in pathsElem.EnumerateArray())
            {
                if (idx >= agents.Count) break;
                if (pathElem.ValueKind != JsonValueKind.Array)
                {
                    idx++;
                    continue;
                }
                var list = new System.Collections.Generic.List<Vector3>();
                foreach (var wp in pathElem.EnumerateArray())
                {
                    if (wp.ValueKind != JsonValueKind.Array || wp.GetArrayLength() < 2)
                        continue;
                    float wx = (float)wp[0].GetDouble();
                    float wz = (float)wp[1].GetDouble();
                    float wy = (wp.GetArrayLength() >= 3)
                        ? (float)wp[2].GetDouble()
                        : defaultAlt;
                    list.Add(new Vector3(wx, wy, wz));
                }
                agents[idx].SetWaypointPath(list.ToArray(), defaultAlt);
                idx++;
            }
            return;
        }

        if (!response.TryGetProperty("actions", out var actionsElem))
        {
            GD.PrintErr("[Bridge] ACTIONS missing 'actions' field");
            return;
        }

        var agents = _swarmController.GetAgents();
        int actionIdx = 0;

        foreach (var agentActions in actionsElem.EnumerateArray())
        {
            if (actionIdx >= agents.Count) break;

            if (agentActions.ValueKind == JsonValueKind.Array && agentActions.GetArrayLength() >= 3)
            {
                float vx = (float)agentActions[0].GetDouble();
                float vy = (float)agentActions[1].GetDouble();
                float vz = (float)agentActions[2].GetDouble();

                agents[actionIdx].SetVelocityBias(new Vector3(vx, vy, vz));

                if (EnableDebugLogging && _stepCounter % 100 == 0)
                    LogTimestamp($"  Agent {actionIdx}: bias=({vx:F2}, {vy:F2}, {vz:F2})");
            }
            actionIdx++;
        }

        // Process optional metrics
        if (response.TryGetProperty("metrics", out var metricsElem))
        {
            if (metricsElem.TryGetProperty("coverage_ratio", out var coverageElem) &&
                coverageElem.ValueKind == JsonValueKind.Number)
            {
                float coverageRatio = (float)coverageElem.GetDouble();
                foreach (var agent in agents)
                    agent.UpdateCoverageRatio(coverageRatio);
            }

            if (metricsElem.TryGetProperty("agent_new_cells", out var newCellsElem) &&
                newCellsElem.ValueKind == JsonValueKind.Array)
            {
                int idx = 0;
                foreach (var cellElem in newCellsElem.EnumerateArray())
                {
                    if (idx >= agents.Count) break;
                    if (cellElem.ValueKind == JsonValueKind.Number)
                    {
                        int count = cellElem.GetInt32();
                        if (count > 0) agents[idx].NotifyNewCells(count);
                    }
                    idx++;
                }
            }

            if (metricsElem.TryGetProperty("assigned_quadrants", out var quadrantsElem) &&
                quadrantsElem.ValueKind == JsonValueKind.Array)
            {
                var quadrants = new List<int>();
                foreach (var qElem in quadrantsElem.EnumerateArray())
                {
                    if (qElem.ValueKind == JsonValueKind.Number)
                        quadrants.Add(qElem.GetInt32());
                }
                if (quadrants.Count > 0)
                    _swarmController.SetAssignedQuadrants(quadrants);
            }

            // Python-truth metrics
            int pyVictimsFound = -1, pyVictimsTotal = -1, pyEpisodeId = _episodeCounter;
            float pyCoverageEpisode = -1f, pyCoverageGlobal = -1f;
            bool pySuccess = false;

            if (metricsElem.TryGetProperty("victims_found", out var vf) && vf.ValueKind == JsonValueKind.Number)
                pyVictimsFound = vf.GetInt32();
            if (metricsElem.TryGetProperty("num_victims_total", out var vt) && vt.ValueKind == JsonValueKind.Number)
                pyVictimsTotal = vt.GetInt32();
            if (metricsElem.TryGetProperty("coverage_ratio", out var ce) && ce.ValueKind == JsonValueKind.Number)
                pyCoverageEpisode = (float)ce.GetDouble();
            if (metricsElem.TryGetProperty("global_coverage", out var cg) && cg.ValueKind == JsonValueKind.Number)
                pyCoverageGlobal = (float)cg.GetDouble();
            if (metricsElem.TryGetProperty("success", out var succ))
            {
                if (succ.ValueKind == JsonValueKind.True) pySuccess = true;
            }
            if (metricsElem.TryGetProperty("episode_id", out var ep) && ep.ValueKind == JsonValueKind.Number)
                pyEpisodeId = ep.GetInt32();

            if (pyVictimsFound >= 0 && pyVictimsTotal >= 0)
            {
                _swarmController.UpdatePythonMetrics(
                    pyVictimsFound, pyVictimsTotal, pyCoverageEpisode,
                    pyCoverageGlobal, pySuccess, pyEpisodeId, (int)_stepCounter
                );
            }
        }
    }

    private void SendMessage(Dictionary<string, object> message)
    {
        string json = JsonSerializer.Serialize(message, new JsonSerializerOptions { WriteIndented = false });
        byte[] data = Encoding.UTF8.GetBytes(json);

        try
        {
            _udpClient.Send(data, data.Length, _trainerEndpoint);
        }
        catch (Exception ex)
        {
            if (ex is SocketException se)
                GD.PrintErr($"[Bridge] Send failed: {se.Message} (SocketError: {se.SocketErrorCode})");
            else
                GD.PrintErr($"[Bridge] Send failed: {ex.Message}");

            // Fallback: fresh UDP client
            try
            {
                var udp4 = new UdpClient(AddressFamily.InterNetwork);
                udp4.Client.ReceiveTimeout = 1;
                udp4.Client.SendTimeout = SendTimeoutMs;
                udp4.Client.Blocking = false;
                udp4.Send(data, data.Length, _trainerEndpoint);
                try { _udpClient.Close(); } catch { }
                _udpClient = udp4;
            }
            catch (Exception ex2)
            {
                GD.PrintErr($"[Bridge] Fallback send also failed: {ex2.Message}");
            }
        }
    }

    /// <summary>Blocking receive used only during handshake.</summary>
    private JsonElement? ReceiveMessageBlocking()
    {
        try
        {
            IPEndPoint remoteEp = null;
            byte[] data = _udpClient.Receive(ref remoteEp);
            string json = Encoding.UTF8.GetString(data);
            using (JsonDocument doc = JsonDocument.Parse(json))
            {
                return doc.RootElement.Clone();
            }
        }
        catch (SocketException) { return null; }
        catch (Exception ex)
        {
            GD.PrintErr($"[Bridge] Receive error: {ex.Message}");
            return null;
        }
    }

    public override void _ExitTree()
    {
        if (_udpClient != null)
        {
            try
            {
                var terminate = new Dictionary<string, object>
                {
                    ["type"] = "GODOT_EXIT",
                    ["step"] = _stepCounter,
                    ["episode"] = _episodeCounter
                };
                _udpClient.Client.Blocking = true;
                _udpClient.Client.SendTimeout = 1000;
                SendMessage(terminate);
            }
            catch { }

            _udpClient.Close();
            _udpClient.Dispose();
        }
        GD.Print("[Bridge] Bridge closed");
    }
}
    
