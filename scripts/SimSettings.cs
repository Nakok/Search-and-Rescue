using Godot;
using System;
using System.IO;
using System.Text.Json;

/// <summary>
/// Loads config/settings.json and applies simulation speed, physics ticks,
/// performance, and logging settings across the Godot engine.
///
/// ClockSpeed is an AirSim-style wall-clock multiplier:
///   ClockSpeed=5 → Engine.TimeScale=5 → sim runs 5× faster than real time.
///   Physics stays at PhysicsHz but ticks process 5× faster in wall time.
///
/// ActionRepeat controls how many physics ticks pass between RL communications.
/// These are independent knobs:
///   ClockSpeed  → how fast sim runs (wall clock)
///   ActionRepeat → how many ticks between comms (sim time granularity)
///
/// Communication is ASYNCHRONOUS — Godot never blocks on Python responses.
/// </summary>
public static class SimSettings
{
    // ── Speed ────────────────────────────────────────────────────────────
    public static float ClockSpeed { get; private set; } = 1.0f;
    public static int   PhysicsHz  { get; private set; } = 100;
    public static int   ActionRepeatSetting { get; private set; } = 5;
    public static int   MaxFps     { get; private set; } = 0;
    public static bool  Headless   { get; private set; } = true;

    // ── Training ─────────────────────────────────────────────────────────
    public static int   TotalTimesteps    { get; private set; } = 50000;
    public static int   BatchSize         { get; private set; } = 0;
    public static bool  SkipRewardTuning  { get; private set; } = true;

    // ── Environment ──────────────────────────────────────────────────────
    public static float VictimDetectionRange      { get; private set; } = 500f;
    public static int   EasyModeEpisodes          { get; private set; } = 50;
    public static float EasyVictimDetectionRange   { get; private set; } = 1500f;
    public static float EasySpawnRadius            { get; private set; } = 3000f;

    // ── Performance ──────────────────────────────────────────────────────
    public static float LidarUpdateInterval { get; private set; } = 0.2f;
    public static bool  ReduceObstacles     { get; private set; } = true;
    public static int   ObstacleCount       { get; private set; } = 10;
    public static int   UdpBufferSize       { get; private set; } = 131072;
    public static float ReceiveTimeoutSec   { get; private set; } = 5.0f;

    // ── Logging ──────────────────────────────────────────────────────────
    public static bool  EnablePcapCapture     { get; private set; } = false;
    public static bool  EnableStepMetrics     { get; private set; } = false;
    public static bool  EnableGodotDebugLog   { get; private set; } = false;
    public static int   MetricsFlushInterval  { get; private set; } = 500;

    // ── Derived timing (computed once at Load) ───────────────────────────
    /// <summary>Physics ticks per second (= PhysicsHz, constant).</summary>
    public static int EffectivePhysicsTicks => Math.Max(1, PhysicsHz);

    /// <summary>Sim-time per physics tick = 1/PhysicsHz.</summary>
    public static float StepDeltaSeconds => 1.0f / Math.Max(1, PhysicsHz);

    /// <summary>Number of physics ticks between RL communications.</summary>
    public static int ActionRepeat => Math.Max(1, ActionRepeatSetting);

    /// <summary>Effective RL control frequency = PhysicsHz / ActionRepeat.</summary>
    public static float EffectiveControlHz => (float)PhysicsHz / ActionRepeat;

    /// <summary>Sim-time per RL step = ActionRepeat / PhysicsHz.</summary>
    public static float RlStepDeltaSeconds => ActionRepeat * StepDeltaSeconds;

    private static bool _loaded = false;

    public static void Load()
    {
        if (_loaded) return;
        _loaded = true;

        string path = Path.Combine(ProjectSettings.GlobalizePath("res://"), "config", "settings.json");
        if (!File.Exists(path))
        {
            GD.Print("[SimSettings] config/settings.json not found — using defaults");
            return;
        }

        try
        {
            string json = File.ReadAllText(path);
            using var doc = JsonDocument.Parse(json, new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
            var root = doc.RootElement;

            // Top-level
            ClockSpeed          = GetFloat(root, "ClockSpeed", ClockSpeed);
            PhysicsHz           = GetInt(root, "PhysicsHz", PhysicsHz);
            ActionRepeatSetting = GetInt(root, "ActionRepeat", ActionRepeatSetting);
            MaxFps              = GetInt(root, "MaxFps", MaxFps);
            Headless            = GetBool(root, "Headless", Headless);

            // Training section
            if (root.TryGetProperty("Training", out var training))
            {
                TotalTimesteps   = GetInt(training, "TotalTimesteps", TotalTimesteps);
                BatchSize        = GetInt(training, "BatchSize", BatchSize);
                SkipRewardTuning = GetBool(training, "SkipRewardTuning", SkipRewardTuning);
            }

            // Environment section
            if (root.TryGetProperty("Environment", out var env))
            {
                VictimDetectionRange    = GetFloat(env, "VictimDetectionRange", VictimDetectionRange);
                EasyModeEpisodes        = GetInt(env, "EasyModeEpisodes", EasyModeEpisodes);
                EasyVictimDetectionRange = GetFloat(env, "EasyVictimDetectionRange", EasyVictimDetectionRange);
                EasySpawnRadius         = GetFloat(env, "EasySpawnRadius", EasySpawnRadius);
            }

            // Performance section
            if (root.TryGetProperty("Performance", out var perf))
            {
                LidarUpdateInterval = GetFloat(perf, "LidarUpdateInterval", LidarUpdateInterval);
                ReduceObstacles     = GetBool(perf, "ReduceObstacles", ReduceObstacles);
                ObstacleCount       = GetInt(perf, "ObstacleCount", ObstacleCount);
                UdpBufferSize       = GetInt(perf, "UdpBufferSize", UdpBufferSize);
                ReceiveTimeoutSec   = GetFloat(perf, "ReceiveTimeoutSec", ReceiveTimeoutSec);
            }

            // Logging section
            if (root.TryGetProperty("Logging", out var log))
            {
                EnablePcapCapture    = GetBool(log, "EnablePcapCapture", EnablePcapCapture);
                EnableStepMetrics    = GetBool(log, "EnableStepMetrics", EnableStepMetrics);
                EnableGodotDebugLog  = GetBool(log, "EnableGodotDebugLog", EnableGodotDebugLog);
                MetricsFlushInterval = GetInt(log, "MetricsFlushInterval", MetricsFlushInterval);
            }

            GD.Print($"[SimSettings] Loaded — ClockSpeed={ClockSpeed}x  PhysicsHz={PhysicsHz}  ActionRepeat={ActionRepeat}  ControlHz={EffectiveControlHz:F1}  RlDt={RlStepDeltaSeconds:F4}s");
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[SimSettings] Failed to parse settings.json: {ex.Message} — using defaults");
        }
    }

    /// <summary>
    /// Apply speed settings to the Godot engine.
    ///
    /// Engine.TimeScale = ClockSpeed so physics processes N× faster in wall
    /// time.  Combined with step-gated communication (Godot pauses after
    /// sending observations until Python replies), this guarantees:
    ///   • ClockSpeed=5 → physics ticks run 5× faster → ~5× training speedup
    ///   • No observation pileup (one obs in flight at a time)
    ///   • Correct obs↔action temporal alignment for RL
    ///
    /// NOTE: We do NOT use max(ClockSpeed, 100) in headless mode.  That would
    /// generate observations far faster than Python can consume, filling the
    /// UDP buffer with stale data and destroying the obs↔action coupling that
    /// RL requires.
    /// </summary>
    public static void ApplyEngineSettings()
    {
        Load();

        // Engine.TimeScale = ClockSpeed in all modes.
        // ClockSpeed controls RL speed in two complementary ways:
        //   1. PhysicsTicksPerSecond = PhysicsHz × ClockSpeed → actual wall-clock
        //      tick rate is ClockSpeed× faster (e.g. 20× = 2000 ticks/sec vs 100).
        //      This directly reduces obs_wait time (ActionRepeat ticks complete
        //      20× faster in real time).
        //   2. Engine.TimeScale = ClockSpeed → physics delta per tick is scaled
        //      so delta = TimeScale/PhysicsTPS = ClockSpeed/(PhysicsHz*ClockSpeed)
        //      = 1/PhysicsHz — IDENTICAL to ClockSpeed=1 baseline. UAV dynamics
        //      and reward calculations remain unchanged.
        // Net result: 20× wall-clock speedup with no change in simulation fidelity.
        Engine.TimeScale = Math.Max(0.1f, ClockSpeed);

        // Accelerated physics: run PhysicsHz*ClockSpeed ticks per real second.
        int targetTPS = Math.Max(1, (int)((float)EffectivePhysicsTicks * Math.Max(1f, ClockSpeed)));
        Engine.PhysicsTicksPerSecond = targetTPS;

        // MaxPhysicsStepsPerFrame must handle bursts when the main loop briefly
        // falls behind (e.g. GC pause). With targetTPS=2000 and frames at ~100fps,
        // need up to targetTPS/100 = 20 steps/frame; use generous headroom.
        int maxSteps = Math.Max(64, targetTPS / 5);
        ProjectSettings.SetSetting("physics/common/max_physics_steps_per_frame", maxSteps);
        ProjectSettings.SetSetting("physics/common/physics_ticks_per_second", targetTPS);

        Engine.MaxFps = MaxFps;

        GD.Print($"[SimSettings] Engine: TimeScale={Engine.TimeScale}  PhysicsTPS={Engine.PhysicsTicksPerSecond}(={EffectivePhysicsTicks}Hz×{ClockSpeed}x)  StepDt={StepDeltaSeconds:F4}s  RlDt={RlStepDeltaSeconds:F4}s  MaxFps={Engine.MaxFps}  MaxSteps/Frame={maxSteps}  ActionRepeat={ActionRepeat}  ControlHz={EffectiveControlHz:F1}  ClockSpeed={ClockSpeed}x  Mode={(Headless ? "HEADLESS" : "VISUAL")}");
    }

    // ── JSON helpers ─────────────────────────────────────────────────────
    private static float GetFloat(JsonElement el, string key, float def)
    {
        if (el.TryGetProperty(key, out var v))
        {
            if (v.ValueKind == JsonValueKind.Number) return (float)v.GetDouble();
        }
        return def;
    }

    private static int GetInt(JsonElement el, string key, int def)
    {
        if (el.TryGetProperty(key, out var v))
        {
            if (v.ValueKind == JsonValueKind.Number) return v.GetInt32();
        }
        return def;
    }

    private static bool GetBool(JsonElement el, string key, bool def)
    {
        if (el.TryGetProperty(key, out var v))
        {
            if (v.ValueKind == JsonValueKind.True) return true;
            if (v.ValueKind == JsonValueKind.False) return false;
        }
        return def;
    }
}
