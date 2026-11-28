using Godot;
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text.Json;

/// <summary>
/// Lockstep bridge to the Python environment (env/godot_flight.py). Run headless with --fixed-fps 100: every frame is exactly one 10 ms physics tick.
/// The bridge processes before the airframes in each tick and blocks on its socket between environment steps, so the world advances only when
/// Python asks: one "step" = 100 ticks = the environment's 1 s.
///
/// Protocol (one JSON object per line, TCP on 127.0.0.1:$P3_GODOT_PORT):
///   {"cmd":"reset","pos":[[x,y,z],...]}                      -> {"ok":true,"n":N}         (creates / teleports N airframes)
///   {"cmd":"step","fly":[[x,y,z]|null,...],"park":[[x,y,z]|null,...]}
///        fly[i]  = the waypoint drone i flies to this second;  park[i] = it sits on the pad there (teleported, frozen)
///                                                              -> {"pos":[[x,y,z],..],"vel":[[vx,vy,vz],..],"yaw":[..]} after 100 ticks
///   {"cmd":"quit"}
/// </summary>
public partial class FlightBridge : Node3D
{
    private const int TicksPerStep = 100;
    private TcpListener _listener;
    private StreamReader _in;
    private StreamWriter _out;
    private readonly List<Quadrotor> _drones = new();
    private int _ticksLeft = 1;

    public override void _Ready()
    {
        ProcessPhysicsPriority = -100;      // before the airframes in every tick
        int port = int.Parse(System.Environment.GetEnvironmentVariable("P3_GODOT_PORT") ?? "9877");
        _listener = new TcpListener(IPAddress.Loopback, port);
        _listener.Start();
        GD.Print($"[p3-godot] listening on 127.0.0.1:{port}, physics {Engine.PhysicsTicksPerSecond} Hz");
        TcpClient c = _listener.AcceptTcpClient();
        c.NoDelay = true;
        var s = c.GetStream();
        _in = new StreamReader(s);
        _out = new StreamWriter(s) { AutoFlush = true, NewLine = "\n" };
    }

    private static Vector3 Vec(JsonElement a) => new Vector3(a[0].GetSingle(), a[1].GetSingle(), a[2].GetSingle());

    private void Reset(JsonElement pos)
    {
        int n = pos.GetArrayLength();
        while (_drones.Count < n)
        {
            // No collision layer or mask: the airframes do not touch each other. The kinematic law has no contact model (nor has the training
            // environment's), and with a shared layer MoveAndSlide jammed drones sent to the same waypoint along the same line into a frozen
            // column that reported full speed until the battery ran out (2026-11-26: 51 % of CPPO N = 6 study missions lost drones that way).
            // Separation is a metric of the mission, not a physical contact here.
            var q = new Quadrotor { Name = $"Drone{_drones.Count}", CollisionLayer = 0, CollisionMask = 0 };
            q.AddChild(new CollisionShape3D { Shape = new SphereShape3D { Radius = 0.5f } });
            AddChild(q);
            _drones.Add(q);
        }
        for (int i = 0; i < n; i++)
        {
            _drones[i].Teleport(Vec(pos[i]));
            _drones[i].Parked = false;
            _drones[i].Yaw = 0f;
        }
    }

    private void Reply()
    {
        var pos = new List<float[]>();
        var vel = new List<float[]>();
        var yaw = new List<float>();
        foreach (var q in _drones)
        {
            Vector3 p = q.EnvPosition, v = q.EnvVelocity;
            pos.Add(new[] { p.X, p.Y, p.Z });
            vel.Add(new[] { v.X, v.Y, v.Z });
            yaw.Add(q.Yaw);
        }
        _out.WriteLine(JsonSerializer.Serialize(new { pos, vel, yaw }));
    }

    public override void _PhysicsProcess(double delta)
    {
        if (--_ticksLeft > 0)
        {
            return;
        }
        if (_drones.Count > 0)
        {
            Reply();
        }
        while (true)
        {
            string line = _in.ReadLine();
            if (line == null)
            {
                GetTree().Quit();
                return;
            }
            using var doc = JsonDocument.Parse(line);
            var root = doc.RootElement;
            string cmd = root.GetProperty("cmd").GetString();
            if (cmd == "quit")
            {
                GetTree().Quit();
                _ticksLeft = int.MaxValue;
                return;
            }
            if (cmd == "reset")
            {
                Reset(root.GetProperty("pos"));
                _out.WriteLine(JsonSerializer.Serialize(new { ok = true, n = _drones.Count }));
                continue;
            }
            if (cmd == "step")
            {
                var fly = root.GetProperty("fly");
                var park = root.GetProperty("park");
                for (int i = 0; i < _drones.Count; i++)
                {
                    var q = _drones[i];
                    if (park[i].ValueKind == JsonValueKind.Array)
                    {
                        q.Teleport(Vec(park[i]));
                        q.Parked = true;
                    }
                    else
                    {
                        q.Parked = false;
                        q.Target = fly[i].ValueKind == JsonValueKind.Array ? Vec(fly[i]) : q.EnvPosition;
                    }
                }
                _ticksLeft = TicksPerStep;
                return;
            }
            throw new InvalidOperationException($"unknown command {cmd}");
        }
    }
}
