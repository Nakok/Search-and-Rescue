using Godot;
using System;

/// <summary>
/// Main World Controller - Manages scene, environment, and camera systems
/// Optimized for high-performance simulation
/// </summary>
public partial class World : Node3D
{
	[ExportGroup("Debug")]
	[Export] public bool DebugMode = false;

	[ExportGroup("Graphics Quality")]
	[Export] public bool EnableShadows = true;
	[Export] public bool EnableSSAO = false;
	[Export] public bool EnableGlow = false;
	[Export] public bool EnableVolumetricFog = false;

	[ExportGroup("Performance")]
	[Export] public bool EnableHighPerformanceMode = true;
	[Export] public int TargetFPS = 60;

	[ExportGroup("Obstacles")]
	[Export] public bool SpawnObstacles = true;
	[Export] public int ObstacleCount = 20;
	[Export] public float MinObstacleHeight = 3f;
	[Export] public float MaxObstacleHeight = 15f;

	private Node3D _quadrotor;
	private Node3D _quadrotor2;
	private Node3D _quadrotor3;
	private Aabb _worldBounds;

	public override void _Ready()
	{
		// Load and apply simulation settings from config/settings.json (AirSim-style)
		SimSettings.Load();

		// Apply ClockSpeed (Engine.TimeScale), physics ticks, and MaxFps
		SimSettings.ApplyEngineSettings();

		// Override obstacle count from settings if ReduceObstacles is on
		if (SimSettings.ReduceObstacles)
		{
			ObstacleCount = SimSettings.ObstacleCount;
		}

		GD.Print("\n╔════════════════════════════════════════════════╗");
		GD.Print("║       WORLD INITIALIZATION       ║");
		GD.Print("╚════════════════════════════════════════════════╝");

		if (DebugMode)
		{
			PrintCoordinateFrame();
			PrintWorldBounds();
		}

		// Get references
		_quadrotor = GetNodeOrNull<Node3D>("Quadrotor1");
		_quadrotor2 = GetNodeOrNull<Node3D>("Quadrotor2");
		_quadrotor3 = GetNodeOrNull<Node3D>("Quadrotor3");

		// Initialize world bounds
		_worldBounds = new Aabb(
			new Vector3(CoordinateFrameDefs.WorldBoundsX.X, CoordinateFrameDefs.WorldBoundsY.X, CoordinateFrameDefs.WorldBoundsZ.X),
			new Vector3(CoordinateFrameDefs.WorldSizeX, CoordinateFrameDefs.WorldSizeY, CoordinateFrameDefs.WorldSizeZ)
		);

		// Configure graphics quality (performance first)
		ConfigureGraphicsQuality();

		// Spawn simple obstacles for collision testing
		if (SpawnObstacles)
		{
			SpawnSimpleObstacles();
		}

		// Validate
		if (DebugMode)
		{
			ValidateWorldScale();
		}

		GD.Print($"\n✓ World initialization complete (ClockSpeed={SimSettings.ClockSpeed}x  ActionRepeat={SimSettings.ActionRepeat}  ControlHz={SimSettings.EffectiveControlHz:F1}  MaxFps={SimSettings.MaxFps}  PhysicsTPS={Engine.PhysicsTicksPerSecond})\n");
	}

	private void PrintCoordinateFrame()
	{
		GD.Print("\n📍 COORDINATE FRAME:");
		GD.Print("  X-axis: East-West (positive = East)");
		GD.Print("  Y-axis: Vertical (positive = Up)");
		GD.Print("  Z-axis: North-South (positive = North)");
	}

	private void PrintWorldBounds()
	{
		GD.Print("\n🌍 WORLD BOUNDS:");
		GD.Print($"  X ∈ [{CoordinateFrameDefs.WorldBoundsX.X}, {CoordinateFrameDefs.WorldBoundsX.Y}] m");
		GD.Print($"  Z ∈ [{CoordinateFrameDefs.WorldBoundsZ.X}, {CoordinateFrameDefs.WorldBoundsZ.Y}] m");
	}

	private void ConfigureGraphicsQuality()
	{
		var worldEnv = GetNodeOrNull<WorldEnvironment>("WorldEnvironment");
		if (worldEnv == null || worldEnv.Environment == null) return;

		var env = worldEnv.Environment;

		// High-performance mode: disable expensive effects
		if (EnableHighPerformanceMode)
		{
			env.SsaoEnabled = false;
			env.SsilEnabled = false;
			env.GlowEnabled = false;
			env.VolumetricFogEnabled = false;
			env.SsrEnabled = false;
		}
		else
		{
			env.SsaoEnabled = EnableSSAO;
			env.GlowEnabled = EnableGlow;
			env.VolumetricFogEnabled = EnableVolumetricFog;
		}

		// Configure directional light
		var dirLight = GetNodeOrNull<DirectionalLight3D>("DirectionalLight3D");
		if (dirLight != null)
		{
			dirLight.ShadowEnabled = EnableShadows && !EnableHighPerformanceMode;
			if (dirLight.ShadowEnabled)
			{
				dirLight.DirectionalShadowMode = DirectionalLight3D.ShadowMode.Orthogonal;
				dirLight.DirectionalShadowMaxDistance = 80f;
			}
		}

		GD.Print($"\n⚙️ Graphics: Shadows={EnableShadows && !EnableHighPerformanceMode}, HiPerf={EnableHighPerformanceMode}");
	}

	private void SpawnSimpleObstacles()
	{
		var obstacleParent = GetNodeOrNull<Node3D>("SimpleObstacles");
		if (obstacleParent == null)
		{
			obstacleParent = new Node3D();
			obstacleParent.Name = "SimpleObstacles";
			AddChild(obstacleParent);
		}

		var rng = new RandomNumberGenerator();
		rng.Randomize();

		// Simple obstacle material
		var obstacleMat = new StandardMaterial3D();
		obstacleMat.AlbedoColor = new Color(0.5f, 0.4f, 0.35f);
		obstacleMat.Roughness = 0.9f;

		float margin = 15f;
		float minX = CoordinateFrameDefs.WorldBoundsX.X + margin;
		float maxX = CoordinateFrameDefs.WorldBoundsX.Y - margin;
		float minZ = CoordinateFrameDefs.WorldBoundsZ.X + margin;
		float maxZ = CoordinateFrameDefs.WorldBoundsZ.Y - margin;

		for (int i = 0; i < ObstacleCount; i++)
		{
			float x = rng.RandfRange(minX, maxX);
			float z = rng.RandfRange(minZ, maxZ);
			float height = rng.RandfRange(MinObstacleHeight, MaxObstacleHeight);
			float radius = rng.RandfRange(1f, 3f);

			// Create obstacle as StaticBody3D with cylinder
			var obstacle = new StaticBody3D();
			obstacle.Name = $"Obstacle_{i}";
			obstacle.Position = new Vector3(x, height * 0.5f, z);

			// Mesh
			var mesh = new MeshInstance3D();
			var cylinder = new CylinderMesh();
			cylinder.TopRadius = radius;
			cylinder.BottomRadius = radius;
			cylinder.Height = height;
			cylinder.RadialSegments = 8;
			mesh.Mesh = cylinder;
			mesh.MaterialOverride = obstacleMat;
			obstacle.AddChild(mesh);

			// Collision
			var collision = new CollisionShape3D();
			var shape = new CylinderShape3D();
			shape.Radius = radius;
			shape.Height = height;
			collision.Shape = shape;
			obstacle.AddChild(collision);

			obstacleParent.AddChild(obstacle);
		}

		rng.Dispose();
		GD.Print($"  Spawned {ObstacleCount} obstacles");
	}

	private void ValidateWorldScale()
	{
		GD.Print("\n🔍 SCALE VALIDATION:");

		// Verify terrain
		var terrain = GetNodeOrNull<MeshInstance3D>("Terrain/MeshInstance3D");
		if (terrain != null && terrain.Mesh is PlaneMesh planeMesh)
		{
			GD.Print($"  Terrain size: {planeMesh.Size} m");
		}

		// Verify quadrotors
		if (_quadrotor != null)
		{
			GD.Print($"  Quadrotor 1 position: {_quadrotor.Position}");
		}
		if (_quadrotor2 != null)
		{
			GD.Print($"  Quadrotor 2 position: {_quadrotor2.Position}");
		}
		if (_quadrotor3 != null)
		{
			GD.Print($"  Quadrotor 3 position: {_quadrotor3.Position}");
		}
	}

	public Aabb GetWorldBounds() => _worldBounds;

	public bool IsWithinBounds(Vector3 pos)
	{
		return CoordinateFrameDefs.IsWithinWorldBounds(pos);
	}

	public float GetGroundDatum() => CoordinateFrameDefs.GroundLevelY;
}
