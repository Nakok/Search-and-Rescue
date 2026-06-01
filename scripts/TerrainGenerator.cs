using Godot;
using System;

/// <summary>
/// Procedural Terrain Generator with detailed ground texturing
/// Features: Roads, sidewalks, grass areas, height variation
/// </summary>
public partial class TerrainGenerator : StaticBody3D
{
    [Export] public bool GenerateOnReady = true;

    private FastNoiseLite _noise;

    public override void _Ready()
    {
        if (GenerateOnReady)
        {
            GenerateTerrain();
        }
    }

    private void GenerateTerrain()
    {
        float worldX = CoordinateFrameDefs.WorldSizeX;
        float worldZ = CoordinateFrameDefs.WorldSizeZ;

        GD.Print("\n🌍 Generating terrain...");
        GD.Print($"  Size: {worldX:F0}m × {worldZ:F0}m");
        GD.Print("  Position: centered at (0, 0, 0)");

        // Keep visual ground mesh aligned with configured world dimensions.
        var meshNode = GetNodeOrNull<MeshInstance3D>("MeshInstance3D");
        if (meshNode?.Mesh is PlaneMesh plane)
        {
            plane.Size = new Vector2(worldX, worldZ);
        }

        // Setup noise for height variation
        _noise = new FastNoiseLite();
        _noise.Seed = (int)GD.Randi();
        _noise.NoiseType = FastNoiseLite.NoiseTypeEnum.Perlin;
        _noise.Frequency = 0.02f;
        _noise.FractalOctaves = 3;

        // Create collision
        CreateTerrainCollision();

        // Create roads
        CreateRoadNetwork();

        // Walking and bike trails weaving through the green space
        CreateTrailNetwork();

        // Create grass patches
        CreateGrassPatches();

        GD.Print("  ✓ Terrain generation complete");
    }

    private void CreateTerrainCollision()
    {
        var collision = GetNodeOrNull<CollisionShape3D>("CollisionShape3D");
        if (collision == null)
        {
            collision = new CollisionShape3D();
            AddChild(collision);
        }

        var shape = new BoxShape3D();
        shape.Size = new Vector3(
            CoordinateFrameDefs.WorldSizeX,
            1.0f,
            CoordinateFrameDefs.WorldSizeZ
        );
        collision.Shape = shape;
        collision.Position = new Vector3(0, -0.1f, 0);
    }

    private void CreateRoadNetwork()
    {
        // Main materials
        var asphaltMat = new StandardMaterial3D();
        asphaltMat.AlbedoColor = new Color(0.15f, 0.15f, 0.17f);
        asphaltMat.Roughness = 0.9f;

        var sidewalkMat = new StandardMaterial3D();
        sidewalkMat.AlbedoColor = new Color(0.7f, 0.68f, 0.65f);
        sidewalkMat.Roughness = 0.85f;

        var lineMat = new StandardMaterial3D();
        lineMat.AlbedoColor = new Color(1f, 1f, 0.8f);
        lineMat.EmissionEnabled = true;
        lineMat.Emission = new Color(0.5f, 0.5f, 0.4f);
        lineMat.EmissionEnergyMultiplier = 0.3f;

        // Central north-south road
        CreateRoad(new Vector3(0, 0.02f, 0), new Vector3(10, 0.04f, CoordinateFrameDefs.WorldSizeZ), asphaltMat);
        CreateCenterLine(new Vector3(0, 0.045f, 0), new Vector3(0.15f, 0.01f, CoordinateFrameDefs.WorldSizeZ - 20), lineMat);

        // Central east-west road
        CreateRoad(new Vector3(0, 0.02f, 0), new Vector3(CoordinateFrameDefs.WorldSizeX, 0.04f, 10), asphaltMat);
        CreateCenterLine(new Vector3(0, 0.045f, 0), new Vector3(CoordinateFrameDefs.WorldSizeX - 20, 0.01f, 0.15f), lineMat);

        // Sidewalks along north-south road
        CreateSidewalk(new Vector3(-6.5f, 0.04f, 0), new Vector3(3, 0.08f, CoordinateFrameDefs.WorldSizeZ - 5), sidewalkMat);
        CreateSidewalk(new Vector3(6.5f, 0.04f, 0), new Vector3(3, 0.08f, CoordinateFrameDefs.WorldSizeZ - 5), sidewalkMat);

        // Sidewalks along east-west road
        CreateSidewalk(new Vector3(0, 0.04f, -6.5f), new Vector3(CoordinateFrameDefs.WorldSizeX - 5, 0.08f, 3), sidewalkMat);
        CreateSidewalk(new Vector3(0, 0.04f, 6.5f), new Vector3(CoordinateFrameDefs.WorldSizeX - 5, 0.08f, 3), sidewalkMat);

        // Intersection marking
        CreateIntersectionMarking(lineMat);
    }

    private void CreateRoad(Vector3 pos, Vector3 size, StandardMaterial3D material)
    {
        var road = new MeshInstance3D();
        var mesh = new BoxMesh();
        mesh.Size = size;
        road.Mesh = mesh;
        road.MaterialOverride = material;
        road.Position = pos;
        road.Name = "Road";
        AddChild(road);
    }

    private void CreateCenterLine(Vector3 pos, Vector3 size, StandardMaterial3D material)
    {
        var line = new MeshInstance3D();
        var mesh = new BoxMesh();
        mesh.Size = size;
        line.Mesh = mesh;
        line.MaterialOverride = material;
        line.Position = pos;
        line.Name = "CenterLine";
        AddChild(line);
    }

    private void CreateSidewalk(Vector3 pos, Vector3 size, StandardMaterial3D material)
    {
        var sidewalk = new MeshInstance3D();
        var mesh = new BoxMesh();
        mesh.Size = size;
        sidewalk.Mesh = mesh;
        sidewalk.MaterialOverride = material;
        sidewalk.Position = pos;
        sidewalk.Name = "Sidewalk";
        AddChild(sidewalk);

        // Add curb
        var curbMat = new StandardMaterial3D();
        curbMat.AlbedoColor = new Color(0.6f, 0.58f, 0.55f);

        float curbHeight = 0.08f;
        bool isVertical = size.Z > size.X;

        if (isVertical)
        {
            // Curbs on sides
            CreateCurb(pos + new Vector3(-size.X / 2 - 0.05f, 0.04f, 0), new Vector3(0.1f, curbHeight, size.Z), curbMat);
            CreateCurb(pos + new Vector3(size.X / 2 + 0.05f, 0.04f, 0), new Vector3(0.1f, curbHeight, size.Z), curbMat);
        }
        else
        {
            // Curbs on sides
            CreateCurb(pos + new Vector3(0, 0.04f, -size.Z / 2 - 0.05f), new Vector3(size.X, curbHeight, 0.1f), curbMat);
            CreateCurb(pos + new Vector3(0, 0.04f, size.Z / 2 + 0.05f), new Vector3(size.X, curbHeight, 0.1f), curbMat);
        }
    }

    private void CreateCurb(Vector3 pos, Vector3 size, StandardMaterial3D material)
    {
        var curb = new MeshInstance3D();
        var mesh = new BoxMesh();
        mesh.Size = size;
        curb.Mesh = mesh;
        curb.MaterialOverride = material;
        curb.Position = pos;
        curb.Name = "Curb";
        AddChild(curb);
    }

    private void CreateIntersectionMarking(StandardMaterial3D lineMat)
    {
        // Crosswalk stripes
        var stripeMat = new StandardMaterial3D();
        stripeMat.AlbedoColor = new Color(1f, 1f, 1f);
        stripeMat.Roughness = 0.7f;

        // North crosswalk
        for (int i = -4; i <= 4; i++)
        {
            var stripe = new MeshInstance3D();
            var mesh = new BoxMesh();
            mesh.Size = new Vector3(0.5f, 0.01f, 3f);
            stripe.Mesh = mesh;
            stripe.MaterialOverride = stripeMat;
            stripe.Position = new Vector3(i * 0.8f, 0.045f, 8);
            AddChild(stripe);
        }

        // South crosswalk
        for (int i = -4; i <= 4; i++)
        {
            var stripe = new MeshInstance3D();
            var mesh = new BoxMesh();
            mesh.Size = new Vector3(0.5f, 0.01f, 3f);
            stripe.Mesh = mesh;
            stripe.MaterialOverride = stripeMat;
            stripe.Position = new Vector3(i * 0.8f, 0.045f, -8);
            AddChild(stripe);
        }

        // East crosswalk
        for (int i = -4; i <= 4; i++)
        {
            var stripe = new MeshInstance3D();
            var mesh = new BoxMesh();
            mesh.Size = new Vector3(3f, 0.01f, 0.5f);
            stripe.Mesh = mesh;
            stripe.MaterialOverride = stripeMat;
            stripe.Position = new Vector3(8, 0.045f, i * 0.8f);
            AddChild(stripe);
        }

        // West crosswalk
        for (int i = -4; i <= 4; i++)
        {
            var stripe = new MeshInstance3D();
            var mesh = new BoxMesh();
            mesh.Size = new Vector3(3f, 0.01f, 0.5f);
            stripe.Mesh = mesh;
            stripe.MaterialOverride = stripeMat;
            stripe.Position = new Vector3(-8, 0.045f, i * 0.8f);
            AddChild(stripe);
        }
    }

    private void CreateTrailNetwork()
    {
        var trailMat = new StandardMaterial3D();
        trailMat.AlbedoColor = new Color(0.55f, 0.5f, 0.45f);
        trailMat.Roughness = 0.9f;

        // Central cross through the intersection to break up the asphalt grid
        CreateTrailSegment(new Vector3(0, 0.05f, 0), new Vector3(120, 0.05f, 3), trailMat);
        CreateTrailSegment(new Vector3(0, 0.05f, 0), new Vector3(3, 0.05f, 120), trailMat);

        // Outer loop to give the park edges a walking/biking route
        float loopHalf = 60f;
        float loopWidth = 2.5f;
        CreateTrailSegment(new Vector3(loopHalf, 0.05f, 0), new Vector3(loopWidth, 0.05f, 120), trailMat);
        CreateTrailSegment(new Vector3(-loopHalf, 0.05f, 0), new Vector3(loopWidth, 0.05f, 120), trailMat);
        CreateTrailSegment(new Vector3(0, 0.05f, loopHalf), new Vector3(120, 0.05f, loopWidth), trailMat);
        CreateTrailSegment(new Vector3(0, 0.05f, -loopHalf), new Vector3(120, 0.05f, loopWidth), trailMat);

        // Plaza at the center as a visual anchor for the quadrotor camera
        CreateTrailPlaza(new Vector3(0, 0.06f, 0), 6f, trailMat);

        // Short connectors into the grass quads to make the space feel used
        CreateTrailSegment(new Vector3(35, 0.05f, 35), new Vector3(24, 0.05f, 2.5f), trailMat);
        CreateTrailSegment(new Vector3(-35, 0.05f, 35), new Vector3(24, 0.05f, 2.5f), trailMat);
        CreateTrailSegment(new Vector3(35, 0.05f, -35), new Vector3(24, 0.05f, 2.5f), trailMat);
        CreateTrailSegment(new Vector3(-35, 0.05f, -35), new Vector3(24, 0.05f, 2.5f), trailMat);
    }

    private void CreateTrailSegment(Vector3 pos, Vector3 size, StandardMaterial3D material)
    {
        var trail = new MeshInstance3D();
        var mesh = new BoxMesh();
        mesh.Size = size;
        trail.Mesh = mesh;
        trail.MaterialOverride = material;
        trail.Position = pos;
        trail.Name = "Trail";
        AddChild(trail);
    }

    private void CreateTrailPlaza(Vector3 pos, float radius, StandardMaterial3D material)
    {
        var plaza = new MeshInstance3D();
        var mesh = new CylinderMesh();
        mesh.TopRadius = radius;
        mesh.BottomRadius = radius;
        mesh.Height = 0.1f;
        mesh.RadialSegments = 16;
        plaza.Mesh = mesh;
        plaza.MaterialOverride = material;
        plaza.Position = pos;
        plaza.Name = "TrailPlaza";
        AddChild(plaza);
    }

    private void CreateGrassPatches()
    {
        // Create grass areas in quadrants
        var grassMat = new StandardMaterial3D();
        grassMat.AlbedoColor = new Color(0.3f, 0.5f, 0.25f);
        grassMat.Roughness = 1f;

        var quadrants = new Vector2[]
        {
            new Vector2(1, 1),
            new Vector2(-1, 1),
            new Vector2(-1, -1),
            new Vector2(1, -1)
        };

        foreach (var quad in quadrants)
        {
            var grass = new MeshInstance3D();
            var mesh = new BoxMesh();
            mesh.Size = new Vector3(80, 0.02f, 80);
            grass.Mesh = mesh;
            grass.MaterialOverride = grassMat;
            grass.Position = new Vector3(quad.X * 50, 0.01f, quad.Y * 50);
            grass.Name = "GrassPatch";
            AddChild(grass);
        }
    }

    /// <summary>
    /// Get terrain height at world coordinates
    /// </summary>
    public float GetHeightAt(float x, float z)
    {
        if (_noise == null) return 0f;
        return Mathf.Clamp(_noise.GetNoise2D(x, z) * CoordinateFrameDefs.MaxTerrainHeight, 0f, CoordinateFrameDefs.MaxTerrainHeight);
    }

    public override void _ExitTree()
    {
        try { _noise?.Dispose(); _noise = null; } catch (Exception) { }
        base._ExitTree();
    }
}
